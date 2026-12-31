#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""HSTU 教师用户序列 Dataset、collate 与单卡／DDP DataLoader。"""

from __future__ import annotations

from typing import Any
from pathlib import Path
from numbers import Integral
from functools import partial
from dataclasses import dataclass
from collections.abc import Iterable, Mapping, Sequence

import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset, Sampler
from torch.utils.data.distributed import DistributedSampler

from rec_distill.core.types import UserSequenceBatch
from rec_distill.core.errors import ConfigError, ContractError
from rec_distill.models.adapters.hstu.config import HSTUConfig
from rec_distill.core.validation import (
    require_int,
    require_non_decreasing,
    require_same_length,
)


HSTU_SEQUENCE_SCHEMA_VERSION = "hstu_user_sequence_v1"
_REQUIRED_PARQUET_COLUMNS = {
    "user_id",
    "item_ids",
    "event_times",
    "labels",
    "event_split_codes",
    "split_counts",
    "event_count",
}


_require_int = partial(require_int, error_type=ConfigError)


@dataclass(frozen=True)
class HSTUUserSequence:
    """一个已完成时间切分和截断的用户序列，不在此处滚动开窗。

    target_mask[i] 表示 item_ids[i] 是否作为上一位置的有效监督标签。
    首位置必须为 False；False 不表示 padding，也不限制历史可见性。
    """

    user_id: str
    item_ids: tuple[int, ...]
    event_times: tuple[int, ...]
    labels: tuple[float, ...]
    target_mask: tuple[bool, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.user_id, str) or not self.user_id.strip():
            raise ContractError("HSTUUserSequence.user_id 必须是非空字符串")

        # Parquet list 列通常返回 NumPy 标量，先转换为 Python 标量再校验。
        item_ids = tuple(
            int(value) if isinstance(value, np.integer) else value
            for value in self.item_ids
        )
        event_times = tuple(
            int(value) if isinstance(value, np.integer) else value
            for value in self.event_times
        )
        labels = tuple(
            int(value) if isinstance(value, np.integer) else value
            for value in self.labels
        )
        target_mask = tuple(
            bool(value) if isinstance(value, np.bool_) else value
            for value in self.target_mask
        )
        object.__setattr__(self, "item_ids", item_ids)
        object.__setattr__(self, "event_times", event_times)
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "target_mask", target_mask)

        if len(item_ids) < 2:
            raise ContractError("HSTU 教师序列至少需要两个事件")
        require_same_length(
            {
                "item_ids": item_ids,
                "event_times": event_times,
                "labels": labels,
                "target_mask": target_mask,
            },
            error_type=ContractError,
        )
        if any(not isinstance(value, bool) for value in target_mask):
            raise ContractError("HSTU 用户序列 target_mask 必须由 bool 组成")
        if target_mask[0]:
            raise ContractError("HSTU 用户序列首位置不能作为监督标签")
        if any(
            isinstance(item_id, bool)
            or not isinstance(item_id, int)
            or item_id <= 0
            for item_id in item_ids
        ):
            raise ContractError("用户序列物品 ID 必须是正整数，0 仅用于 padding")
        if any(
            isinstance(event_time, bool)
            or not isinstance(event_time, int)
            or event_time < 0
            for event_time in event_times
        ):
            raise ContractError("用户序列 event_time 必须是非负整数")
        require_non_decreasing(
            "用户序列 event_time",
            event_times,
            error_type=ContractError,
        )


def make_hstu_user_sequence_view(
    data: Mapping[str, Any],
    split: str,
) -> HSTUUserSequence | None:
    if split not in {"train", "validation"}:
        raise ConfigError(f"不支持的教师序列分区：{split!r}")

    missing = sorted(_REQUIRED_PARQUET_COLUMNS - set(data))
    if missing:
        raise ContractError(f"用户序列缺少必需字段：{missing}")

    try:
        event_split_codes = list(data["event_split_codes"])
        split_counts = list(data["split_counts"])
    except TypeError as exc:
        raise ContractError("event_split_codes 和 split_counts 必须是序列") from exc

    if len(split_counts) != 3:
        raise ContractError("split_counts 必须依次包含 train、validation、test 数量")
    if any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
        for value in event_split_codes
    ):
        raise ContractError("event_split_codes 必须由整数 0、1、2 组成")
    if any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
        for value in split_counts
    ):
        raise ContractError("split_counts 必须由三个非负整数组成")

    event_split_codes = [int(value) for value in event_split_codes]
    split_counts = [int(value) for value in split_counts]
    if any(value not in {0, 1, 2} for value in event_split_codes):
        raise ContractError("event_split_codes 只能包含 0、1、2")
    if any(value < 0 for value in split_counts):
        raise ContractError("split_counts 不能包含负数")

    event_count = data["event_count"]
    if (
        isinstance(event_count, (bool, np.bool_))
        or not isinstance(event_count, Integral)
        or int(event_count) < 0
    ):
        raise ContractError("event_count 必须是非负整数")
    event_count = int(event_count)

    sequence_lengths = {
        len(data["item_ids"]),
        len(data["event_times"]),
        len(data["labels"]),
        len(event_split_codes),
        event_count,
    }
    if len(sequence_lengths) != 1:
        raise ContractError("用户序列数组及 event_count 长度必须一致")

    expected_codes = (
        [0] * split_counts[0]
        + [1] * split_counts[1]
        + [2] * split_counts[2]
    )
    if event_split_codes != expected_codes:
        raise ContractError("split_counts 与 event_split_codes 的数量或分段顺序不一致")

    train_count, validation_count, _ = split_counts
    if split == "train":
        if train_count <= 1:
            return None
        sequence_end = train_count
        target_mask = (False,) + (True,) * (train_count - 1)
    else:
        if train_count < 1 or validation_count < 1:
            return None
        sequence_end = train_count + validation_count
        target_mask = (False,) * train_count + (True,) * validation_count

    return HSTUUserSequence(
        user_id=str(data["user_id"]),
        item_ids=data["item_ids"][:sequence_end],
        event_times=data["event_times"][:sequence_end],
        labels=data["labels"][:sequence_end],
        target_mask=target_mask,
    )


def load_hstu_user_sequences(
    path: str | Path,
    *,
    split: str,
) -> tuple[HSTUUserSequence, ...]:
    """读取全量用户序列 Parquet，并构造指定教师分区视图。

    训练仅保留 train 前缀；验证保留 train 与 validation 前缀，test 不进入视图。
    """
    source = Path(path).expanduser()
    if not source.is_file():
        raise ConfigError(f"HSTU 用户序列文件不存在或不是普通文件：{source}")

    frame = pd.read_parquet(source, engine='pyarrow')

    missing = sorted(_REQUIRED_PARQUET_COLUMNS - set(frame.columns))
    if missing:
        raise ContractError(f"{source} 缺少必需列：{missing}")
    if frame.empty:
        raise ConfigError(f"HSTU 用户序列文件为空：{source}")

    sequences: list[HSTUUserSequence] = []
    seen_user_ids: set[str] = set()

    for row_number, row in enumerate(frame.itertuples(index=False), start=1):
        data = row._asdict()    # 将命名元组转为字典
        location = f"{source}:row={row_number}"
        try:
            sequence = make_hstu_user_sequence_view(data, split)
        except (ContractError, TypeError) as exc:
            raise ContractError(f"{location} 用户序列非法：{exc}") from exc
        if sequence is None:
            continue
        if sequence.user_id in seen_user_ids:
            raise ContractError(
                f"{location} 用户 {sequence.user_id!r} 出现重复序列"
            )
        seen_user_ids.add(sequence.user_id)
        sequences.append(sequence)

    if not sequences:
        raise ConfigError(f"{source} 没有符合条件的教师 {split} 用户序列")
    return tuple(sequences)


class HSTUSequenceDataset(Dataset[HSTUUserSequence]):
    """内存中的不可变用户序列数据集；文件解析由上游数据生产完成。"""

    def __init__(self, sequences: Iterable[HSTUUserSequence]) -> None:
        self._sequences = tuple(sequences)
        if not self._sequences:
            raise ConfigError("HSTU DataLoader 至少需要一条用户序列")
        if any(
            not isinstance(sequence, HSTUUserSequence)
            for sequence in self._sequences
        ):
            raise ContractError("HSTUSequenceDataset 只接受 HSTUUserSequence")

    # 读取parquet数据，生成tuple(HSTUUserSequence)数据
    @classmethod
    def from_parquet(
        cls,
        path: str | Path,
        *,
        split: str,
    ) -> "HSTUSequenceDataset":
        return cls(load_hstu_user_sequences(path, split=split))

    def __len__(self) -> int:
        return len(self._sequences)

    def __getitem__(self, index: int) -> HSTUUserSequence:
        return self._sequences[index]


@dataclass(frozen=True)
class HSTUDataLoaderConfig:
    """DataLoader 运行参数；训练／验证语义由 training 参数区分。"""

    batch_size: int
    num_workers: int = 0
    pin_memory: bool = False
    persistent_workers: bool = False
    seed: int = 0

    def __post_init__(self) -> None:
        _require_int("dataloader.batch_size", self.batch_size, minimum=1)
        _require_int("dataloader.num_workers", self.num_workers, minimum=0)
        _require_int("dataloader.seed", self.seed, minimum=0)
        for name in ("pin_memory", "persistent_workers"):
            if not isinstance(getattr(self, name), bool):
                raise ConfigError(f"dataloader.{name} 必须是 bool")
        if self.persistent_workers and self.num_workers == 0:
            raise ConfigError("persistent_workers=true 要求 num_workers > 0")


@dataclass(frozen=True)
class HSTUBatchCollator:
    """按官方 ML-1M 布局组装历史、target 和额外输出位置。"""

    max_history_length: int # 200
    max_output_length: int  # 11
    num_embeddings: int

    def __post_init__(self) -> None:
        _require_int(
            "dataloader.max_history_length",
            self.max_history_length,
            minimum=1,
        )
        _require_int(
            "dataloader.max_output_length",
            self.max_output_length,
            minimum=1,
        )
        _require_int("model.num_embeddings", self.num_embeddings, minimum=2)

    @property
    def padded_length(self) -> int:
        return self.max_history_length + self.max_output_length

    def __call__(
        self,
        sequences: Sequence[HSTUUserSequence],
    ) -> UserSequenceBatch:
        batch = tuple(sequences)
        if not batch:
            raise ContractError("HSTU collate 不接受空 batch")
        if any(not isinstance(sequence, HSTUUserSequence) for sequence in batch):
            raise ContractError("HSTU collate 只接受 HSTUUserSequence")

        for sequence in batch:
            if any(
                item_id >= self.num_embeddings
                for item_id in sequence.item_ids
            ):
                raise ContractError(
                    f"用户 {sequence.user_id!r} 包含超出 num_embeddings 的物品 ID"
                )

        batch_size = len(batch)
        padded_length = self.padded_length
        item_ids = torch.zeros((batch_size, padded_length), dtype=torch.int64)  # padding值0进行初始化，再给有效位置赋值
        event_times = torch.zeros((batch_size, padded_length), dtype=torch.int64)
        labels = torch.zeros((batch_size, padded_length), dtype=torch.float32)
        padding_mask = torch.ones((batch_size, padded_length), dtype=torch.bool)    # padding的位置为True
        target_mask = torch.zeros((batch_size, padded_length), dtype=torch.bool)

        for row, sequence in enumerate(batch):
            sequence_start = max(
                0,
                len(sequence.item_ids) - self.max_history_length - 1,
            )
            valid_item_ids = sequence.item_ids[sequence_start:]
            valid_event_times = sequence.event_times[sequence_start:]
            valid_labels = sequence.labels[sequence_start:]
            valid_target_mask = list(sequence.target_mask[sequence_start:])
            valid_target_mask[0] = False
            valid_length = len(valid_item_ids)

            item_ids[row, :valid_length] = torch.tensor(
                valid_item_ids,
                dtype=torch.int64,
            )
            event_times[row, :valid_length] = torch.tensor(
                valid_event_times,
                dtype=torch.int64,
            )
            labels[row, :valid_length] = torch.tensor(
                valid_labels,
                dtype=torch.float32,
            )
            target_mask[row, :valid_length] = torch.tensor(
                valid_target_mask,
                dtype=torch.bool,
            )
            padding_mask[row, :valid_length] = False

        return UserSequenceBatch(
            user_ids=tuple(sequence.user_id for sequence in batch),
            item_ids=item_ids,
            event_times=event_times,
            padding_mask=padding_mask,
            labels=labels,
            target_mask=target_mask,
        )


def build_hstu_dataloader(
    sequences: Iterable[HSTUUserSequence] | str | Path,
    *,
    model_config: HSTUConfig,
    loader_config: HSTUDataLoaderConfig,
    training: bool,
    rank: int = 0,
    world_size: int = 1,
) -> DataLoader[UserSequenceBatch]:
    """构造可直接传给 TeacherRunner 的 DataLoader。

    training=True 时启用 shuffle，并在 sampler 和 DataLoader 两层 drop_last，
    使 DDP 各 rank 的 batch 步数一致。validation 不 shuffle、不丢弃 batch。
    非分布式使用普通随机／顺序采样；分布式使用 DistributedSampler。
    sequences 可以是已构造的内存视图，也可以是全量 user_sequences.parquet。
    文件路径输入根据 training 构造 train 或 validation 视图，不保留 test 后缀。
    """
    if not isinstance(model_config, HSTUConfig):
        raise ConfigError("model_config 必须是 HSTUConfig")
    if not isinstance(loader_config, HSTUDataLoaderConfig):
        raise ConfigError("loader_config 必须是 HSTUDataLoaderConfig")
    if model_config.role != "teacher":
        raise ConfigError("HSTU 用户序列 DataLoader 仅用于 role=teacher")
    if not isinstance(training, bool):
        raise ConfigError("dataloader.training 必须是 bool")
    _require_int("dataloader.rank", rank, minimum=0)
    _require_int("dataloader.world_size", world_size, minimum=1)
    if rank >= world_size:
        raise ConfigError("dataloader.rank 必须小于 world_size")

    dataset = (
        HSTUSequenceDataset.from_parquet(
            sequences,
            split="train" if training else "validation",
        )
        if isinstance(sequences, (str, Path))
        else HSTUSequenceDataset(sequences)
    )
    collator = HSTUBatchCollator(
        max_history_length=model_config.max_sequence_len,
        max_output_length=model_config.max_output_len,
        num_embeddings=model_config.num_embeddings,
    )

    sampler: Sampler[int] | None = None
    if world_size > 1:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=training,
            seed=loader_config.seed,
            drop_last=training,
        )

    generator = torch.Generator()
    generator.manual_seed(loader_config.seed)
    return DataLoader(
        dataset,
        batch_size=loader_config.batch_size,
        sampler=sampler,
        shuffle=sampler is None and training,
        drop_last=training,
        num_workers=loader_config.num_workers,
        pin_memory=loader_config.pin_memory,
        persistent_workers=loader_config.persistent_workers,
        collate_fn=collator,
        generator=generator,
    )
