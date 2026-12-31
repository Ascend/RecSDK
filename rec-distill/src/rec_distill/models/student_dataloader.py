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

"""学生固定候选 event Dataset、collate 与单卡／DDP DataLoader。"""

from __future__ import annotations

from pathlib import Path
from functools import partial
from typing import Any, Protocol
from dataclasses import dataclass
from collections.abc import Iterable, Mapping, Sequence

import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset, Sampler
from torch.utils.data.distributed import DistributedSampler

from rec_distill.core.hashing import canonical_hash
from rec_distill.core.errors import ConfigError, ContractError
from rec_distill.models.adapters.hstu.config import HSTUConfig
from rec_distill.models.adapters.hstu.dataloader import HSTUDataLoaderConfig
from rec_distill.core.types import (
    CandidateBatch,
    HistoryBatch,
    TrainBatch,
)
from rec_distill.core.validation import (
    require_int,
    require_non_decreasing,
    require_same_length,
    require_unique,
)


STUDENT_TRAIN_SCHEMA_VERSION = "student_train_event_v1"
_REQUIRED_PARQUET_COLUMNS = {
    "event_id",
    "user_id",
    "history_length",
    "candidate_ids",
    "positive_index",
    "history_hash",
    "candidate_order_hash",
}
_INLINE_HISTORY_COLUMNS = {"history_item_ids", "history_event_times"}


class HistoryAccessorProtocol(Protocol):
    """根据 history_length 从已提交基础数据恢复严格历史。"""
    def get(self, event_id: str, user_id: str, history_length: int) -> Mapping[str, Any]:
        ...


class ParquetHistoryAccessor(HistoryAccessorProtocol):
    """根据候选中的 history_length，从 user_sequences 前缀按需恢复严格历史。"""

    def __init__(
        self,
        *,
        user_sequences_path: str | Path,
    ) -> None:
        self._sequence_by_user = self._load_unique_rows(
            user_sequences_path,
            key="user_id",
            required={"user_id", "item_ids", "event_times", "labels"},
            description="用户序列",
        )
        for sequence in self._sequence_by_user.values():
            require_same_length(
                {
                    "item_ids": sequence["item_ids"],
                    "event_times": sequence["event_times"],
                    "labels": sequence["labels"],
                },
                error_type=ContractError,
            )

    @staticmethod
    def _load_unique_rows(
        path: str | Path,
        *,
        key: str,
        required: set[str],
        description: str,
    ) -> dict[Any, dict[str, Any]]:
        source = Path(path).expanduser()
        if not source.is_file():
            raise ConfigError(f"{description}文件不存在或不是普通文件：{source}")
        try:
            frame = pd.read_parquet(source)
        except Exception as exc:
            raise ContractError(f"无法读取{description}：{source}，原因={exc}") from exc
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ContractError(f"{source} 缺少{description}必需列：{missing}")

        rows: dict[Any, dict[str, Any]] = {}
        for row_number, row in enumerate(frame.to_dict("records"), start=1):
            value = row[key]
            if key == "event_id":
                value = str(value)
            if value in rows:
                raise ContractError(f"{source}:row={row_number} {key} 重复")
            rows[value] = row
        return rows


    def get(self, event_id: str, user_id: str, history_length: int) -> Mapping[str, Any]:
        try:
            sequence = self._sequence_by_user[user_id]
        except KeyError as exc:
            raise ContractError(f"事件 {event_id} 找不到用户 {user_id} 的序列") from exc

        history_item_ids = sequence["item_ids"]
        history_event_times = sequence["event_times"]
        history_labels = sequence["labels"]
        if history_length > len(history_event_times):
            raise ContractError(
                f"事件 {event_id} 的 history_length={history_length} 超出用户序列长度 {len(history_item_ids)}"
            )

        return {
            "event_id": event_id,
            "user_id": user_id,
            "history_item_ids": list(history_item_ids[:history_length]),
            "history_event_times": list(history_event_times[:history_length]),
            "history_labels": list(history_labels[:history_length]),
        }


_require_int = partial(require_int, error_type=ConfigError)


def _numpy_ints(values: Iterable[object]) -> tuple[object, ...]:
    return tuple(
        int(value) if isinstance(value, np.integer) else value
        for value in values
    )


@dataclass(frozen=True)
class StudentTrainExample:
    """一个 event 的严格历史及固定候选，候选顺序不可在读取时改变。"""

    event_id: str
    history_item_ids: tuple[int, ...]
    history_event_times: tuple[int, ...]
    history_labels: tuple[int, ...]
    candidate_item_ids: tuple[int, ...]
    positive_index: int
    history_hash: str
    candidate_order_hash: str
    hard_labels: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        for name in ("event_id", "history_hash", "candidate_order_hash"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ContractError(f"StudentTrainExample.{name} 必须是非空字符串")

        history_ids = _numpy_ints(self.history_item_ids)
        history_times = _numpy_ints(self.history_event_times)
        history_labels = _numpy_ints(self.history_labels)
        candidate_ids = _numpy_ints(self.candidate_item_ids)
        hard_labels = (
            None if self.hard_labels is None else _numpy_ints(self.hard_labels)
        )
        positive_index = (
            int(self.positive_index)
            if isinstance(self.positive_index, np.integer)
            else self.positive_index
        )
        object.__setattr__(self, "history_item_ids", history_ids)
        object.__setattr__(self, "history_event_times", history_times)
        object.__setattr__(self, "history_labels", history_labels)
        object.__setattr__(self, "candidate_item_ids", candidate_ids)
        object.__setattr__(self, "positive_index", positive_index)
        object.__setattr__(self, "hard_labels", hard_labels)

        if not history_ids:
            raise ContractError("学生历史至少一个事件")
        require_same_length(
            {
                "history_item_ids": history_ids,
                "history_event_times": history_times,
                "history_labels": history_labels,
            },
            error_type=ContractError,
        )
        if any(
            isinstance(item_id, bool) or not isinstance(item_id, int) or item_id <= 0
            for item_id in (*history_ids, *candidate_ids)
        ):
            raise ContractError("学生历史和候选物品 ID 必须是正整数")
        if any(
            isinstance(event_time, bool)
            or not isinstance(event_time, int)
            or event_time < 0
            for event_time in history_times
        ):
            raise ContractError("学生历史 event_time 必须是非负整数")
        require_non_decreasing(
            "学生历史 event_time",
            history_times,
            error_type=ContractError,
        )
        if not candidate_ids:
            raise ContractError("学生固定候选不能为空")
        if (
            isinstance(positive_index, bool)
            or not isinstance(positive_index, int)
            or not 0 <= positive_index < len(candidate_ids)
        ):
            raise ContractError("学生 positive_index 超出固定候选范围")
        if hard_labels is not None and (
            len(hard_labels) != len(candidate_ids)
            or any(label not in (0, 1) for label in hard_labels)
        ):
            raise ContractError("学生 hard_labels 必须与候选等长且只包含 0/1")

def _read_candidate_rows(
    path: str | Path,
    *,
    require_hard_labels: bool,
) -> tuple[dict[str, Any], ...]:
    """只读取候选元数据，按 history_length 过滤空历史，不展开历史序列。"""
    source = Path(path).expanduser()
    if not source.is_file():
        raise ConfigError(f"学生固定候选文件不存在或不是普通文件：{source}")
    try:
        frame = pd.read_parquet(source)
    except ImportError as exc:
        raise ImportError("读取学生 Parquet 需要安装 pyarrow") from exc
    except Exception as exc:
        raise ContractError(f"无法读取学生 Parquet：{source}，原因={exc}") from exc

    missing = sorted(_REQUIRED_PARQUET_COLUMNS - set(frame.columns))
    if missing:
        raise ContractError(f"{source} 缺少必需列：{missing}")
    inline_columns = sorted(_INLINE_HISTORY_COLUMNS.intersection(frame.columns))
    if inline_columns:
        raise ContractError(
            f"{source} 不支持内嵌历史序列列 {inline_columns}；"
            "候选文件只能通过 event_id 引用基础数据重建历史"
        )
    if frame.empty:
        raise ConfigError(f"学生固定候选文件为空：{source}")
    if "schema_version" in frame.columns and not frame["schema_version"].eq(
        STUDENT_TRAIN_SCHEMA_VERSION
    ).all():
        raise ContractError(
            f"{source} 的 schema_version 必须全部为 "
            f"{STUDENT_TRAIN_SCHEMA_VERSION!r}"
        )

    rows: list[dict[str, Any]] = []
    seen_event_ids: set[str] = set()
    has_hard_labels = "hard_labels" in frame.columns
    for row_number, row in enumerate(frame.itertuples(index=False), start=1):
        data = row._asdict()
        event_id = data["event_id"]
        try:
            if not isinstance(event_id, str) or not event_id.strip():
                raise ContractError("event_id 必须是非空字符串")
            history_length = data["history_length"]
            history_length = (
                int(history_length) if isinstance(history_length, np.integer) else history_length
            )
            if (
                isinstance(history_length, bool)
                or not isinstance(history_length, int)
                or history_length < 0
            ):
                raise ContractError("history_length 必须是非负整数")
            if history_length == 0:
                continue
            candidate_ids = _numpy_ints(data["candidate_ids"])
            if not candidate_ids or any(
                isinstance(item_id, bool)
                or not isinstance(item_id, int)
                or item_id <= 0
                for item_id in candidate_ids
            ):
                raise ContractError("candidate_ids 必须是非空正整数序列")
            require_unique(
                "candidate_ids",
                candidate_ids,
                error_type=ContractError,
            )
            if canonical_hash(candidate_ids) != data["candidate_order_hash"]:
                raise ContractError("candidate_ids 与 candidate_order_hash 不一致")
            candidate_row = {
                "event_id": event_id,
                "user_id": data["user_id"],
                "history_length": history_length,
                "candidate_item_ids": candidate_ids,
                "positive_index": data["positive_index"],
                "history_hash": data["history_hash"],
                "candidate_order_hash": data["candidate_order_hash"],
                "hard_labels": data.get("hard_labels") if has_hard_labels else None,
                "source": str(source),
                "row_number": row_number,
            }
        except (ContractError, KeyError, TypeError, ValueError) as exc:
            raise ContractError(
                f"{source}:row={row_number} 学生候选元数据非法：{exc}"
            ) from exc

        if event_id in seen_event_ids:
            raise ContractError(f"{source}:row={row_number} event_id 重复")
        if require_hard_labels and candidate_row["hard_labels"] is None:
            raise ContractError("label_bce 要求每个训练事件都包含 hard_labels")
        seen_event_ids.add(event_id)
        rows.append(candidate_row)

    if not rows:
        raise ConfigError(f"{source} 过滤空严格历史后，没有可用学生训练样本")
    return tuple(rows)


def _example_from_row(
    row: Mapping[str, Any],
    history_accessor: HistoryAccessorProtocol,
    *,
    validate_history_hash: bool = True,
) -> StudentTrainExample:
    event_id = row["event_id"]
    user_id = row["user_id"]
    history_length = row["history_length"]
    try:
        history = history_accessor.get(event_id, user_id, history_length)
        if not isinstance(history, Mapping):
            raise ContractError("history_accessor.get() 必须返回 Mapping")
        example = StudentTrainExample(
            event_id=event_id,
            history_item_ids=history["history_item_ids"],
            history_event_times=history["history_event_times"],
            history_labels=history["history_labels"],
            candidate_item_ids=row["candidate_item_ids"],
            positive_index=row["positive_index"],
            history_hash=row["history_hash"],
            candidate_order_hash=row["candidate_order_hash"],
            hard_labels=row["hard_labels"],
        )
    except (ContractError, KeyError, TypeError, ValueError) as exc:
        raise ContractError(
            f"{row['source']}:row={row['row_number']} "
            f"重建 event={event_id} 严格历史失败：{exc}"
        ) from exc

    if validate_history_hash:
        actual_hash = canonical_hash({
            "item_ids": example.history_item_ids,
            "event_times": example.history_event_times,
        })
        if actual_hash != row["history_hash"]:
            raise ContractError(f"{event_id} 重建历史与候选文件 history_hash 不一致")
    return example


class StudentTrainDataset(Dataset[StudentTrainExample]):
    """候选元数据常驻内存，仅在 __getitem__ 时恢复当前事件历史。"""

    def __init__(
        self,
        candidate_rows: Iterable[Mapping[str, Any]],
        *,
        history_accessor: HistoryAccessorProtocol,
        require_hard_labels: bool = False,
    ) -> None:
        rows = tuple(dict(row) for row in candidate_rows)
        if not rows:
            raise ConfigError("学生 DataLoader 至少需要一条固定候选样本")
        if require_hard_labels and any(row["hard_labels"] is None for row in rows):
            raise ContractError("label_bce 要求每个训练事件都包含 hard_labels")
        self._rows = rows
        self._history_accessor = history_accessor
        self._validate_history_hash_once = isinstance(
            history_accessor,
            ParquetHistoryAccessor,
        )
        self._history_hash_validated = bytearray(len(rows))

    @classmethod
    def from_parquet(
        cls,
        path: str | Path,
        *,
        history_accessor: HistoryAccessorProtocol | None = None,
        require_hard_labels: bool = False,
    ) -> "StudentTrainDataset":
        rows = _read_candidate_rows(
            path,
            require_hard_labels=require_hard_labels,
        )
        if history_accessor is None:
            raise ConfigError(f"{path} 必须传入 history_accessor 重建严格历史")
        return cls(
            rows,
            history_accessor=history_accessor,
            require_hard_labels=require_hard_labels,
        )

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> StudentTrainExample:
        validate_history_hash = not (
            self._validate_history_hash_once
            and self._history_hash_validated[index]
        )
        example = _example_from_row(
            self._rows[index],
            self._history_accessor,
            validate_history_hash=validate_history_hash,
        )
        if self._validate_history_hash_once:
            self._history_hash_validated[index] = 1
        return example


def load_student_train_examples(
    path: str | Path,
    *,
    history_accessor: HistoryAccessorProtocol | None = None,
    require_hard_labels: bool = False,
) -> tuple[StudentTrainExample, ...]:
    """显式展开全部样本；训练 DataLoader 使用 StudentTrainDataset 保持懒加载。"""
    dataset = StudentTrainDataset.from_parquet(
        path,
        history_accessor=history_accessor,
        require_hard_labels=require_hard_labels,
    )
    return tuple(dataset[index] for index in range(len(dataset)))


@dataclass(frozen=True)
class StudentBatchCollator:
    """历史保留最近 N 条并右侧补零；不插入 target、不重排候选。"""

    max_history_length: int
    candidate_count: int
    num_embeddings: int
    task_id: str
    view_id: str

    def __post_init__(self) -> None:
        _require_int("dataloader.max_history_length", self.max_history_length, minimum=1)
        _require_int("dataset.candidate_count", self.candidate_count, minimum=1)
        _require_int("model.num_embeddings", self.num_embeddings, minimum=2)
        for name in ("task_id", "view_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(f"dataset.{name} 必须是非空字符串")

    def __call__(self, examples: Sequence[StudentTrainExample]) -> TrainBatch:
        batch = tuple(examples)
        if not batch:
            raise ContractError("学生 collate 不接受空 batch")
        if any(not isinstance(example, StudentTrainExample) for example in batch):
            raise ContractError("学生 collate 只接受 StudentTrainExample")
        if any(
            len(example.candidate_item_ids) != self.candidate_count
            for example in batch
        ):
            raise ContractError("每个事件的候选数必须等于 dataset.candidate_count")
        if any(
            item_id >= self.num_embeddings
            for example in batch
            for item_id in (
                *example.history_item_ids,
                *example.candidate_item_ids,
            )
        ):
            raise ContractError("学生样本包含超出 num_embeddings 的物品 ID")
        has_labels = [example.hard_labels is not None for example in batch]
        if any(has_labels) and not all(has_labels):
            raise ContractError("同一 batch 的 hard_labels 必须全部存在或全部缺失")

        batch_size = len(batch)
        history_ids = torch.zeros(
            (batch_size, self.max_history_length),
            dtype=torch.long,
        )
        history_times = torch.zeros_like(history_ids)
        history_labels = torch.zeros_like(history_ids, dtype=torch.float32)
        padding_mask = torch.ones(history_ids.shape, dtype=torch.bool)
        candidate_ids = torch.zeros(
            (batch_size, self.candidate_count),
            dtype=torch.long,
        )
        positive_index = torch.zeros(batch_size, dtype=torch.long)

        for row, example in enumerate(batch):
            recent_ids = example.history_item_ids[-self.max_history_length:]
            recent_times = example.history_event_times[-self.max_history_length:]
            recent_labels = example.history_labels[-self.max_history_length:]
            history_length = len(recent_ids)
            history_ids[row, :history_length] = torch.tensor(recent_ids)
            history_times[row, :history_length] = torch.tensor(recent_times)
            history_labels[row, :history_length] = torch.tensor(recent_labels)
            padding_mask[row, :history_length] = False
            candidate_ids[row] = torch.tensor(example.candidate_item_ids)
            positive_index[row] = example.positive_index

        hard_labels = (
            torch.tensor(
                [example.hard_labels for example in batch],
                dtype=torch.float32,
            )
            if all(has_labels)
            else None
        )
        return TrainBatch(
            history=HistoryBatch(
                item_ids=history_ids,
                event_times=history_times,
                padding_mask=padding_mask,
                labels=history_labels,
                history_hashes=tuple(example.history_hash for example in batch),
            ),
            candidates=CandidateBatch(
                item_ids=candidate_ids,
                positive_index=positive_index,
                candidate_order_hashes=tuple(
                    example.candidate_order_hash for example in batch
                ),
            ),
            hard_labels=hard_labels,
            event_ids=tuple(example.event_id for example in batch),
            task_id=self.task_id,
            view_id=self.view_id,
        )


def build_student_dataloader(
    candidate_path: str | Path,
    *,
    model_config: HSTUConfig,
    loader_config: HSTUDataLoaderConfig,
    candidate_count: int,
    task_id: str,
    view_id: str,
    training: bool,
    history_accessor: HistoryAccessorProtocol | None = None,
    require_hard_labels: bool = False,
    rank: int = 0,
    world_size: int = 1,
) -> DataLoader[TrainBatch]:
    """构造可直接传给 StudentTrainer 的 S0／SKD 固定候选 DataLoader。"""
    if not isinstance(model_config, HSTUConfig) or model_config.role != "student":
        raise ConfigError("学生固定候选 DataLoader 要求 role=student 的 HSTUConfig")
    if not isinstance(loader_config, HSTUDataLoaderConfig):
        raise ConfigError("loader_config 必须是 HSTUDataLoaderConfig")
    if not isinstance(training, bool) or not isinstance(require_hard_labels, bool):
        raise ConfigError("training 和 require_hard_labels 必须是 bool")
    _require_int("dataloader.rank", rank, minimum=0)
    _require_int("dataloader.world_size", world_size, minimum=1)
    if rank >= world_size:
        raise ConfigError("dataloader.rank 必须小于 world_size")

    if not isinstance(candidate_path, (str, Path)):
        raise ConfigError("学生 DataLoader 只接受固定候选 Parquet 路径")
    dataset = StudentTrainDataset.from_parquet(
        candidate_path,
        history_accessor=history_accessor,
        require_hard_labels=require_hard_labels,
    )
    collator = StudentBatchCollator(
        max_history_length=model_config.max_sequence_len + model_config.max_output_len,
        candidate_count=candidate_count,
        num_embeddings=model_config.num_embeddings,
        task_id=task_id,
        view_id=view_id,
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