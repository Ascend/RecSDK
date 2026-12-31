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

"""rec_distill.models.adapters.hstu.dataloader 的最小粒度参数化单元测试。"""

from __future__ import annotations

from typing import Any

import torch
import pytest
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler

from rec_distill.core.errors import ConfigError, ContractError
import rec_distill.models.adapters.hstu.dataloader as dataloader_module
from rec_distill.models.adapters.hstu.config import HSTUConfig
from rec_distill.models.adapters.hstu.dataloader import (
    HSTUUserSequence,
    HSTUSequenceDataset,
    HSTUDataLoaderConfig,
    HSTUBatchCollator,
    build_hstu_dataloader,
    load_hstu_user_sequences,
    make_hstu_user_sequence_view,
)


def make_sequence(**overrides: Any) -> HSTUUserSequence:
    payload = {
        "user_id": "user-1",
        "item_ids": (1, 2, 3),
        "event_times": (10, 20, 30),
        "labels": (0.0, 1.0, 0.0),
        "target_mask": (False, True, True),
    }
    payload.update(overrides)
    return HSTUUserSequence(**payload)


def make_view_data(**overrides: Any) -> dict:
    data = {
        "user_id": "user-1",
        "item_ids": [1, 2, 3, 4, 5],
        "event_times": [10, 20, 30, 40, 50],
        "labels": [0, 0, 0, 0, 0],
        "event_split_codes": [0, 0, 0, 1, 2],
        "split_counts": [3, 1, 1],
        "event_count": 5,
    }
    data.update(overrides)
    return data


def make_hstu_config(**overrides: Any) -> HSTUConfig:
    parameters = {
        "model_type": "hstu",
        "role": "teacher",
        "upstream_commit": "a" * 40,
        "config_version": "test-v1",
        "max_sequence_len": 4,
        "max_output_len": 1,
        "num_blocks": 1,
        "num_heads": 1,
        "embedding_dim": 4,
        "dqk": 4,
        "dv": 4,
        "num_embeddings": 128,
        "padding_idx": 0,
        "normalization": "softmax_rel_bias",
        "linear_config": "uvqk",
        "linear_activation": "none",
        "linear_dropout_rate": 0.0,
        "attn_dropout_rate": 0.0,
        "enable_relative_attention_bias": False,
        "concat_ua": False,
        "input_dropout_rate": 0.0,
        "user_embedding_norm": "l2_norm",
        "output_norm_eps": 1e-6,
        "compute_dtype": "float32",
        "verbose": False,
        "precision_mode": False,
    }
    parameters.update(overrides)
    return HSTUConfig(**parameters)


def make_collator(**overrides: Any) -> HSTUBatchCollator:
    kwargs = {
        "max_history_length": 3,
        "max_output_length": 1,
        "num_embeddings": 32,
    }
    kwargs.update(overrides)
    return HSTUBatchCollator(**kwargs)


def test_sequence_converts_numpy_scalars() -> None:
    sequence = make_sequence(
        item_ids=(np.int64(1), np.int64(2), np.int64(3)),
        event_times=(np.int64(10), np.int64(20), np.int64(30)),
        labels=(np.int64(0), np.int64(1), np.int64(0)),
        target_mask=(np.bool_(False), np.bool_(True), np.bool_(True)),
    )

    assert sequence.item_ids == (1, 2, 3)
    assert all(type(item) is int for item in sequence.item_ids)
    assert sequence.target_mask == (False, True, True)
    assert all(type(flag) is bool for flag in sequence.target_mask)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"user_id": " "}, "user_id 必须是非空字符串"),
        ({"item_ids": (1,)}, "至少需要两个事件"),
        ({"event_times": (10, 20)}, "序列长度不一致"),
        ({"target_mask": (False, True)}, "序列长度不一致"),
        ({"target_mask": (False, True, 1)}, "target_mask 必须由 bool 组成"),
        ({"target_mask": (True, True, True)}, "首位置不能作为监督标签"),
        ({"item_ids": (1, 0, 3)}, "物品 ID 必须是正整数"),
        ({"item_ids": (1, True, 3)}, "物品 ID 必须是正整数"),
        ({"event_times": (10, 20, -1)}, "event_time 必须是非负整数"),
        ({"event_times": (10, 5, 30)}, "必须按非递减顺序排列"),
    ],
)
def test_sequence_rejects_invalid_values(overrides: dict, match: str) -> None:
    with pytest.raises(ContractError, match=match):
        make_sequence(**overrides)


def test_view_rejects_unknown_split() -> None:
    with pytest.raises(ConfigError, match="不支持的教师序列分区"):
        make_hstu_user_sequence_view(make_view_data(), "test")


def test_view_rejects_missing_fields() -> None:
    data = make_view_data()
    del data["labels"]

    with pytest.raises(ContractError, match="缺少必需字段"):
        make_hstu_user_sequence_view(data, "train")


def test_view_train_prefix() -> None:
    sequence = make_hstu_user_sequence_view(make_view_data(), "train")

    assert sequence.user_id == "user-1"
    assert sequence.item_ids == (1, 2, 3)
    assert sequence.event_times == (10, 20, 30)
    assert sequence.labels == (0, 0, 0)
    assert sequence.target_mask == (False, True, True)


def test_view_validation_prefix_includes_train_history() -> None:
    sequence = make_hstu_user_sequence_view(make_view_data(), "validation")

    assert sequence.item_ids == (1, 2, 3, 4)
    assert sequence.target_mask == (False, False, False, True)


@pytest.mark.parametrize(
    ("split", "split_counts", "codes"),
    [
        ("train", [1, 1, 3], [0, 1, 2, 2, 2]),
        ("validation", [0, 1, 4], [1, 2, 2, 2, 2]),
        ("validation", [2, 0, 3], [0, 0, 2, 2, 2]),
    ],
)
def test_view_returns_none_without_usable_prefix(
    split: str,
    split_counts: list,
    codes: list,
) -> None:
    data = make_view_data(split_counts=split_counts, event_split_codes=codes)

    assert make_hstu_user_sequence_view(data, split) is None


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"split_counts": [3, 1]}, "split_counts 必须依次包含"),
        ({"event_split_codes": [0, 0, 0, 1, 3]}, "只能包含 0、1、2"),
        (
            {"event_split_codes": [True, 0, 0, 1, 2]},
            "event_split_codes 必须由整数 0、1、2 组成",
        ),
        ({"split_counts": [3, -1, 2]}, "split_counts 不能包含负数"),
        (
            {"split_counts": [True, 1, 4]},
            "split_counts 必须由三个非负整数组成",
        ),
        ({"event_count": -1}, "event_count 必须是非负整数"),
        ({"event_count": 4}, "长度必须一致"),
        ({"event_split_codes": [0, 0, 1, 1, 2]}, "数量或分段顺序不一致"),
        ({"event_split_codes": None}, "必须是序列"),
    ],
)
def test_view_rejects_inconsistent_split_metadata(overrides: dict, match: str) -> None:
    with pytest.raises(ContractError, match=match):
        make_hstu_user_sequence_view(make_view_data(**overrides), "train")


def test_sequence_dataset_validates_items() -> None:
    with pytest.raises(ConfigError, match="至少需要一条用户序列"):
        HSTUSequenceDataset([])

    with pytest.raises(ContractError, match="只接受 HSTUUserSequence"):
        HSTUSequenceDataset([object()])


def test_sequence_dataset_len_and_getitem() -> None:
    sequences = [make_sequence(), make_sequence(user_id="user-2")]
    dataset = HSTUSequenceDataset(sequences)

    assert len(dataset) == 2
    assert dataset[0] is sequences[0]
    assert dataset[1].user_id == "user-2"


def test_sequence_dataset_from_parquet_delegates_to_loader(monkeypatch) -> None:
    sequences = (make_sequence(),)
    monkeypatch.setattr(
        dataloader_module,
        "load_hstu_user_sequences",
        lambda path, *, split: sequences,
    )

    dataset = HSTUSequenceDataset.from_parquet("unused.parquet", split="train")

    assert len(dataset) == 1
    assert dataset[0] is sequences[0]


def test_loader_config_defaults() -> None:
    config = HSTUDataLoaderConfig(batch_size=2)

    assert config.num_workers == 0
    assert config.pin_memory is False
    assert config.persistent_workers is False
    assert config.seed == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"batch_size": 0},
        {"batch_size": True},
        {"num_workers": -1},
        {"seed": -1},
        {"pin_memory": 1},
        {"persistent_workers": 1},
        {"persistent_workers": True, "num_workers": 0},
    ],
)
def test_loader_config_rejects_invalid_values(overrides: dict) -> None:
    kwargs = {"batch_size": 2}
    kwargs.update(overrides)

    with pytest.raises(ConfigError):
        HSTUDataLoaderConfig(**kwargs)


def test_collator_padded_length() -> None:
    assert make_collator().padded_length == 4


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_history_length": 0},
        {"max_output_length": 0},
        {"num_embeddings": 1},
    ],
)
def test_collator_rejects_invalid_config(overrides: dict) -> None:
    with pytest.raises(ConfigError):
        make_collator(**overrides)


def test_collate_pads_sequence_to_model_width() -> None:
    batch = make_collator()([make_sequence()])

    assert batch.user_ids == ("user-1",)
    assert batch.item_ids.tolist() == [[1, 2, 3, 0]]
    assert batch.event_times.tolist() == [[10, 20, 30, 0]]
    assert batch.labels.dtype == torch.float32
    assert batch.labels.tolist() == [[0.0, 1.0, 0.0, 0.0]]
    assert batch.padding_mask.tolist() == [[False, False, False, True]]
    assert batch.target_mask.tolist() == [[False, True, True, False]]


def test_collate_truncates_long_sequence_and_clears_first_target() -> None:
    sequence = make_sequence(
        item_ids=(1, 2, 3, 4, 5),
        event_times=(10, 20, 30, 40, 50),
        labels=(0, 0, 0, 0, 0),
        target_mask=(False, True, True, True, True),
    )

    batch = make_collator()([sequence])

    # sequence_start = 5 - 3 - 1 = 1，保留最近四个事件并清除新首位置的监督标记。
    assert batch.item_ids.tolist() == [[2, 3, 4, 5]]
    assert batch.padding_mask.tolist() == [[False, False, False, False]]
    assert batch.target_mask.tolist() == [[False, True, True, True]]


@pytest.mark.parametrize(
    ("sequences", "match"),
    [
        ([], "不接受空 batch"),
        ([object()], "只接受 HSTUUserSequence"),
        ([make_sequence(item_ids=(1, 2, 100))], "超出 num_embeddings"),
    ],
)
def test_collate_rejects_invalid_batch(sequences: list, match: str) -> None:
    with pytest.raises(ContractError, match=match):
        make_collator()(sequences)


def test_load_sequences_requires_existing_file(tmp_path) -> None:
    with pytest.raises(ConfigError, match="HSTU 用户序列文件不存在"):
        load_hstu_user_sequences(tmp_path / "missing.parquet", split="train")


def patch_read_parquet(monkeypatch, frame: pd.DataFrame) -> None:
    monkeypatch.setattr(
        dataloader_module.pd,
        "read_parquet",
        lambda *args, **kwargs: frame,
    )


def make_sequences_frame() -> pd.DataFrame:
    return pd.DataFrame([make_view_data()])


def test_load_sequences_reads_train_view(tmp_path, monkeypatch) -> None:
    path = tmp_path / "sequences.parquet"
    path.touch()
    patch_read_parquet(monkeypatch, make_sequences_frame())

    sequences = load_hstu_user_sequences(path, split="train")

    assert len(sequences) == 1
    assert sequences[0].item_ids == (1, 2, 3)


def test_load_sequences_rejects_empty_frame(tmp_path, monkeypatch) -> None:
    path = tmp_path / "sequences.parquet"
    path.touch()
    patch_read_parquet(monkeypatch, make_sequences_frame().iloc[0:0])

    with pytest.raises(ConfigError, match="HSTU 用户序列文件为空"):
        load_hstu_user_sequences(path, split="train")


def test_load_sequences_rejects_missing_columns(tmp_path, monkeypatch) -> None:
    path = tmp_path / "sequences.parquet"
    path.touch()
    patch_read_parquet(monkeypatch, make_sequences_frame().drop(columns=["labels"]))

    with pytest.raises(ContractError, match="缺少必需列"):
        load_hstu_user_sequences(path, split="train")


def test_load_sequences_rejects_duplicate_users(tmp_path, monkeypatch) -> None:
    path = tmp_path / "sequences.parquet"
    path.touch()
    frame = make_sequences_frame()
    patch_read_parquet(monkeypatch, pd.concat([frame, frame], ignore_index=True))

    with pytest.raises(ContractError, match="出现重复序列"):
        load_hstu_user_sequences(path, split="train")


def test_load_sequences_rejects_when_no_usable_rows(tmp_path, monkeypatch) -> None:
    path = tmp_path / "sequences.parquet"
    path.touch()
    frame = pd.DataFrame([
        make_view_data(split_counts=[1, 1, 3], event_split_codes=[0, 1, 2, 2, 2]),
    ])
    patch_read_parquet(monkeypatch, frame)

    with pytest.raises(ConfigError, match="没有符合条件的教师 train 用户序列"):
        load_hstu_user_sequences(path, split="train")


def test_load_sequences_wraps_row_errors_with_location(tmp_path, monkeypatch) -> None:
    path = tmp_path / "sequences.parquet"
    path.touch()
    frame = pd.DataFrame([make_view_data(event_count=4)])
    patch_read_parquet(monkeypatch, frame)

    with pytest.raises(ContractError, match="row=1 用户序列非法"):
        load_hstu_user_sequences(path, split="train")


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"model_config": object()}, "model_config 必须是 HSTUConfig"),
        (
            {"model_config": make_hstu_config(role="student")},
            "仅用于 role=teacher",
        ),
        ({"loader_config": object()}, "loader_config 必须是 HSTUDataLoaderConfig"),
        ({"training": 1}, "dataloader.training 必须是 bool"),
        ({"rank": -1}, "dataloader.rank"),
        ({"world_size": 0}, "dataloader.world_size"),
        ({"rank": 2, "world_size": 2}, "rank 必须小于 world_size"),
    ],
)
def test_build_dataloader_rejects_invalid_arguments(
    overrides: dict,
    match: str,
) -> None:
    kwargs = {
        "model_config": make_hstu_config(role="teacher"),
        "loader_config": HSTUDataLoaderConfig(batch_size=2),
        "training": True,
    }
    kwargs.update(overrides)

    with pytest.raises(ConfigError, match=match):
        build_hstu_dataloader([make_sequence()], **kwargs)


@pytest.mark.parametrize(
    ("training", "sampler_type"),
    [(True, RandomSampler), (False, SequentialSampler)],
)
def test_build_dataloader_single_rank(
    training: bool,
    sampler_type: type,
) -> None:
    loader = build_hstu_dataloader(
        [make_sequence()],
        model_config=make_hstu_config(role="teacher"),
        loader_config=HSTUDataLoaderConfig(batch_size=2),
        training=training,
    )

    assert isinstance(loader, DataLoader)
    assert loader.batch_size == 2
    assert loader.drop_last is training
    assert isinstance(loader.sampler, sampler_type)
    assert isinstance(loader.collate_fn, HSTUBatchCollator)
    assert loader.collate_fn.max_history_length == 4
    assert loader.collate_fn.max_output_length == 1
    assert loader.collate_fn.num_embeddings == 128


def test_build_dataloader_distributed_sampler() -> None:
    loader = build_hstu_dataloader(
        [make_sequence()],
        model_config=make_hstu_config(role="teacher"),
        loader_config=HSTUDataLoaderConfig(batch_size=2),
        training=False,
        rank=1,
        world_size=2,
    )

    assert isinstance(loader.sampler, DistributedSampler)
    assert loader.sampler.num_replicas == 2
    assert loader.sampler.rank == 1
    assert loader.sampler.shuffle is False
    assert loader.sampler.drop_last is False
