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

"""rec_distill.models.student_dataloader 的最小粒度参数化单元测试。"""

from __future__ import annotations

from typing import Any

import torch
import pytest
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler

from rec_distill.core.hashing import canonical_hash
from rec_distill.core.errors import ConfigError, ContractError
import rec_distill.models.student_dataloader as student_dataloader_module
from rec_distill.models.adapters.hstu.config import HSTUConfig
from rec_distill.models.adapters.hstu.dataloader import HSTUDataLoaderConfig
from rec_distill.models.student_dataloader import (
    ParquetHistoryAccessor,
    StudentBatchCollator,
    StudentTrainDataset,
    StudentTrainExample,
    build_student_dataloader,
    load_student_train_examples,
    _read_candidate_rows,
)


HISTORY_HASH = canonical_hash({"item_ids": (1, 2), "event_times": (10, 20)})
CANDIDATE_ORDER_HASH = canonical_hash((3, 4))


class StubHistoryAccessor:
    """内存历史数据源；非 ParquetHistoryAccessor，因此每次读取都校验哈希。"""

    def __init__(self, sequences: dict | None = None) -> None:
        self._sequences = sequences or {
            "user-1": {
                "item_ids": [1, 2, 3],
                "event_times": [10, 20, 30],
                "labels": [0, 1, 0],
            },
        }

    def get(self, event_id: str, user_id: str, history_length: int):
        sequence = self._sequences[user_id]
        return {
            "event_id": event_id,
            "user_id": user_id,
            "history_item_ids": sequence["item_ids"][:history_length],
            "history_event_times": sequence["event_times"][:history_length],
            "history_labels": sequence["labels"][:history_length],
        }


def make_example(**overrides: Any) -> StudentTrainExample:
    payload = {
        "event_id": "event-1",
        "history_item_ids": (1, 2, 3),
        "history_event_times": (10, 20, 30),
        "history_labels": (0, 1, 0),
        "candidate_item_ids": (3, 4),
        "positive_index": 1,
        "history_hash": "history-hash",
        "candidate_order_hash": "candidate-hash",
        "hard_labels": None,
    }
    payload.update(overrides)
    return StudentTrainExample(**payload)


def make_candidate_row(**overrides: Any) -> dict:
    row = {
        "event_id": "event-1",
        "user_id": "user-1",
        "history_length": 2,
        "candidate_item_ids": (3, 4),
        "positive_index": 1,
        "history_hash": HISTORY_HASH,
        "candidate_order_hash": CANDIDATE_ORDER_HASH,
        "hard_labels": None,
        "source": "memory",
        "row_number": 1,
    }
    row.update(overrides)
    return row


def make_parquet_record(**overrides: Any) -> dict:
    record = {
        "event_id": "event-1",
        "user_id": "user-1",
        "history_length": 2,
        "candidate_ids": [3, 4],
        "positive_index": 1,
        "history_hash": HISTORY_HASH,
        "candidate_order_hash": CANDIDATE_ORDER_HASH,
    }
    record.update(overrides)
    return record


def make_frame(records: list | None = None) -> pd.DataFrame:
    if records is None:
        records = [make_parquet_record()]
    return pd.DataFrame(records)


def make_hstu_config(**overrides: Any) -> HSTUConfig:
    parameters = {
        "model_type": "hstu",
        "role": "student",
        "upstream_commit": "a" * 40,
        "config_version": "test-v1",
        "max_sequence_len": 4,
        "max_output_len": 0,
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


def patch_read_parquet(monkeypatch, frame: pd.DataFrame) -> None:
    monkeypatch.setattr(
        student_dataloader_module.pd,
        "read_parquet",
        lambda source: frame,
    )


def make_dataset(**row_overrides: Any) -> StudentTrainDataset:
    return StudentTrainDataset(
        [make_candidate_row(**row_overrides)],
        history_accessor=StubHistoryAccessor(),
    )


def test_example_converts_numpy_scalars() -> None:
    example = make_example(
        history_item_ids=(np.int64(1), np.int64(2), np.int64(3)),
        history_event_times=(np.int64(10), np.int64(20), np.int64(30)),
        history_labels=(np.int64(0), np.int64(1), np.int64(0)),
        candidate_item_ids=(np.int64(3), np.int64(4)),
        positive_index=np.int64(1),
    )

    assert example.history_item_ids == (1, 2, 3)
    assert all(type(item) is int for item in example.history_item_ids)
    assert type(example.positive_index) is int


def test_example_accepts_hard_labels() -> None:
    example = make_example(hard_labels=(0, 1))

    assert example.hard_labels == (0, 1)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"event_id": " "}, "StudentTrainExample.event_id 必须是非空字符串"),
        ({"history_hash": ""}, "StudentTrainExample.history_hash 必须是非空字符串"),
        ({"candidate_order_hash": ""}, "candidate_order_hash 必须是非空字符串"),
        ({"history_item_ids": ()}, "学生历史至少一个事件"),
        ({"history_event_times": (10, 20)}, "序列长度不一致"),
        ({"history_labels": (0, 1)}, "序列长度不一致"),
        ({"history_item_ids": (1, 0, 3)}, "物品 ID 必须是正整数"),
        ({"history_item_ids": (1, True, 3)}, "物品 ID 必须是正整数"),
        ({"candidate_item_ids": (3, -4)}, "物品 ID 必须是正整数"),
        ({"history_event_times": (10, 20, -1)}, "event_time 必须是非负整数"),
        ({"history_event_times": (10, 5, 30)}, "必须按非递减顺序排列"),
        ({"candidate_item_ids": ()}, "学生固定候选不能为空"),
        ({"positive_index": 2}, "positive_index 超出固定候选范围"),
        ({"positive_index": -1}, "positive_index 超出固定候选范围"),
        ({"positive_index": True}, "positive_index 超出固定候选范围"),
        ({"hard_labels": (0,)}, "hard_labels 必须与候选等长且只包含 0/1"),
        ({"hard_labels": (0, 2)}, "hard_labels 必须与候选等长且只包含 0/1"),
    ],
)
def test_example_rejects_invalid_values(overrides: dict, match: str) -> None:
    with pytest.raises(ContractError, match=match):
        make_example(**overrides)


def make_collator(**overrides: Any) -> StudentBatchCollator:
    kwargs = {
        "max_history_length": 2,
        "candidate_count": 2,
        "num_embeddings": 32,
        "task_id": "click",
        "view_id": "event",
    }
    kwargs.update(overrides)
    return StudentBatchCollator(**kwargs)


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_history_length": 0},
        {"max_history_length": True},
        {"candidate_count": 0},
        {"num_embeddings": 1},
        {"task_id": ""},
        {"view_id": "  "},
    ],
)
def test_collator_rejects_invalid_config(overrides: dict) -> None:
    with pytest.raises(ConfigError):
        make_collator(**overrides)


def test_collate_keeps_recent_history_and_candidate_order() -> None:
    examples = [
        make_example(),
        make_example(
            event_id="event-2",
            history_item_ids=(7, 8),
            history_event_times=(5, 6),
            history_labels=(1, 0),
            candidate_item_ids=(9, 10),
            positive_index=0,
        ),
    ]

    batch = make_collator()(examples)

    # 第一条样本历史被截断为最近两条 (2,3)，候选顺序保持不变。
    assert batch.history.item_ids.tolist() == [[2, 3], [7, 8]]
    assert batch.history.event_times.tolist() == [[20, 30], [5, 6]]
    assert batch.history.labels.dtype == torch.float32
    assert batch.history.labels.tolist() == [[1.0, 0.0], [1.0, 0.0]]
    assert batch.history.padding_mask.tolist() == [
        [False, False],
        [False, False],
    ]
    assert batch.history.history_hashes == ("history-hash", "history-hash")
    assert batch.candidates.item_ids.tolist() == [[3, 4], [9, 10]]
    assert batch.candidates.positive_index.tolist() == [1, 0]
    assert batch.candidates.candidate_order_hashes == (
        "candidate-hash",
        "candidate-hash",
    )
    assert batch.hard_labels is None
    assert batch.event_ids == ("event-1", "event-2")
    assert batch.task_id == "click"
    assert batch.view_id == "event"


def test_collate_right_pads_short_history() -> None:
    example = make_example(
        history_item_ids=(5,),
        history_event_times=(7,),
        history_labels=(1,),
    )

    batch = make_collator()([example])

    assert batch.history.item_ids.tolist() == [[5, 0]]
    assert batch.history.padding_mask.tolist() == [[False, True]]


def test_collate_emits_hard_labels_when_all_present() -> None:
    examples = [
        make_example(hard_labels=(0, 1)),
        make_example(event_id="event-2", hard_labels=(1, 0)),
    ]

    batch = make_collator()(examples)

    assert batch.hard_labels.dtype == torch.float32
    assert batch.hard_labels.tolist() == [[0.0, 1.0], [1.0, 0.0]]


@pytest.mark.parametrize(
    ("examples", "match"),
    [
        ([], "不接受空 batch"),
        ([object()], "只接受 StudentTrainExample"),
        (
            [make_example(candidate_item_ids=(3, 4, 5))],
            "候选数必须等于 dataset.candidate_count",
        ),
        (
            [make_example(history_item_ids=(100, 2, 3))],
            "超出 num_embeddings",
        ),
        (
            [make_example(), make_example(event_id="event-2", hard_labels=(0, 1))],
            "hard_labels 必须全部存在或全部缺失",
        ),
    ],
)
def test_collate_rejects_invalid_batch(examples: list, match: str) -> None:
    with pytest.raises(ContractError, match=match):
        make_collator()(examples)


def test_dataset_requires_non_empty_rows() -> None:
    with pytest.raises(ConfigError, match="至少需要一条固定候选样本"):
        StudentTrainDataset([], history_accessor=StubHistoryAccessor())


def test_dataset_requires_hard_labels_when_requested() -> None:
    with pytest.raises(ContractError, match="hard_labels"):
        StudentTrainDataset(
            [make_candidate_row()],
            history_accessor=StubHistoryAccessor(),
            require_hard_labels=True,
        )


def test_dataset_getitem_rebuilds_history_prefix() -> None:
    dataset = make_dataset()

    assert len(dataset) == 1
    example = dataset[0]
    assert example.event_id == "event-1"
    assert example.history_item_ids == (1, 2)
    assert example.history_event_times == (10, 20)
    assert example.history_labels == (0, 1)
    assert example.candidate_item_ids == (3, 4)
    assert example.positive_index == 1


def test_dataset_getitem_rejects_history_hash_mismatch() -> None:
    dataset = make_dataset(history_hash="0" * 64)

    with pytest.raises(ContractError, match="history_hash 不一致"):
        dataset[0]


def test_dataset_getitem_rejects_non_mapping_history() -> None:
    class BadAccessor:
        def get(self, event_id, user_id, history_length):
            return [1, 2]

    dataset = StudentTrainDataset(
        [make_candidate_row()],
        history_accessor=BadAccessor(),
    )

    with pytest.raises(ContractError, match="必须返回 Mapping"):
        dataset[0]


def test_dataset_from_parquet_requires_history_accessor(monkeypatch) -> None:
    monkeypatch.setattr(
        student_dataloader_module,
        "_read_candidate_rows",
        lambda path, *, require_hard_labels: (make_candidate_row(),),
    )

    with pytest.raises(ConfigError, match="必须传入 history_accessor"):
        StudentTrainDataset.from_parquet("unused.parquet")


def test_read_candidate_rows_requires_existing_file(tmp_path) -> None:
    with pytest.raises(ConfigError, match="不存在或不是普通文件"):
        _read_candidate_rows(
            tmp_path / "missing.parquet",
            require_hard_labels=False,
        )


def test_read_candidate_rows_parses_valid_records(tmp_path, monkeypatch) -> None:
    path = tmp_path / "candidates.parquet"
    path.touch()
    patch_read_parquet(monkeypatch, make_frame())

    rows = _read_candidate_rows(path, require_hard_labels=False)

    assert len(rows) == 1
    row = rows[0]
    assert row["event_id"] == "event-1"
    assert row["candidate_item_ids"] == (3, 4)
    assert row["history_length"] == 2
    assert row["source"] == str(path)
    assert row["row_number"] == 1
    assert row["hard_labels"] is None


def test_read_candidate_rows_skips_zero_history_length(tmp_path, monkeypatch) -> None:
    path = tmp_path / "candidates.parquet"
    path.touch()
    frame = make_frame([
        make_parquet_record(event_id="empty", history_length=0),
        make_parquet_record(event_id="kept"),
    ])
    patch_read_parquet(monkeypatch, frame)

    rows = _read_candidate_rows(path, require_hard_labels=False)

    assert [row["event_id"] for row in rows] == ["kept"]


def test_read_candidate_rows_rejects_all_empty_history(tmp_path, monkeypatch) -> None:
    path = tmp_path / "candidates.parquet"
    path.touch()
    patch_read_parquet(
        monkeypatch,
        make_frame([make_parquet_record(history_length=0)]),
    )

    with pytest.raises(ConfigError, match="没有可用学生训练样本"):
        _read_candidate_rows(path, require_hard_labels=False)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda frame: frame.drop(columns=["history_hash"]), "缺少必需列"),
        (
            lambda frame: frame.assign(history_item_ids=[[1, 2]]),
            "不支持内嵌历史序列列",
        ),
        (lambda frame: frame.iloc[0:0], "学生固定候选文件为空"),
        (lambda frame: frame.assign(schema_version="other"), "schema_version 必须全部为"),
        (lambda frame: frame.assign(event_id=""), "学生候选元数据非法"),
        (lambda frame: frame.assign(history_length=-1), "学生候选元数据非法"),
        (lambda frame: frame.assign(candidate_ids=[[]]), "学生候选元数据非法"),
        (lambda frame: frame.assign(candidate_ids=[[3, 3]]), "学生候选元数据非法"),
        (lambda frame: frame.assign(candidate_order_hash="0" * 64), "学生候选元数据非法"),
        (
            lambda frame: pd.concat([frame, frame], ignore_index=True),
            "event_id 重复",
        ),
    ],
)
def test_read_candidate_rows_rejects_invalid_frames(
    tmp_path,
    monkeypatch,
    mutate,
    match: str,
) -> None:
    path = tmp_path / "candidates.parquet"
    path.touch()
    patch_read_parquet(monkeypatch, mutate(make_frame()))

    with pytest.raises((ConfigError, ContractError), match=match):
        _read_candidate_rows(path, require_hard_labels=False)


def test_read_candidate_rows_requires_hard_labels_for_bce(tmp_path, monkeypatch) -> None:
    path = tmp_path / "candidates.parquet"
    path.touch()
    patch_read_parquet(monkeypatch, make_frame())

    with pytest.raises(ContractError, match="label_bce 要求每个训练事件都包含 hard_labels"):
        _read_candidate_rows(path, require_hard_labels=True)


def make_sequence_frame(records: list | None = None) -> pd.DataFrame:
    if records is None:
        records = [
            {
                "user_id": "user-1",
                "item_ids": [1, 2, 3],
                "event_times": [10, 20, 30],
                "labels": [0, 1, 0],
            },
        ]
    return pd.DataFrame(records)


def test_history_accessor_requires_existing_file(tmp_path) -> None:
    with pytest.raises(ConfigError, match="用户序列文件不存在"):
        ParquetHistoryAccessor(user_sequences_path=tmp_path / "missing.parquet")


def test_history_accessor_returns_history_prefix(tmp_path, monkeypatch) -> None:
    path = tmp_path / "sequences.parquet"
    path.touch()
    patch_read_parquet(monkeypatch, make_sequence_frame())
    accessor = ParquetHistoryAccessor(user_sequences_path=path)

    history = accessor.get("event-1", "user-1", 2)

    assert history["event_id"] == "event-1"
    assert history["user_id"] == "user-1"
    assert history["history_item_ids"] == [1, 2]
    assert history["history_event_times"] == [10, 20]
    assert history["history_labels"] == [0, 1]


def test_history_accessor_rejects_unknown_user(tmp_path, monkeypatch) -> None:
    path = tmp_path / "sequences.parquet"
    path.touch()
    patch_read_parquet(monkeypatch, make_sequence_frame())
    accessor = ParquetHistoryAccessor(user_sequences_path=path)

    with pytest.raises(ContractError, match="找不到用户"):
        accessor.get("event-1", "ghost", 1)


def test_history_accessor_rejects_overlong_history(tmp_path, monkeypatch) -> None:
    path = tmp_path / "sequences.parquet"
    path.touch()
    patch_read_parquet(monkeypatch, make_sequence_frame())
    accessor = ParquetHistoryAccessor(user_sequences_path=path)

    with pytest.raises(ContractError, match="超出用户序列长度"):
        accessor.get("event-1", "user-1", 4)


def test_history_accessor_rejects_duplicate_users(tmp_path, monkeypatch) -> None:
    path = tmp_path / "sequences.parquet"
    path.touch()
    frame = make_sequence_frame()
    patch_read_parquet(monkeypatch, pd.concat([frame, frame], ignore_index=True))

    with pytest.raises(ContractError, match="user_id 重复"):
        ParquetHistoryAccessor(user_sequences_path=path)


def test_history_accessor_rejects_missing_columns(tmp_path, monkeypatch) -> None:
    path = tmp_path / "sequences.parquet"
    path.touch()
    patch_read_parquet(monkeypatch, make_sequence_frame().drop(columns=["labels"]))

    with pytest.raises(ContractError, match="缺少用户序列必需列"):
        ParquetHistoryAccessor(user_sequences_path=path)


def test_history_accessor_rejects_mismatched_lengths(tmp_path, monkeypatch) -> None:
    path = tmp_path / "sequences.parquet"
    path.touch()
    frame = make_sequence_frame([
        {
            "user_id": "user-1",
            "item_ids": [1, 2, 3],
            "event_times": [10, 20, 30],
            "labels": [0, 1],
        },
    ])
    patch_read_parquet(monkeypatch, frame)

    with pytest.raises(ContractError, match="序列长度不一致"):
        ParquetHistoryAccessor(user_sequences_path=path)


def test_load_student_train_examples_expands_dataset(tmp_path, monkeypatch) -> None:
    path = tmp_path / "candidates.parquet"
    path.touch()
    patch_read_parquet(monkeypatch, make_frame())

    examples = load_student_train_examples(
        path,
        history_accessor=StubHistoryAccessor(),
    )

    assert len(examples) == 1
    assert examples[0].history_item_ids == (1, 2)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"model_config": object()}, "role=student"),
        ({"loader_config": object()}, "loader_config 必须是 HSTUDataLoaderConfig"),
        ({"training": 1}, "training 和 require_hard_labels 必须是 bool"),
        ({"require_hard_labels": 1}, "training 和 require_hard_labels 必须是 bool"),
        ({"rank": -1}, "dataloader.rank"),
        ({"world_size": 0}, "dataloader.world_size"),
        ({"rank": 2, "world_size": 2}, "rank 必须小于 world_size"),
    ],
)
def test_build_student_dataloader_rejects_invalid_arguments(
    overrides: dict,
    match: str,
) -> None:
    kwargs = {
        "model_config": make_hstu_config(role="student"),
        "loader_config": HSTUDataLoaderConfig(batch_size=2),
        "candidate_count": 2,
        "task_id": "click",
        "view_id": "event",
        "training": True,
    }
    kwargs.update(overrides)

    with pytest.raises(ConfigError, match=match):
        build_student_dataloader("unused.parquet", **kwargs)


def test_build_student_dataloader_rejects_teacher_config() -> None:
    with pytest.raises(ConfigError, match="role=student"):
        build_student_dataloader(
            "unused.parquet",
            model_config=make_hstu_config(role="teacher"),
            loader_config=HSTUDataLoaderConfig(batch_size=2),
            candidate_count=2,
            task_id="click",
            view_id="event",
            training=True,
        )


def test_build_student_dataloader_rejects_non_path_input() -> None:
    with pytest.raises(ConfigError, match="只接受固定候选 Parquet 路径"):
        build_student_dataloader(
            123,
            model_config=make_hstu_config(role="student"),
            loader_config=HSTUDataLoaderConfig(batch_size=2),
            candidate_count=2,
            task_id="click",
            view_id="event",
            training=True,
        )


@pytest.mark.parametrize(
    ("training", "sampler_type"),
    [(True, RandomSampler), (False, SequentialSampler)],
)
def test_build_student_dataloader_single_rank(
    monkeypatch,
    training: bool,
    sampler_type: type,
) -> None:
    dataset = make_dataset()
    monkeypatch.setattr(
        student_dataloader_module.StudentTrainDataset,
        "from_parquet",
        staticmethod(lambda *args, **kwargs: dataset),
    )

    loader = build_student_dataloader(
        "ignored.parquet",
        model_config=make_hstu_config(role="student"),
        loader_config=HSTUDataLoaderConfig(batch_size=2),
        candidate_count=2,
        task_id="click",
        view_id="event",
        training=training,
    )

    assert isinstance(loader, DataLoader)
    assert loader.batch_size == 2
    assert loader.drop_last is training
    assert isinstance(loader.sampler, sampler_type)
    assert isinstance(loader.collate_fn, StudentBatchCollator)
    # max_history_length = max_sequence_len + max_output_len = 4。
    assert loader.collate_fn.max_history_length == 4
    assert loader.collate_fn.candidate_count == 2


def test_build_student_dataloader_distributed_sampler(monkeypatch) -> None:
    dataset = make_dataset()
    monkeypatch.setattr(
        student_dataloader_module.StudentTrainDataset,
        "from_parquet",
        staticmethod(lambda *args, **kwargs: dataset),
    )

    loader = build_student_dataloader(
        "ignored.parquet",
        model_config=make_hstu_config(role="student"),
        loader_config=HSTUDataLoaderConfig(batch_size=2),
        candidate_count=2,
        task_id="click",
        view_id="event",
        training=True,
        rank=1,
        world_size=2,
    )

    assert isinstance(loader.sampler, DistributedSampler)
    assert loader.sampler.num_replicas == 2
    assert loader.sampler.rank == 1
    assert loader.sampler.shuffle is True
    assert loader.sampler.drop_last is True
