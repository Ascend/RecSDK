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

"""rec_distill.core.types 的最小粒度单元测试。"""

import re
from dataclasses import replace

import torch
import pytest

from rec_distill.core import types
from rec_distill.core.errors import ContractError


def make_history(batch_size=2, sequence_length=3):
    return types.HistoryBatch(
        item_ids=torch.ones((batch_size, sequence_length), dtype=torch.int64),
        event_times=torch.ones((batch_size, sequence_length), dtype=torch.int64),
        padding_mask=torch.zeros((batch_size, sequence_length), dtype=torch.bool),
        labels=torch.zeros((batch_size, sequence_length), dtype=torch.float32),
        history_hashes=tuple(f"history-{index}" for index in range(batch_size)),
    )


def make_candidate(batch_size=2, candidate_count=3):
    return types.CandidateBatch(
        item_ids=torch.ones((batch_size, candidate_count), dtype=torch.int64),
        positive_index=torch.zeros(batch_size, dtype=torch.int64),
        candidate_order_hashes=tuple(
            f"candidates-{index}" for index in range(batch_size)
        ),
    )


def make_train():
    return types.TrainBatch(
        history=make_history(),
        candidates=make_candidate(),
        hard_labels=torch.zeros((2, 3), dtype=torch.float32),
        event_ids=("event-0", "event-1"),
        task_id="click",
        view_id="event",
    )


def make_user_sequence():
    return types.UserSequenceBatch(
        user_ids=("user-0", "user-1"),
        item_ids=torch.ones((2, 3), dtype=torch.int64),
        event_times=torch.ones((2, 3), dtype=torch.int64),
        padding_mask=torch.zeros((2, 3), dtype=torch.bool),
        labels=torch.zeros((2, 3), dtype=torch.float32),
        target_mask=torch.ones((2, 3), dtype=torch.bool),
    )


def make_signal_key(**overrides):
    parameters = {
        "namespace": "ml-1m",
        "event_id": "event-0",
        "task_id": "click",
        "view_id": "event",
        "teacher_version": "teacher-v1",
    }
    parameters.update(overrides)
    return types.SignalKey(**parameters)


def make_signal_record(**overrides):
    parameters = {
        "schema_version": "v1",
        "key": make_signal_key(),
        "checkpoint_sha256": "0" * 64,
        "teacher_train_start": 0,
        "teacher_train_end": 10,
        "teacher_label_cutoff": 11,
        "event_time": 9,
        "feature_cutoff": 9,
        "label_available_time": 10,
        "history_hash": "history-hash",
        "candidate_ids": (10, 11),
        "candidate_order_hash": "candidate-hash",
        "signal_type": "teacher_logits",
        "dtype": "float32",
        "shape": (2,),
        "temperature_applied": 1.0,
        "values": torch.tensor([0.1, 0.2]),
        "commit_id": None,
    }
    parameters.update(overrides)
    return types.SignalRecord(**parameters)


def make_signal_batch(**overrides):
    parameters = {
        "records": (make_signal_record(), None),
        "teacher_logits": torch.zeros((2, 2)),
        "mask": torch.tensor([True, False]),
        "reason_counts": {"missing": 1},
    }
    parameters.update(overrides)
    return types.SignalBatch(**parameters)


def make_commit_info(**overrides):
    parameters = {
        "commit_id": "commit-1",
        "partition": "validation",
        "record_count": 1,
        "manifest_sha256": "0" * 64,
    }
    parameters.update(overrides)
    return types.CommitInfo(**parameters)


def test_history_batch_accepts_matching_two_dimensional_fields():
    history = make_history()

    assert history.item_ids.shape == (2, 3)
    assert history.history_hashes == ("history-0", "history-1")


@pytest.mark.parametrize(
    ("overrides", "expected_message"),
    [
        pytest.param(
            {"item_ids": torch.ones(3, dtype=torch.int64)},
            "HistoryBatch.item_ids 必须是 2 维 Tensor，实际为 1 维",
            id="item-ids-not-2d",
        ),
        pytest.param(
            {"event_times": torch.ones((2, 2), dtype=torch.int64)},
            "Tensor 形状不一致",
            id="event-times-shape",
        ),
        pytest.param(
            {"labels": torch.zeros((2, 2))},
            "Tensor 形状不一致",
            id="labels-shape",
        ),
        pytest.param(
            {"padding_mask": torch.zeros((2, 2), dtype=torch.bool)},
            "Tensor 形状不一致",
            id="padding-mask-shape",
        ),
        pytest.param(
            {"padding_mask": torch.zeros((2, 3), dtype=torch.int64)},
            "HistoryBatch.padding_mask dtype 必须为 torch.bool",
            id="padding-mask-dtype",
        ),
        pytest.param(
            {"history_hashes": ("only-one",)},
            "HistoryBatch.history_hashes 长度必须等于 batch size",
            id="hash-count",
        ),
    ],
)
def test_history_batch_rejects_each_invalid_contract(overrides, expected_message):
    with pytest.raises(ContractError, match=re.escape(expected_message)):
        replace(make_history(), **overrides)


def test_candidate_batch_accepts_non_empty_candidates():
    candidates = make_candidate()

    assert candidates.item_ids.shape == (2, 3)
    assert candidates.positive_index.shape == (2,)


@pytest.mark.parametrize(
    ("overrides", "expected_message"),
    [
        pytest.param(
            {"item_ids": torch.ones(3, dtype=torch.int64)},
            "CandidateBatch.item_ids 必须是 2 维 Tensor",
            id="item-ids-not-2d",
        ),
        pytest.param(
            {"item_ids": torch.ones((2, 0), dtype=torch.int64)},
            "CandidateBatch 至少需要一个候选",
            id="zero-candidates",
        ),
        pytest.param(
            {"positive_index": [0, 0]},
            "CandidateBatch.positive_index 必须是 Tensor",
            id="positive-index-not-tensor",
        ),
        pytest.param(
            {"positive_index": torch.zeros((2, 1), dtype=torch.int64)},
            "CandidateBatch.positive_index 必须是 1 维 Tensor，实际为 2 维",
            id="positive-index-not-1d",
        ),
        pytest.param(
            {"positive_index": torch.zeros(3, dtype=torch.int64)},
            "CandidateBatch.positive_index 必须为 [B]",
            id="positive-index-shape",
        ),
        pytest.param(
            {"positive_index": torch.zeros(2, dtype=torch.int32)},
            "CandidateBatch.positive_index dtype 必须为 torch.long，"
            "实际为 torch.int32",
            id="positive-index-dtype",
        ),
        pytest.param(
            {"positive_index": torch.tensor([-1, 0], dtype=torch.int64)},
            "CandidateBatch.positive_index 必须位于 [0, 3)",
            id="positive-index-negative",
        ),
        pytest.param(
            {"positive_index": torch.tensor([0, 3], dtype=torch.int64)},
            "CandidateBatch.positive_index 必须位于 [0, 3)",
            id="positive-index-upper-bound",
        ),
        pytest.param(
            {"candidate_order_hashes": ("only-one",)},
            "CandidateBatch.candidate_order_hashes 长度必须等于 B",
            id="hash-count",
        ),
    ],
)
def test_candidate_batch_rejects_each_invalid_contract(overrides, expected_message):
    with pytest.raises(ContractError, match=re.escape(expected_message)):
        replace(make_candidate(), **overrides)


@pytest.mark.parametrize("hard_labels", [None, torch.zeros(2)])
def test_train_batch_accepts_optional_hard_labels(hard_labels):
    train = replace(make_train(), hard_labels=hard_labels)

    assert train.hard_labels is hard_labels
    assert train.task_id == "click"
    assert train.view_id == "event"


@pytest.mark.parametrize(
    ("overrides", "expected_message"),
    [
        pytest.param(
            {"candidates": make_candidate(batch_size=1)},
            "TrainBatch 的历史与候选 batch size 不一致",
            id="candidate-batch-size",
        ),
        pytest.param(
            {"event_ids": ("event-0",)},
            "TrainBatch.event_ids 长度必须等于 B_event",
            id="event-count",
        ),
        pytest.param(
            {"task_id": ""},
            "TrainBatch.task_id/view_id 不能为空",
            id="empty-task",
        ),
        pytest.param(
            {"view_id": ""},
            "TrainBatch.task_id/view_id 不能为空",
            id="empty-view",
        ),
        pytest.param(
            {"hard_labels": torch.zeros((3, 3))},
            "TrainBatch.hard_labels 的第一维必须等于 B_event",
            id="hard-label-batch-size",
        ),
    ],
)
def test_train_batch_rejects_each_invalid_contract(overrides, expected_message):
    with pytest.raises(ContractError, match=re.escape(expected_message)):
        replace(make_train(), **overrides)


def test_user_sequence_batch_accepts_aligned_user_sequences():
    batch = make_user_sequence()

    assert batch.item_ids.shape == (2, 3)
    assert batch.user_ids == ("user-0", "user-1")


@pytest.mark.parametrize(
    ("overrides", "expected_message"),
    [
        pytest.param(
            {"item_ids": torch.ones(3, dtype=torch.int64)},
            "UserSequenceBatch.item_ids 必须是 2 维 Tensor",
            id="item-ids-not-2d",
        ),
        pytest.param(
            {"event_times": torch.ones((2, 2), dtype=torch.int64)},
            "Tensor 形状不一致",
            id="event-times-shape",
        ),
        pytest.param(
            {"padding_mask": torch.zeros((2, 2), dtype=torch.bool)},
            "Tensor 形状不一致",
            id="padding-mask-shape",
        ),
        pytest.param(
            {"labels": torch.zeros((2, 2))},
            "Tensor 形状不一致",
            id="labels-shape",
        ),
        pytest.param(
            {"target_mask": torch.ones((2, 2), dtype=torch.bool)},
            "Tensor 形状不一致",
            id="target-mask-shape",
        ),
        pytest.param(
            {"padding_mask": torch.zeros((2, 3), dtype=torch.int64)},
            "UserSequenceBatch.padding_mask dtype 必须为 torch.bool",
            id="padding-mask-dtype",
        ),
        pytest.param(
            {"target_mask": torch.ones((2, 3), dtype=torch.int64)},
            "UserSequenceBatch.target_mask dtype 必须为 torch.bool",
            id="target-mask-dtype",
        ),
        pytest.param(
            {"user_ids": ("user-0",)},
            "UserSequenceBatch.user_ids 长度必须等于 B_user",
            id="user-count",
        ),
    ],
)
def test_user_sequence_batch_rejects_each_invalid_contract(
    overrides,
    expected_message,
):
    with pytest.raises(ContractError, match=re.escape(expected_message)):
        replace(make_user_sequence(), **overrides)


@pytest.mark.parametrize("history_vector", [None, torch.ones((2, 4))])
def test_model_output_accepts_optional_two_dimensional_history(history_vector):
    output = types.ModelOutput(
        candidate_logits=torch.zeros((2, 3)),
        history_vector=history_vector,
    )

    assert output.candidate_logits.shape == (2, 3)
    assert output.history_vector is history_vector


@pytest.mark.parametrize(
    ("candidate_logits", "history_vector", "expected_message"),
    [
        pytest.param(
            torch.zeros(3),
            None,
            "ModelOutput.candidate_logits 必须是 2 维 Tensor",
            id="logits-not-2d",
        ),
        pytest.param(
            torch.zeros((2, 3)),
            torch.ones(4),
            "ModelOutput.history_vector 必须为 [B,D]",
            id="history-not-2d",
        ),
        pytest.param(
            torch.zeros((2, 3)),
            torch.ones((3, 4)),
            "ModelOutput.history_vector 必须为 [B,D]",
            id="history-batch-size",
        ),
    ],
)
def test_model_output_rejects_invalid_shapes(
    candidate_logits,
    history_vector,
    expected_message,
):
    with pytest.raises(ContractError, match=re.escape(expected_message)):
        types.ModelOutput(candidate_logits, history_vector)


def test_model_output_extras_default_is_independent_per_instance():
    first = types.ModelOutput(torch.zeros((1, 1)))
    second = types.ModelOutput(torch.zeros((1, 1)))

    first.extras["score"] = torch.tensor(1.0)

    assert second.extras == {}


@pytest.mark.parametrize(
    "valid_count",
    [0, 2, torch.tensor(0), torch.tensor(2.0)],
)
def test_loss_result_accepts_scalar_loss_and_valid_count(valid_count):
    result = types.LossResult(torch.tensor(1.5), valid_count)

    assert result.loss_sum.item() == 1.5
    assert result.valid_count is valid_count


@pytest.mark.parametrize(
    ("loss_sum", "valid_count", "expected_message"),
    [
        pytest.param(1.0, 1, "LossResult.loss_sum 必须是 Tensor", id="loss-not-tensor"),
        pytest.param(torch.ones(1), 1, "LossResult.loss_sum 必须是标量", id="loss-not-scalar"),
        pytest.param(
            torch.tensor(1.0),
            torch.ones(1),
            "LossResult.valid_count Tensor 必须是标量",
            id="count-tensor-not-scalar",
        ),
        pytest.param(
            torch.tensor(1.0),
            True,
            "LossResult.valid_count 必须是标量 Tensor 或 int",
            id="count-bool",
        ),
        pytest.param(
            torch.tensor(1.0),
            1.0,
            "LossResult.valid_count 必须是标量 Tensor 或 int",
            id="count-float",
        ),
        pytest.param(
            torch.tensor(1.0),
            -1,
            "LossResult.valid_count 不能为负数",
            id="negative-count",
        ),
    ],
)
def test_loss_result_rejects_invalid_loss_or_count(
    loss_sum,
    valid_count,
    expected_message,
):
    with pytest.raises(ContractError, match=re.escape(expected_message)):
        types.LossResult(loss_sum, valid_count)


def test_signal_key_accepts_non_blank_identifiers():
    key = make_signal_key()

    assert key.namespace == "ml-1m"
    assert key.teacher_version == "teacher-v1"


@pytest.mark.parametrize(
    "field",
    ["namespace", "event_id", "task_id", "view_id", "teacher_version"],
)
@pytest.mark.parametrize("value", ["", "   ", None, 1])
def test_signal_key_rejects_blank_or_non_string_fields(field, value):
    with pytest.raises(ContractError) as exc_info:
        make_signal_key(**{field: value})

    assert str(exc_info.value) == f"SignalKey.{field} 不能为空"


def test_signal_record_accepts_values_with_declared_shape():
    record = make_signal_record()

    assert record.shape == (2,)
    assert record.candidate_ids == (10, 11)
    assert record.commit_id is None


@pytest.mark.parametrize(
    ("overrides", "expected_message"),
    [
        pytest.param(
            {"schema_version": ""},
            "SignalRecord.schema_version 不能为空",
            id="empty-schema",
        ),
        pytest.param(
            {"candidate_ids": ()},
            "SignalRecord.candidate_ids 不能为空",
            id="empty-candidates",
        ),
        pytest.param(
            {"values": [0.1, 0.2]},
            "SignalRecord.values 必须是 Tensor",
            id="values-not-tensor",
        ),
        pytest.param(
            {"shape": (3,)},
            "SignalRecord.shape 必须与 values.shape 一致",
            id="shape-mismatch",
        ),
    ],
)
def test_signal_record_rejects_each_invalid_contract(overrides, expected_message):
    with pytest.raises(ContractError, match=re.escape(expected_message)):
        make_signal_record(**overrides)


def test_signal_batch_accepts_aligned_records_logits_and_mask():
    batch = make_signal_batch()

    assert len(batch.records) == 2
    assert batch.teacher_logits.shape == (2, 2)
    assert batch.mask.tolist() == [True, False]
    assert batch.reason_counts == {"missing": 1}


@pytest.mark.parametrize(
    ("overrides", "expected_message"),
    [
        pytest.param(
            {"teacher_logits": torch.zeros(2)},
            "SignalBatch.teacher_logits 必须是 2 维 Tensor",
            id="logits-not-2d",
        ),
        pytest.param(
            {"records": (None,)},
            "SignalBatch.records 长度必须等于 B_event",
            id="record-count",
        ),
        pytest.param(
            {"mask": torch.ones((2, 1), dtype=torch.bool)},
            "SignalBatch.mask 必须为 [B_event]",
            id="mask-shape",
        ),
        pytest.param(
            {"mask": torch.ones(2, dtype=torch.int64)},
            "SignalBatch.mask dtype 必须为 torch.bool",
            id="mask-dtype",
        ),
        pytest.param(
            {"reason_counts": {"missing": -1}},
            "SignalBatch.reason_counts 不能包含负数",
            id="negative-reason-count",
        ),
    ],
)
def test_signal_batch_rejects_each_invalid_contract(overrides, expected_message):
    with pytest.raises(ContractError, match=re.escape(expected_message)):
        make_signal_batch(**overrides)


def test_signal_batch_reason_counts_default_is_independent_per_instance():
    parameters = {
        "records": (None, None),
        "teacher_logits": torch.zeros((2, 2)),
        "mask": torch.tensor([True, False]),
    }
    first = types.SignalBatch(**parameters)
    second = types.SignalBatch(**parameters)

    first.reason_counts["missing"] = 1

    assert second.reason_counts == {}


def test_commit_info_accepts_zero_record_count():
    commit = make_commit_info(record_count=0)

    assert commit.record_count == 0
    assert commit.partition == "validation"


@pytest.mark.parametrize(
    ("overrides", "expected_message"),
    [
        pytest.param(
            {"commit_id": ""},
            "CommitInfo.commit_id/partition 不能为空",
            id="empty-commit-id",
        ),
        pytest.param(
            {"partition": ""},
            "CommitInfo.commit_id/partition 不能为空",
            id="empty-partition",
        ),
        pytest.param(
            {"record_count": -1},
            "CommitInfo.record_count 不能为负数",
            id="negative-record-count",
        ),
        pytest.param(
            {"manifest_sha256": ""},
            "CommitInfo.manifest_sha256 不能为空",
            id="empty-manifest-hash",
        ),
    ],
)
def test_commit_info_rejects_each_invalid_contract(overrides, expected_message):
    with pytest.raises(ContractError, match=re.escape(expected_message)):
        make_commit_info(**overrides)
