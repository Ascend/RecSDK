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

"""rec_distill.signals.schema 的最小粒度参数化单元测试。"""

from dataclasses import replace

import torch
import pytest

from rec_distill.core import types
from rec_distill.core.errors import SignalError
from rec_distill.core.hashing import canonical_hash
from rec_distill.signals.schema import SignalSchemaValidator


@pytest.mark.parametrize(
    ("overrides", "expected_message"),
    [
        pytest.param({"schema_version": ""}, "schema_version", id="empty-schema"),
        pytest.param({"schema_version": " "}, "schema_version", id="blank-schema"),
        pytest.param({"signal_type": ""}, "signal_type", id="empty-type"),
        pytest.param({"signal_type": "softmax"}, "仅支持", id="unsupported-type"),
        pytest.param({"dtype": "float64"}, "仅支持", id="unsupported-dtype"),
    ],
)
def test_validator_rejects_invalid_configuration(overrides, expected_message):
    with pytest.raises(SignalError, match=expected_message):
        SignalSchemaValidator(**overrides)


@pytest.mark.parametrize(
    "teacher_checkpoints",
    [
        pytest.param(None, id="without-binding"),
        pytest.param({"teacher-v1": "a" * 64}, id="with-binding"),
    ],
)
def test_validator_initializes_and_copies_teacher_checkpoints(teacher_checkpoints):
    validator = SignalSchemaValidator(teacher_checkpoints=teacher_checkpoints)

    assert validator.schema_version == "signal_v1"
    assert validator.signal_type == "logits"
    assert validator.dtype == "float32"
    assert validator.teacher_checkpoints == teacher_checkpoints
    if teacher_checkpoints is not None:
        teacher_checkpoints["teacher-v1"] = "f" * 64
        assert validator.teacher_checkpoints["teacher-v1"] == "a" * 64


@pytest.mark.parametrize("commit_id", [None, "c" * 64])
def test_validate_record_accepts_valid_uncommitted_and_committed_records(
    signal_record_factory,
    commit_id,
):
    record = signal_record_factory(commit_id=commit_id)

    assert SignalSchemaValidator().validate_record(record) is None


@pytest.mark.parametrize("invalid_record", [None, object(), "signal"])
def test_validate_record_rejects_non_signal_record(invalid_record):
    with pytest.raises(SignalError, match="必须是 SignalRecord"):
        SignalSchemaValidator().validate_record(invalid_record)


@pytest.mark.parametrize(
    ("overrides", "expected_message"),
    [
        pytest.param({"schema_version": "signal_v2"}, "schema_version", id="schema"),
        pytest.param({"signal_type": "scores"}, "signal_type", id="type"),
        pytest.param({"dtype": "float64"}, "FP32", id="declared-dtype"),
        pytest.param(
            {"values": torch.tensor([1.0, 2.0], dtype=torch.float64)},
            "FP32",
            id="tensor-dtype",
        ),
        pytest.param({"checkpoint_sha256": "A" * 64}, "checkpoint_sha256", id="checkpoint"),
        pytest.param({"history_hash": "not-a-hash"}, "history_hash", id="history"),
        pytest.param({"candidate_order_hash": "0"}, "candidate_order_hash", id="candidate-hash"),
    ],
)
def test_validate_record_rejects_invalid_identity_fields(
    signal_record_factory,
    overrides,
    expected_message,
):
    record = signal_record_factory(**overrides)

    with pytest.raises(SignalError, match=expected_message):
        SignalSchemaValidator().validate_record(record)


@pytest.mark.parametrize(
    "field",
    [
        "event_time",
        "feature_cutoff",
        "label_available_time",
        "teacher_train_start",
        "teacher_train_end",
        "teacher_label_cutoff",
    ],
)
@pytest.mark.parametrize("invalid_value", [True, -1, 1.5])
def test_validate_record_rejects_invalid_time_values(
    signal_record_factory,
    field,
    invalid_value,
):
    record = signal_record_factory(**{field: invalid_value})

    with pytest.raises(SignalError, match=field):
        SignalSchemaValidator().validate_record(record)


@pytest.mark.parametrize(
    ("overrides", "expected_message"),
    [
        pytest.param(
            {"feature_cutoff": 7, "event_time": 6, "label_available_time": 8},
            "feature_cutoff <= event_time <= label_available_time",
            id="feature-after-event",
        ),
        pytest.param(
            {"event_time": 8, "label_available_time": 7},
            "feature_cutoff <= event_time <= label_available_time",
            id="event-after-label",
        ),
        pytest.param(
            {"teacher_train_start": 6, "teacher_train_end": 5},
            "教师训练时间边界",
            id="train-start-after-end",
        ),
        pytest.param(
            {"teacher_train_end": 9, "teacher_label_cutoff": 8},
            "教师训练时间边界",
            id="train-end-after-label-cutoff",
        ),
    ],
)
def test_validate_record_rejects_invalid_time_ordering(
    signal_record_factory,
    overrides,
    expected_message,
):
    record = signal_record_factory(**overrides)

    with pytest.raises(SignalError, match=expected_message):
        SignalSchemaValidator().validate_record(record)


@pytest.mark.parametrize(
    "candidate_ids",
    [
        pytest.param((0, 20), id="zero"),
        pytest.param((-1, 20), id="negative"),
        pytest.param((True, 20), id="boolean"),
        pytest.param((1.5, 20), id="float"),
        pytest.param((10, 10), id="duplicate"),
    ],
)
def test_validate_record_rejects_invalid_candidate_ids(
    signal_record_factory,
    candidate_ids,
):
    record = signal_record_factory(candidate_ids=candidate_ids)

    with pytest.raises(SignalError, match="candidate_ids|固定候选"):
        SignalSchemaValidator().validate_record(record)


@pytest.mark.parametrize("declared_hash", ["0" * 64, canonical_hash((20, 10))])
def test_validate_record_rejects_candidate_order_hash_mismatch(
    signal_record_factory,
    declared_hash,
):
    record = signal_record_factory(candidate_order_hash=declared_hash)

    with pytest.raises(SignalError, match="候选顺序"):
        SignalSchemaValidator().validate_record(record)


@pytest.mark.parametrize("invalid_shape", [(1,), (2, 1)])
def test_validate_record_rejects_inconsistent_shape(
    signal_record_factory,
    invalid_shape,
):
    record = signal_record_factory()
    object.__setattr__(record, "shape", invalid_shape)

    with pytest.raises(SignalError, match="信号形状必须与候选数一致"):
        SignalSchemaValidator().validate_record(record)


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), float("-inf")])
def test_validate_record_rejects_non_finite_logits(
    signal_record_factory,
    invalid_value,
):
    record = signal_record_factory(
        values=torch.tensor([invalid_value, 0.0], dtype=torch.float32)
    )

    with pytest.raises(SignalError, match="NaN"):
        SignalSchemaValidator().validate_record(record)


@pytest.mark.parametrize(
    "temperature",
    [0, -1.0, float("nan"), float("inf"), True, "1.0"],
)
def test_validate_record_rejects_invalid_temperature(
    signal_record_factory,
    temperature,
):
    record = signal_record_factory(temperature_applied=temperature)

    with pytest.raises(SignalError, match="temperature_applied"):
        SignalSchemaValidator().validate_record(record)


@pytest.mark.parametrize("commit_id", ["", "A" * 64, "g" * 64, "a" * 63])
def test_validate_record_rejects_invalid_commit_id(signal_record_factory, commit_id):
    record = signal_record_factory(commit_id=commit_id)

    with pytest.raises(SignalError, match="commit_id"):
        SignalSchemaValidator().validate_record(record)


@pytest.mark.parametrize(
    ("registered_version", "record_version", "registered_hash", "record_hash", "expected_message"),
    [
        pytest.param("teacher-v1", "teacher-v1", "a" * 64, "a" * 64, None, id="matched"),
        pytest.param("teacher-v2", "teacher-v1", "a" * 64, "a" * 64, "教师版本未注册", id="unknown-version"),
        pytest.param("teacher-v1", "teacher-v1", "b" * 64, "a" * 64, "注册表不一致", id="checkpoint-mismatch"),
    ],
)
def test_validate_partition_checks_teacher_checkpoint_binding(
    signal_record_factory,
    registered_version,
    record_version,
    registered_hash,
    record_hash,
    expected_message,
):
    validator = SignalSchemaValidator(
        teacher_checkpoints={registered_version: registered_hash}
    )
    key = types.SignalKey(
        namespace="ml-1m",
        event_id="event-0",
        task_id="click",
        view_id="event",
        teacher_version=record_version,
    )
    record = signal_record_factory(key=key, checkpoint_sha256=record_hash)

    if expected_message is None:
        assert validator.validate_partition((record,)) is None
    else:
        with pytest.raises(SignalError, match=expected_message):
            validator.validate_partition((record,))


@pytest.mark.parametrize(
    ("records", "expected_message"),
    [
        pytest.param(None, "必须是 SignalRecord 序列", id="none"),
        pytest.param({}, "必须是 SignalRecord 序列", id="mapping"),
        pytest.param((), "不能写入或提交空信号分区", id="empty"),
    ],
)
def test_validate_partition_rejects_invalid_containers(records, expected_message):
    with pytest.raises(SignalError, match=expected_message):
        SignalSchemaValidator().validate_partition(records)


@pytest.mark.parametrize("record_count", [2, 3])
def test_validate_partition_rejects_duplicate_five_part_keys(
    signal_record_factory,
    record_count,
):
    records = tuple(signal_record_factory() for _ in range(record_count))

    with pytest.raises(SignalError, match="重复 SignalKey"):
        SignalSchemaValidator().validate_partition(records)


@pytest.mark.parametrize("event_ids", [("event-0", "event-1"), ("a", "b", "c")])
def test_validate_partition_accepts_unique_five_part_keys(
    signal_record_factory,
    event_ids,
):
    records = tuple(
        signal_record_factory(key=replace(signal_record_factory().key, event_id=event_id))
        for event_id in event_ids
    )

    assert SignalSchemaValidator().validate_partition(records) is None


@pytest.mark.parametrize("malformed_key", [None, object()])
def test_validate_record_wraps_malformed_record_structure(
    signal_record_factory,
    malformed_key,
):
    record = signal_record_factory(key=malformed_key)

    with pytest.raises(SignalError, match="信号记录结构非法") as error:
        SignalSchemaValidator().validate_record(record)

    assert isinstance(error.value.__cause__, AttributeError)
