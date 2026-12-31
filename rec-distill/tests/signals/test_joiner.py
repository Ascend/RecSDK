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

"""rec_distill.signals.joiner 的最小粒度参数化单元测试。"""

import torch
import pytest

from rec_distill.core import types
from rec_distill.core.errors import SignalError
from rec_distill.signals.joiner import AlignmentValidator, SignalJoiner


COMMIT_ID = "c" * 64


def make_alignment_inputs(record):
    sample = {
        "namespace": record.key.namespace,
        "event_id": record.key.event_id,
        "task_id": record.key.task_id,
        "view_id": record.key.view_id,
        "history_hash": record.history_hash,
    }
    candidate = {
        "candidate_ids": record.candidate_ids,
        "candidate_order_hash": record.candidate_order_hash,
    }
    return sample, candidate


@pytest.mark.parametrize(
    ("sample_field", "sample_value"),
    [
        pytest.param(None, None, id="aligned"),
        pytest.param("namespace", "other", id="namespace"),
        pytest.param("event_id", "other", id="event"),
        pytest.param("task_id", "other", id="task"),
        pytest.param("view_id", "other", id="view"),
    ],
)
def test_alignment_validator_checks_five_part_key(
    signal_record_factory,
    sample_field,
    sample_value,
):
    record = signal_record_factory()
    sample, candidate = make_alignment_inputs(record)
    if sample_field is not None:
        sample[sample_field] = sample_value

    reason = AlignmentValidator().validate(
        sample,
        candidate,
        record,
        "teacher-v1",
    )

    assert reason == (None if sample_field is None else "key_mismatch")


@pytest.mark.parametrize(
    ("field", "value", "expected_reason"),
    [
        pytest.param("teacher_version", "teacher-v2", "teacher_version_mismatch", id="teacher"),
        pytest.param("history_hash", "d" * 64, "history_hash_mismatch", id="history"),
        pytest.param("candidate_order_hash", "d" * 64, "candidate_order_hash_mismatch", id="candidate-hash"),
        pytest.param("candidate_ids", (10, 99), "candidate_ids_mismatch", id="candidate-ids"),
    ],
)
def test_alignment_validator_returns_each_specific_mismatch_reason(
    signal_record_factory,
    field,
    value,
    expected_reason,
):
    record = signal_record_factory()
    sample, candidate = make_alignment_inputs(record)
    teacher_version = "teacher-v1"
    if field == "teacher_version":
        teacher_version = value
    elif field in sample:
        sample[field] = value
    else:
        candidate[field] = value

    reason = AlignmentValidator().validate(
        sample,
        candidate,
        record,
        teacher_version,
    )

    assert reason == expected_reason


@pytest.mark.parametrize(
    ("namespace", "teacher_version", "commit_id", "expected_message"),
    [
        pytest.param("", "teacher-v1", COMMIT_ID, "namespace", id="empty-namespace"),
        pytest.param(None, "teacher-v1", COMMIT_ID, "namespace", id="none-namespace"),
        pytest.param("ml-1m", "", COMMIT_ID, "teacher_version", id="empty-teacher"),
        pytest.param("ml-1m", None, COMMIT_ID, "teacher_version", id="none-teacher"),
        pytest.param("ml-1m", "teacher-v1", "A" * 64, "commit_id", id="uppercase-commit"),
        pytest.param("ml-1m", "teacher-v1", "a" * 63, "commit_id", id="short-commit"),
        pytest.param("ml-1m", "teacher-v1", None, "commit_id", id="none-commit"),
    ],
)
def test_joiner_rejects_invalid_configuration(
    namespace,
    teacher_version,
    commit_id,
    expected_message,
):
    with pytest.raises(SignalError, match=expected_message):
        SignalJoiner(
            namespace=namespace,
            reader=(),
            teacher_version=teacher_version,
            commit_id=commit_id,
        )


@pytest.mark.parametrize("reader", [(), []])
def test_joiner_rejects_empty_reader(reader):
    with pytest.raises(SignalError, match="空信号分区"):
        SignalJoiner(
            namespace="ml-1m",
            reader=reader,
            teacher_version="teacher-v1",
            commit_id=COMMIT_ID,
        )


@pytest.mark.parametrize("actual_commit_id", [None, "d" * 64])
def test_joiner_rejects_record_from_another_commit(
    signal_record_factory,
    actual_commit_id,
):
    record = signal_record_factory(commit_id=actual_commit_id)

    with pytest.raises(SignalError, match="信号版本与本次 SKD 不一致"):
        SignalJoiner(
            namespace="ml-1m",
            reader=(record,),
            teacher_version="teacher-v1",
            commit_id=COMMIT_ID,
        )


@pytest.mark.parametrize("samples", [None, object(), []])
def test_join_rejects_non_train_batch(samples):
    joiner = SignalJoiner(
        namespace="ml-1m",
        reader=(),
        teacher_version="teacher-v1",
        commit_id=COMMIT_ID,
        schema_validator=_EmptyReaderValidator(),
    )

    with pytest.raises(SignalError, match="samples 必须是 TrainBatch"):
        joiner.join(samples)


class _EmptyReaderValidator:
    """仅用于越过 reader 校验以隔离 join 的输入类型测试。"""

    def validate_partition(self, records) -> None:
        assert records == ()


@pytest.mark.parametrize("missing_event_id", ["event-1", "missing-event"])
def test_join_aligns_valid_rows_and_marks_missing_rows(
    signal_record_factory,
    train_batch_factory,
    missing_event_id,
):
    record = signal_record_factory(commit_id=COMMIT_ID)
    joiner = SignalJoiner(
        namespace="ml-1m",
        reader=(record,),
        teacher_version="teacher-v1",
        commit_id=COMMIT_ID,
    )
    samples = train_batch_factory(
        candidate_rows=((10, 20), (10, 20)),
        event_ids=("event-0", missing_event_id),
        history_hashes=(record.history_hash, record.history_hash),
    )

    result = joiner.join(samples)

    assert isinstance(result, types.SignalBatch)
    assert result.records == (record, None)
    assert result.mask.tolist() == [True, False]
    assert result.reason_counts == {"valid": 1, "missing": 1}
    torch.testing.assert_close(
        result.teacher_logits,
        torch.tensor([[0.25, -0.5], [0.0, 0.0]], dtype=torch.float32),
    )


@pytest.mark.parametrize(
    ("batch_overrides", "expected_reason"),
    [
        pytest.param(
            {"history_hashes": ("d" * 64,)},
            "history_hash_mismatch",
            id="history",
        ),
        pytest.param(
            {"candidate_order_hashes": ("d" * 64,)},
            "candidate_order_hash_mismatch",
            id="candidate-hash",
        ),
        pytest.param(
            {
                "candidate_rows": ((10, 21),),
                "candidate_order_hashes": None,
            },
            "candidate_order_hash_mismatch",
            id="candidate-hash-before-ids",
        ),
    ],
)
def test_join_disables_distillation_for_semantic_mismatch(
    signal_record_factory,
    train_batch_factory,
    batch_overrides,
    expected_reason,
):
    record = signal_record_factory(commit_id=COMMIT_ID)
    joiner = SignalJoiner(
        namespace="ml-1m",
        reader=(record,),
        teacher_version="teacher-v1",
        commit_id=COMMIT_ID,
    )
    samples = train_batch_factory(**batch_overrides)

    result = joiner.join(samples)

    assert result.records == (None,)
    assert result.mask.tolist() == [False]
    assert result.reason_counts == {expected_reason: 1}
    assert torch.count_nonzero(result.teacher_logits).item() == 0


@pytest.mark.parametrize("candidate_rows", [((10, 21),), ((11, 20),)])
def test_join_distinguishes_candidate_ids_after_matching_declared_hash(
    signal_record_factory,
    train_batch_factory,
    candidate_rows,
):
    record = signal_record_factory(commit_id=COMMIT_ID)
    joiner = SignalJoiner(
        namespace="ml-1m",
        reader=(record,),
        teacher_version="teacher-v1",
        commit_id=COMMIT_ID,
    )
    samples = train_batch_factory(
        candidate_rows=candidate_rows,
        candidate_order_hashes=(record.candidate_order_hash,),
    )

    result = joiner.join(samples)

    assert result.records == (None,)
    assert result.mask.tolist() == [False]
    assert result.reason_counts == {"candidate_ids_mismatch": 1}


@pytest.mark.parametrize("record_count", [2, 3])
def test_joiner_rejects_duplicate_reader_keys_before_join(
    signal_record_factory,
    record_count,
):
    records = tuple(
        signal_record_factory(commit_id=COMMIT_ID)
        for _ in range(record_count)
    )

    with pytest.raises(SignalError, match="重复 SignalKey"):
        SignalJoiner(
            namespace="ml-1m",
            reader=records,
            teacher_version="teacher-v1",
            commit_id=COMMIT_ID,
        )


@pytest.mark.parametrize(
    ("signal_candidate_ids", "candidate_ids", "expected_reason"),
    [
        pytest.param([10, 20], (10, 20), None, id="signal-list"),
        pytest.param((10, 20), [10, 20], None, id="candidate-list"),
        pytest.param(
            [10, 20],
            [20, 10],
            "candidate_ids_mismatch",
            id="different-order",
        ),
    ],
)
def test_alignment_validator_compares_normalized_candidate_ids(
    signal_record_factory,
    signal_candidate_ids,
    candidate_ids,
    expected_reason,
):
    record = signal_record_factory(candidate_ids=signal_candidate_ids)
    sample, candidate = make_alignment_inputs(record)
    candidate["candidate_ids"] = candidate_ids

    reason = AlignmentValidator().validate(
        sample,
        candidate,
        record,
        "teacher-v1",
    )

    assert reason == expected_reason
