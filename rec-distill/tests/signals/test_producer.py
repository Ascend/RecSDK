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

"""rec_distill.signals.producer 的最小粒度参数化单元测试。"""

from typing import Any

import torch
import pytest
from torch import nn

from rec_distill.core.errors import SignalError
from rec_distill.signals.producer import SignalProducer
from rec_distill.signals.schema import SignalSchemaValidator


class StaticScoreModel(nn.Module):
    """记录调用上下文并返回预设 logits 的轻量模型。"""

    def __init__(self, logits: Any, training: bool = False) -> None:
        super().__init__()
        self.logits = logits
        self.grad_enabled_during_call = None
        self.received_history = None
        self.received_candidates = None
        self.train(training)

    def score_candidates(self, history, candidate_ids):
        self.grad_enabled_during_call = torch.is_grad_enabled()
        self.received_history = history
        self.received_candidates = candidate_ids
        return self.logits


def make_producer(model, backend, **overrides):
    parameters = {
        "model": model,
        "backend": backend,
        "namespace": "ml-1m",
        "checkpoint_sha256": "a" * 64,
        "teacher_train_start": 0,
        "teacher_train_end": 5,
        "teacher_label_cutoff": 8,
        "temperature_applied": 1.0,
    }
    parameters.update(overrides)
    return SignalProducer(**parameters)


def make_event_metadata(event_ids=("event-0", "event-1")):
    return {
        event_id: {
            "event_time": 6,
            "feature_cutoff": 5,
            "label_available_time": 7,
        }
        for event_id in event_ids
    }


@pytest.mark.parametrize("namespace", ["ml-1m", "custom.namespace"])
def test_producer_initializes_valid_namespace(backend, namespace):
    model = StaticScoreModel(torch.zeros((1, 1)))

    producer = make_producer(model, backend, namespace=namespace)

    assert producer.namespace == namespace
    assert producer.model is model
    assert producer.backend is backend
    assert isinstance(producer.validator, SignalSchemaValidator)


@pytest.mark.parametrize("namespace", ["", " ", "\t"])
def test_producer_rejects_blank_namespace(backend, namespace):
    with pytest.raises(SignalError, match="namespace 不能为空"):
        make_producer(StaticScoreModel(torch.zeros((1, 1))), backend, namespace=namespace)


@pytest.mark.parametrize(
    "logits",
    [
        pytest.param([[1.0, -2.0], [3.5, 4.0]], id="mixed-signs"),
        pytest.param([[0.0, 0.0], [-1.0, -2.0]], id="zeros-and-negative"),
    ],
)
def test_produce_builds_complete_uncommitted_records(
    backend,
    train_batch_factory,
    logits,
):
    model = StaticScoreModel(torch.tensor(logits, dtype=torch.float64))
    producer = make_producer(model, backend)
    samples = train_batch_factory(
        candidate_rows=((10, 20), (30, 40)),
        event_ids=("event-0", "event-1"),
        history_hashes=("b" * 64, "c" * 64),
    )

    records = producer.produce(
        samples,
        "teacher-v1",
        event_metadata=make_event_metadata(),
    )

    assert len(records) == len(samples.event_ids)
    assert tuple(record.key.event_id for record in records) == samples.event_ids
    assert tuple(record.candidate_ids for record in records) == ((10, 20), (30, 40))
    assert tuple(record.history_hash for record in records) == ("b" * 64, "c" * 64)
    assert all(record.commit_id is None for record in records)
    assert all(record.schema_version == "signal_v1" for record in records)
    assert all(record.signal_type == "logits" for record in records)
    assert all(record.dtype == "float32" for record in records)
    assert all(record.shape == (2,) for record in records)
    assert all(record.temperature_applied == 1.0 for record in records)
    assert all(record.values.dtype == torch.float32 for record in records)
    torch.testing.assert_close(
        torch.stack([record.values for record in records]),
        torch.tensor(logits, dtype=torch.float32),
    )
    assert SignalSchemaValidator().validate_partition(records) is None
    assert model.grad_enabled_during_call is False
    assert model.received_history is samples.history
    assert model.received_candidates is samples.candidates.item_ids


@pytest.mark.parametrize("samples", [None, object(), []])
def test_produce_rejects_non_train_batch(backend, samples):
    producer = make_producer(StaticScoreModel(torch.zeros((1, 1))), backend)

    with pytest.raises(SignalError, match="samples 必须是 TrainBatch"):
        producer.produce(samples, "teacher-v1", event_metadata={})


@pytest.mark.parametrize("teacher_version", ["", " ", "\n"])
def test_produce_rejects_blank_teacher_version(
    backend,
    train_batch_factory,
    teacher_version,
):
    producer = make_producer(StaticScoreModel(torch.zeros((1, 2))), backend)

    with pytest.raises(SignalError, match="teacher_version 不能为空"):
        producer.produce(
            train_batch_factory(),
            teacher_version,
            event_metadata=make_event_metadata(("event-0",)),
        )


@pytest.mark.parametrize("event_metadata", [None, [], "metadata"])
def test_produce_rejects_non_mapping_event_metadata(
    backend,
    train_batch_factory,
    event_metadata,
):
    producer = make_producer(StaticScoreModel(torch.zeros((1, 2))), backend)

    with pytest.raises(SignalError, match="event_metadata 必须是"):
        producer.produce(
            train_batch_factory(),
            "teacher-v1",
            event_metadata=event_metadata,
        )


@pytest.mark.parametrize("training", [True])
def test_produce_rejects_training_model(backend, train_batch_factory, training):
    model = StaticScoreModel(torch.zeros((1, 2)), training=training)
    producer = make_producer(model, backend)

    with pytest.raises(SignalError, match="eval 模式"):
        producer.produce(
            train_batch_factory(),
            "teacher-v1",
            event_metadata=make_event_metadata(("event-0",)),
        )


@pytest.mark.parametrize(
    "logits",
    [
        pytest.param(None, id="none"),
        pytest.param([[0.1, 0.2]], id="python-list"),
        pytest.param(torch.zeros(2), id="one-dimensional"),
        pytest.param(torch.zeros((1, 1)), id="wrong-candidate-count"),
        pytest.param(torch.zeros((2, 2)), id="wrong-batch-size"),
    ],
)
def test_produce_rejects_logits_with_wrong_type_or_shape(
    backend,
    train_batch_factory,
    logits,
):
    producer = make_producer(StaticScoreModel(logits), backend)

    with pytest.raises(SignalError, match="logits 与候选形状不符"):
        producer.produce(
            train_batch_factory(),
            "teacher-v1",
            event_metadata=make_event_metadata(("event-0",)),
        )


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), float("-inf")])
def test_produce_rejects_non_finite_logits(
    backend,
    train_batch_factory,
    invalid_value,
):
    logits = torch.tensor([[invalid_value, 0.0]], dtype=torch.float32)
    producer = make_producer(StaticScoreModel(logits), backend)

    with pytest.raises(SignalError, match="NaN 或无穷大"):
        producer.produce(
            train_batch_factory(),
            "teacher-v1",
            event_metadata=make_event_metadata(("event-0",)),
        )


@pytest.mark.parametrize(
    "event_metadata",
    [
        pytest.param({}, id="empty-mapping"),
        pytest.param({"other": {"event_time": 6}}, id="different-event"),
        pytest.param({"event-0": None}, id="none-metadata"),
        pytest.param({"event-0": []}, id="list-metadata"),
    ],
)
def test_produce_rejects_missing_or_invalid_event_metadata(
    backend,
    train_batch_factory,
    event_metadata,
):
    producer = make_producer(StaticScoreModel(torch.zeros((1, 2))), backend)

    with pytest.raises(SignalError, match="缺少信号时间元数据"):
        producer.produce(
            train_batch_factory(),
            "teacher-v1",
            event_metadata=event_metadata,
        )


@pytest.mark.parametrize(
    "missing_field",
    ["event_time", "feature_cutoff", "label_available_time"],
)
def test_produce_rejects_each_missing_time_field(
    backend,
    train_batch_factory,
    missing_field,
):
    metadata = make_event_metadata(("event-0",))
    del metadata["event-0"][missing_field]
    producer = make_producer(StaticScoreModel(torch.zeros((1, 2))), backend)

    with pytest.raises(SignalError, match="时间元数据缺少字段") as error:
        producer.produce(
            train_batch_factory(),
            "teacher-v1",
            event_metadata=metadata,
        )

    assert missing_field in str(error.value)


@pytest.mark.parametrize("mutated_value", [100.0, -100.0])
def test_produced_values_are_detached_cpu_clones(
    backend,
    train_batch_factory,
    mutated_value,
):
    logits = torch.tensor([[1.0, 2.0]], requires_grad=True)
    model = StaticScoreModel(logits)
    producer = make_producer(model, backend)

    records = producer.produce(
        train_batch_factory(),
        "teacher-v1",
        event_metadata=make_event_metadata(("event-0",)),
    )
    with torch.no_grad():
        model.logits.fill_(mutated_value)

    assert records[0].values.device.type == "cpu"
    assert records[0].values.requires_grad is False
    assert records[0].values.tolist() == [1.0, 2.0]
