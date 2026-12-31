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

"""signals 测试的公共信号、批次和后端构造夹具。"""

from typing import Any
from contextlib import nullcontext
from collections.abc import Callable

import torch
import pytest
from torch import nn

from rec_distill.core import types
from rec_distill.backends.base import BackendConfig
from rec_distill.core.hashing import canonical_hash


class StubBackend:
    """满足 Backend 协议的 CPU 无操作后端。"""

    def __init__(self) -> None:
        self.config = BackendConfig(
            name="cpu",
            device_index=0,
            compute_dtype="float32",
            loss_dtype="float32",
            deterministic=True,
            allow_tf32_or_hf32=False,
            distributed=False,
            distributed_backend=None,
            distributed_init_method="env://",
        )

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    @property
    def rank(self) -> int:
        return 0

    @property
    def world_size(self) -> int:
        return 1

    @property
    def is_main_process(self) -> bool:
        return True

    def initialize(self) -> None:
        return None

    def prepare_model(
        self,
        model: nn.Module,
        config: Any | None = None,
    ) -> nn.Module:
        del config
        return model

    def to_device(self, value: Any) -> Any:
        return value

    def autocast(self) -> Any:
        return nullcontext()

    def synchronize(self) -> None:
        return None

    def max_memory_allocated(self) -> int | None:
        return None

    def setup_compute_mode(self) -> None:
        return None

    def barrier(self) -> None:
        return None

    def close(self) -> None:
        return None


@pytest.fixture
def backend() -> StubBackend:
    return StubBackend()


@pytest.fixture
def signal_record_factory() -> Callable[..., types.SignalRecord]:
    def _make_record(**overrides: Any) -> types.SignalRecord:
        candidate_ids = overrides.get("candidate_ids", (10, 20))
        values = overrides.get(
            "values",
            torch.tensor([0.25, -0.5], dtype=torch.float32),
        )
        parameters = {
            "schema_version": "signal_v1",
            "key": types.SignalKey(
                namespace="ml-1m",
                event_id="event-0",
                task_id="click",
                view_id="event",
                teacher_version="teacher-v1",
            ),
            "checkpoint_sha256": "a" * 64,
            "teacher_train_start": 0,
            "teacher_train_end": 5,
            "teacher_label_cutoff": 8,
            "event_time": 6,
            "feature_cutoff": 5,
            "label_available_time": 7,
            "history_hash": "b" * 64,
            "candidate_ids": candidate_ids,
            "candidate_order_hash": canonical_hash(candidate_ids),
            "signal_type": "logits",
            "dtype": "float32",
            "shape": tuple(values.shape),
            "temperature_applied": 1.0,
            "values": values,
            "commit_id": None,
        }
        parameters.update(overrides)
        return types.SignalRecord(**parameters)

    return _make_record


@pytest.fixture
def train_batch_factory() -> Callable[..., types.TrainBatch]:
    def _make_batch(
        candidate_rows: Any = ((10, 20),),
        event_ids: Any = ("event-0",),
        history_hashes: Any = ("b" * 64,),
        candidate_order_hashes: Any = None,
        task_id: str = "click",
        view_id: str = "event",
    ) -> types.TrainBatch:
        rows = [list(row) for row in candidate_rows]
        batch_size = len(rows)
        candidate_count = len(rows[0])
        if candidate_order_hashes is None:
            candidate_order_hashes = tuple(
                canonical_hash(tuple(row)) for row in rows
            )
        history = types.HistoryBatch(
            item_ids=torch.ones(
                (batch_size, 2),
                dtype=torch.int64,
            ),
            event_times=torch.ones(
                (batch_size, 2),
                dtype=torch.int64,
            ),
            padding_mask=torch.zeros(
                (batch_size, 2),
                dtype=torch.bool,
            ),
            labels=torch.zeros(
                (batch_size, 2),
                dtype=torch.float32,
            ),
            history_hashes=tuple(history_hashes),
        )
        return types.TrainBatch(
            history=history,
            candidates=types.CandidateBatch(
                item_ids=torch.tensor(rows, dtype=torch.int64),
                positive_index=torch.zeros(batch_size, dtype=torch.int64),
                candidate_order_hashes=tuple(candidate_order_hashes),
            ),
            hard_labels=torch.zeros(
                (batch_size, candidate_count),
                dtype=torch.float32,
            ),
            event_ids=tuple(event_ids),
            task_id=task_id,
            view_id=view_id,
        )

    return _make_batch
