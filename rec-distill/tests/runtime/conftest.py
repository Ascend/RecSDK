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

"""runtime 测试的轻量后端、模型和批次构造夹具。"""

from typing import Any
from contextlib import nullcontext
from collections.abc import Callable

import torch
import pytest
from torch import nn

from rec_distill.core import types
from rec_distill.backends.base import BackendConfig
from rec_distill.core.hashing import canonical_hash
from rec_distill.models.adapters.hstu.config import HSTUConfig
from rec_distill.models.adapters.hstu.adapter import HSTUAdapter


class StubBackend:
    """满足 Backend 协议的 CPU 无操作后端。"""

    def __init__(self, world_size: int = 1) -> None:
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
        self._world_size = world_size

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    @property
    def rank(self) -> int:
        return 0

    @property
    def world_size(self) -> int:
        return self._world_size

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
def hstu_config_factory() -> Callable[..., HSTUConfig]:
    def _make_config(**overrides: Any) -> HSTUConfig:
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

    return _make_config


@pytest.fixture
def hstu_adapter_factory(
    hstu_config_factory: Callable[..., HSTUConfig],
) -> Callable[..., HSTUAdapter]:
    def _make_adapter(**config_overrides: Any) -> HSTUAdapter:
        model = HSTUAdapter(
            encoder=object(),
            config=hstu_config_factory(**config_overrides),
        )
        model.weight = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
        return model

    return _make_adapter


@pytest.fixture
def history_factory() -> Callable[..., types.HistoryBatch]:
    def _make_history(
        item_ids: Any = ((1, 2), (3, 4)),
        event_times: Any = None,
        padding_mask: Any = None,
        labels: Any = None,
        history_hashes: Any = None,
    ) -> types.HistoryBatch:
        rows = [list(row) for row in item_ids]
        batch_size = len(rows)
        sequence_length = len(rows[0])
        if event_times is None:
            event_times = [
                [index + 1 for index in range(sequence_length)]
                for _ in rows
            ]
        if padding_mask is None:
            padding_mask = [
                [False] * sequence_length
                for _ in rows
            ]
        if labels is None:
            labels = [[0.0] * sequence_length for _ in rows]
        if history_hashes is None:
            history_hashes = tuple(
                f"history-{index}" for index in range(batch_size)
            )
        return types.HistoryBatch(
            item_ids=torch.tensor(rows, dtype=torch.int64),
            event_times=torch.tensor(event_times, dtype=torch.int64),
            padding_mask=torch.tensor(padding_mask, dtype=torch.bool),
            labels=torch.tensor(labels, dtype=torch.float32),
            history_hashes=tuple(history_hashes),
        )

    return _make_history


@pytest.fixture
def train_batch_factory(
    history_factory: Callable[..., types.HistoryBatch],
) -> Callable[..., types.TrainBatch]:
    def _make_batch(
        candidate_rows: Any = ((10, 20), (30, 40)),
        event_ids: Any = None,
        candidate_order_hashes: Any = None,
        history: types.HistoryBatch | None = None,
        task_id: str = "click",
        view_id: str = "event",
    ) -> types.TrainBatch:
        rows = [list(row) for row in candidate_rows]
        batch_size = len(rows)
        candidate_count = len(rows[0])
        if event_ids is None:
            event_ids = tuple(f"event-{index}" for index in range(batch_size))
        if candidate_order_hashes is None:
            candidate_order_hashes = tuple(
                canonical_hash(tuple(row)) for row in rows
            )
        if history is None:
            history = history_factory(
                item_ids=tuple(
                    (index + 1, index + 2) for index in range(batch_size)
                )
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
