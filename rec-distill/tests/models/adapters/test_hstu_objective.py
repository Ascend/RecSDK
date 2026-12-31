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

"""rec_distill.models.adapters.hstu.objective 的最小粒度参数化单元测试。"""

from __future__ import annotations

from typing import Any

import torch
import pytest
from torch import nn

from rec_distill.core import types
from rec_distill.core.errors import ConfigError, ContractError
import rec_distill.models.adapters.hstu.objective as objective_module
from rec_distill.models.adapters.hstu.config import HSTUConfig
from rec_distill.models.adapters.hstu.adapter import HSTUAdapter
from rec_distill.models.adapters.hstu.objective import (
    HSTUTeacherObjectiveConfig,
    HSTUAutoregressiveObjective,
)


class StubOfficialHstu:
    """提供固定物品 Embedding 的官方模块替身。"""

    def __init__(self, embedding_dim: int = 4) -> None:
        self.embedding_dim = embedding_dim

    def get_item_embeddings(self, ids: torch.Tensor) -> torch.Tensor:
        return torch.full(
            (*ids.shape, self.embedding_dim),
            0.25,
            dtype=torch.float32,
        )


class SequenceModel(nn.Module):
    """默认原样返回输入 Embedding 的序列模型替身。"""

    def __init__(self, output: Any = None) -> None:
        super().__init__()
        self.output = output
        self.calls: list = []

    def forward(self, *, past_lengths, past_ids, past_embeddings, past_payloads):
        self.calls.append(
            {
                "past_lengths": past_lengths,
                "past_ids": past_ids,
                "past_embeddings": past_embeddings,
                "past_payloads": past_payloads,
            },
        )
        if self.output is not None:
            return self.output
        return past_embeddings


class LossRecorder:
    def __init__(self, loss_mean: Any = None, aux_losses: Any = None) -> None:
        self.loss_mean = torch.tensor(1.5) if loss_mean is None else loss_mean
        self.aux_losses = {} if aux_losses is None else aux_losses
        self.kwargs: dict | None = None

    def __call__(self, **kwargs: Any):
        self.kwargs = kwargs
        return self.loss_mean, self.aux_losses


class SamplerRecorder:
    def __init__(self) -> None:
        self.calls: list = []

    def process_batch(self, **kwargs: Any) -> None:
        self.calls.append(kwargs)


class FactoryRecorder:
    def __init__(self) -> None:
        self.kwargs: dict | None = None

    def __call__(self, **kwargs: Any) -> "FactoryRecorder":
        self.kwargs = kwargs
        return self


def make_config(**overrides: Any) -> HSTUConfig:
    parameters = {
        "model_type": "hstu",
        "role": "teacher",
        "upstream_commit": "a" * 40,
        "config_version": "test-v1",
        "max_sequence_len": 2,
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


def make_adapter(**config_overrides: Any) -> HSTUAdapter:
    return HSTUAdapter(
        encoder=StubOfficialHstu(),
        config=make_config(**config_overrides),
    )


def make_objective(
    adapter: HSTUAdapter,
    loss: Any = None,
    sampler: Any = None,
) -> HSTUAutoregressiveObjective:
    return HSTUAutoregressiveObjective(
        adapter=adapter,
        autoregressive_loss=LossRecorder() if loss is None else loss,
        negatives_sampler=SamplerRecorder() if sampler is None else sampler,
    )


def make_batch(
    padding_mask: Any = ((False, False, False),),
    target_mask: Any = ((False, True, True),),
) -> types.UserSequenceBatch:
    return types.UserSequenceBatch(
        user_ids=("user-1",),
        item_ids=torch.tensor([[1, 2, 3]], dtype=torch.int64),
        event_times=torch.tensor([[10, 20, 30]], dtype=torch.int64),
        padding_mask=torch.tensor(padding_mask, dtype=torch.bool),
        labels=torch.zeros((1, 3), dtype=torch.float32),
        target_mask=torch.tensor(target_mask, dtype=torch.bool),
    )


def test_objective_config_defaults() -> None:
    config = HSTUTeacherObjectiveConfig(num_negatives=4)

    assert config.softmax_temperature == 1.0
    assert config.item_l2_norm is False
    assert config.l2_norm_eps == 1e-6
    assert config.activation_checkpoint is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_negatives": 0},
        {"num_negatives": -1},
        {"num_negatives": True},
        {"num_negatives": 1.5},
        {"softmax_temperature": 0.0},
        {"softmax_temperature": -1.0},
        {"softmax_temperature": float("nan")},
        {"softmax_temperature": True},
        {"l2_norm_eps": 0.0},
        {"l2_norm_eps": float("inf")},
        {"item_l2_norm": 1},
        {"activation_checkpoint": 0},
    ],
)
def test_objective_config_rejects_invalid_values(overrides: dict) -> None:
    kwargs = {"num_negatives": 4}
    kwargs.update(overrides)

    with pytest.raises(ConfigError):
        HSTUTeacherObjectiveConfig(**kwargs)


def test_objective_requires_teacher_role() -> None:
    with pytest.raises(ConfigError, match="role=teacher"):
        make_objective(make_adapter(role="student"))


def test_from_upstream_builds_official_components(monkeypatch) -> None:
    loss = FactoryRecorder()
    sampler = FactoryRecorder()
    monkeypatch.setattr(objective_module, "SampledSoftmaxLoss", loss)
    monkeypatch.setattr(objective_module, "InBatchNegativesSampler", sampler)
    adapter = make_adapter()
    config = HSTUTeacherObjectiveConfig(num_negatives=4)

    objective = HSTUAutoregressiveObjective.from_upstream(adapter, config)

    assert loss.kwargs == {
        "num_to_sample": 4,
        "softmax_temperature": 1.0,
        "model": adapter.official_hstu,
        "activation_checkpoint": False,
    }
    assert sampler.kwargs == {
        "l2_norm": False,
        "l2_norm_eps": 1e-6,
        "dedup_embeddings": True,
    }
    assert objective._autoregressive_loss is loss
    assert objective._negatives_sampler is sampler


def test_compute_returns_loss_sum_and_valid_count() -> None:
    loss = LossRecorder(loss_mean=torch.tensor(1.5))
    sampler = SamplerRecorder()
    adapter = make_adapter()
    objective = make_objective(adapter, loss=loss, sampler=sampler)
    model = SequenceModel()

    result = objective.compute(model, make_batch())

    assert isinstance(result, types.LossResult)
    assert result.valid_count.item() == 2.0
    assert result.loss_sum.item() == pytest.approx(3.0)

    model_call = model.calls[0]
    assert model_call["past_lengths"].tolist() == [2]
    assert set(model_call["past_payloads"]) == {"event_times"}

    sampler_call = sampler.calls[0]
    assert sampler_call["ids"].tolist() == [[2, 3]]
    assert sampler_call["presences"].dtype == torch.bool
    assert sampler_call["presences"].tolist() == [[True, True]]
    assert sampler_call["embeddings"].shape == (1, 2, 4)

    assert loss.kwargs["lengths"].tolist() == [2]
    assert loss.kwargs["output_embeddings"].shape == (1, 2, 4)
    assert loss.kwargs["supervision_ids"].tolist() == [[2, 3]]
    assert loss.kwargs["supervision_weights"].tolist() == [[1.0, 1.0]]
    assert loss.kwargs["negatives_sampler"] is sampler


def test_compute_returns_zero_loss_without_valid_targets() -> None:
    loss = LossRecorder()
    sampler = SamplerRecorder()
    objective = make_objective(make_adapter(), loss=loss, sampler=sampler)

    result = objective.compute(
        SequenceModel(),
        make_batch(target_mask=((False, False, False),)),
    )

    assert result.valid_count.item() == 0.0
    assert result.loss_sum.item() == 0.0
    assert sampler.calls == []
    assert loss.kwargs is None


@pytest.mark.parametrize(
    "padding_mask",
    [
        ((True, True, True),),
        ((False, True, True),),
    ],
)
def test_compute_rejects_sequence_without_history(padding_mask: Any) -> None:
    objective = make_objective(make_adapter())

    with pytest.raises(ContractError, match="至少一个历史事件"):
        objective.compute(
            SequenceModel(),
            make_batch(padding_mask=padding_mask),
        )


def test_compute_rejects_unexpected_input_length() -> None:
    objective = make_objective(make_adapter())
    batch = types.UserSequenceBatch(
        user_ids=("user-1",),
        item_ids=torch.tensor([[1, 2]], dtype=torch.int64),
        event_times=torch.tensor([[10, 20]], dtype=torch.int64),
        padding_mask=torch.zeros((1, 2), dtype=torch.bool),
        labels=torch.zeros((1, 2), dtype=torch.float32),
        target_mask=torch.tensor([[False, True]]),
    )

    with pytest.raises(ContractError, match="教师输入长度必须等于"):
        objective.compute(SequenceModel(), batch)


def test_compute_rejects_target_at_first_position() -> None:
    objective = make_objective(make_adapter())

    with pytest.raises(ContractError, match="首位置必须全部为 False"):
        objective.compute(
            SequenceModel(),
            make_batch(target_mask=((True, True, True),)),
        )


def test_compute_rejects_target_on_padding() -> None:
    objective = make_objective(make_adapter())

    with pytest.raises(ContractError, match="padding 位置必须为 False"):
        objective.compute(
            SequenceModel(),
            make_batch(
                padding_mask=((False, False, True),),
                target_mask=((False, True, True),),
            ),
        )


@pytest.mark.parametrize(
    "output",
    [torch.zeros(1, 3, 2), torch.zeros(1, 3), "not-a-tensor"],
)
def test_compute_rejects_invalid_sequence_embeddings(output: Any) -> None:
    objective = make_objective(make_adapter())

    with pytest.raises(ContractError, match="官方 HSTU.forward"):
        objective.compute(SequenceModel(output=output), make_batch())


def test_compute_rejects_aux_losses() -> None:
    objective = make_objective(
        make_adapter(),
        loss=LossRecorder(aux_losses={"aux": torch.tensor(1.0)}),
    )

    with pytest.raises(ContractError, match="辅助损失"):
        objective.compute(SequenceModel(), make_batch())


@pytest.mark.parametrize(
    "loss_mean",
    [torch.tensor([1.0]), "not-a-tensor"],
)
def test_compute_rejects_non_scalar_loss(loss_mean: Any) -> None:
    objective = make_objective(
        make_adapter(),
        loss=LossRecorder(loss_mean=loss_mean),
    )

    with pytest.raises(ContractError, match="必须返回标量损失"):
        objective.compute(SequenceModel(), make_batch())
