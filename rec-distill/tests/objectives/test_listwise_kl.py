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

"""rec_distill.objectives.listwise_kl 的最小粒度单元测试。"""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import pytest

from rec_distill.core.errors import ConfigError, ContractError
from rec_distill.objectives.listwise_kl import ListwiseKLLoss, listwise_kl_distillation


def reference_listwise_kl(student, teacher, mask, temperature):
    """使用 Python 标量独立计算带温度缩放的逐事件 KL 之和。"""
    loss_sum = 0.0
    for student_row, teacher_row, valid in zip(student, teacher, mask, strict=True):
        if not valid:
            continue
        student_scaled = [value / temperature for value in student_row]
        teacher_scaled = [value / temperature for value in teacher_row]
        student_exp = [math.exp(value - max(student_scaled)) for value in student_scaled]
        teacher_exp = [math.exp(value - max(teacher_scaled)) for value in teacher_scaled]
        student_probs = [value / sum(student_exp) for value in student_exp]
        teacher_probs = [value / sum(teacher_exp) for value in teacher_exp]
        loss_sum += sum(
            teacher_prob * (math.log(teacher_prob) - math.log(student_prob))
            for teacher_prob, student_prob in zip(
                teacher_probs,
                student_probs,
                strict=True,
            )
        )
    return loss_sum * temperature**2


@pytest.mark.parametrize(
    ("temperature", "mask"),
    [
        pytest.param(1.0, [True, False], id="first-event-only"),
        pytest.param(1.0, [False, True], id="second-event-only"),
        pytest.param(2.0, [True, True], id="all-events-with-temperature"),
        pytest.param(0.5, [True, True], id="fractional-temperature"),
        pytest.param(2.0, [False, False], id="no-valid-events"),
    ],
)
def test_listwise_kl_matches_independent_reference(temperature, mask):
    student = [[0.0, 0.0], [0.0, 0.0]]
    teacher = [[math.log(2), 0.0], [0.0, math.log(2)]]
    student_logits = torch.tensor(student, requires_grad=True)
    teacher_logits = torch.tensor(teacher)
    mask_tensor = torch.tensor(mask, dtype=torch.bool)

    result = listwise_kl_distillation(
        student_logits,
        teacher_logits,
        mask_tensor,
        temperature=temperature,
    )

    expected = reference_listwise_kl(student, teacher, mask, temperature)
    assert result.loss_sum.item() == pytest.approx(expected, rel=1e-5, abs=1e-8)
    assert result.valid_count == sum(mask)
    assert result.loss_sum.dtype == torch.float32
    assert result.loss_sum.requires_grad is True


def test_listwise_kl_identical_distributions_have_zero_loss():
    logits = torch.tensor([[1.0, 2.0, 3.0]], requires_grad=True)

    result = listwise_kl_distillation(
        logits,
        logits.detach().clone(),
        torch.tensor([True]),
        temperature=2.0,
    )

    assert result.loss_sum.item() == pytest.approx(0.0, abs=1e-7)
    assert result.valid_count == 1


@pytest.mark.parametrize(
    ("student_logits", "teacher_logits", "mask", "expected_message"),
    [
        pytest.param(
            torch.zeros(2),
            torch.zeros((1, 2)),
            torch.tensor([True]),
            "student_logits 必须是 [B_event,C] Tensor",
            id="student-not-2d",
        ),
        pytest.param(
            torch.zeros((1, 2)),
            torch.zeros(2),
            torch.tensor([True]),
            "teacher_logits 必须是 [B_event,C] Tensor",
            id="teacher-not-2d",
        ),
        pytest.param(
            torch.zeros((1, 2)),
            torch.zeros((2, 2)),
            torch.tensor([True]),
            "学生和教师 logits 的shape必须相同",
            id="shape-mismatch",
        ),
        pytest.param(
            torch.empty((1, 0)),
            torch.empty((1, 0)),
            torch.tensor([True]),
            "候选数必须大于 0",
            id="zero-candidates",
        ),
        pytest.param(
            torch.zeros((1, 2)),
            torch.zeros((1, 2)),
            [True],
            "mask 必须是 [B_event] bool Tensor",
            id="mask-not-tensor",
        ),
        pytest.param(
            torch.zeros((1, 2)),
            torch.zeros((1, 2)),
            torch.ones(1),
            "mask 必须是 [B_event] bool Tensor",
            id="mask-not-bool",
        ),
        pytest.param(
            torch.zeros((1, 2)),
            torch.zeros((1, 2)),
            torch.tensor([[True]]),
            "mask 必须是 [B_event] bool Tensor",
            id="mask-wrong-shape",
        ),
    ],
)
def test_listwise_kl_rejects_invalid_tensor_contracts(
    student_logits,
    teacher_logits,
    mask,
    expected_message,
):
    with pytest.raises(ContractError) as exc_info:
        listwise_kl_distillation(
            student_logits,
            teacher_logits,
            mask,
            temperature=1.0,
        )

    assert expected_message in str(exc_info.value)


@pytest.mark.parametrize("invalid_value", [math.nan, math.inf, -math.inf])
def test_listwise_kl_rejects_non_finite_teacher_logits(invalid_value):
    teacher_logits = torch.tensor([[0.0, invalid_value]])

    with pytest.raises(ContractError) as exc_info:
        listwise_kl_distillation(
            torch.zeros((1, 2)),
            teacher_logits,
            torch.tensor([True]),
            temperature=1.0,
        )

    assert str(exc_info.value) == "ListwiseKL teacher_logits 包含 NaN 或 Inf"


@pytest.mark.parametrize("invalid_value", [math.nan, math.inf, -math.inf])
def test_listwise_kl_returns_zero_loss_when_all_events_are_invalid(invalid_value):
    student_logits = torch.zeros((1, 2), requires_grad=True)
    result = listwise_kl_distillation(
        student_logits,
        torch.tensor([[0.0, invalid_value]]),
        torch.tensor([False]),
        temperature=1.0,
    )

    assert result.loss_sum.item() == 0.0
    assert result.valid_count == 0
    assert result.loss_sum.requires_grad is True
    assert result.loss_sum.grad_fn is not None
    result.loss_sum.backward()
    assert torch.equal(student_logits.grad, torch.zeros_like(student_logits))


@pytest.mark.parametrize("invalid_value", [math.nan, math.inf, -math.inf])
def test_listwise_kl_computes_only_valid_events_in_mixed_batch(invalid_value):
    student = [[math.log(2), 0.0], [0.0, math.log(2)]]
    teacher = [[0.0, 0.0], [0.0, invalid_value]]
    mask = [True, False]
    temperature = 2.0

    result = listwise_kl_distillation(
        torch.tensor(student),
        torch.tensor(teacher),
        torch.tensor(mask, dtype=torch.bool),
        temperature=temperature,
    )

    expected = reference_listwise_kl(student, teacher, mask, temperature)
    assert result.loss_sum.item() == pytest.approx(expected, rel=1e-5, abs=1e-8)
    assert result.valid_count == 1


def test_listwise_kl_rejects_different_devices():
    teacher_logits = torch.zeros((1, 2), device="meta")

    with pytest.raises(ContractError) as exc_info:
        listwise_kl_distillation(
            torch.zeros((1, 2)),
            teacher_logits,
            torch.tensor([True]),
            temperature=1.0,
        )

    assert "必须位于同一设备" in str(exc_info.value)


@pytest.mark.parametrize(
    "temperature",
    [0, -1, math.nan, math.inf, -math.inf, True, "2", None],
)
def test_listwise_kl_rejects_invalid_temperature(temperature):
    with pytest.raises(ConfigError) as exc_info:
        listwise_kl_distillation(
            torch.zeros((1, 2)),
            torch.zeros((1, 2)),
            torch.tensor([True]),
            temperature=temperature,
        )

    assert "listwise_kl.temperature 必须是有限正数" in str(exc_info.value)


def test_listwise_kl_rejects_temperature_with_infinite_square():
    with pytest.raises(ConfigError) as exc_info:
        listwise_kl_distillation(
            torch.zeros((1, 2)),
            torch.zeros((1, 2)),
            torch.tensor([True]),
            temperature=1e308,
        )

    assert str(exc_info.value) == "listwise_kl.temperature 的平方必须是有限数"


@pytest.mark.parametrize("temperature", [1, 2.5])
def test_loss_constructor_stores_validated_temperature_as_float(temperature):
    loss = ListwiseKLLoss(temperature=temperature)

    assert loss.temperature == float(temperature)
    assert isinstance(loss.temperature, float)


def test_loss_constructor_rejects_invalid_temperature():
    with pytest.raises(ConfigError):
        ListwiseKLLoss(temperature=0)


def test_loss_compute_requires_signals():
    logits = torch.zeros((1, 2))
    batch = SimpleNamespace(
        candidates=SimpleNamespace(item_ids=torch.zeros((1, 2), dtype=torch.long))
    )
    model_output = SimpleNamespace(candidate_logits=logits)

    with pytest.raises(ContractError) as exc_info:
        ListwiseKLLoss(temperature=2.0).compute(batch, model_output, signals=None)

    assert str(exc_info.value) == "ListwiseKLLoss.compute 要求提供 SignalBatch"


def test_loss_compute_rejects_student_candidate_shape_mismatch():
    logits = torch.zeros((1, 2))
    batch = SimpleNamespace(
        candidates=SimpleNamespace(item_ids=torch.zeros((1, 3), dtype=torch.long))
    )
    model_output = SimpleNamespace(candidate_logits=logits)
    signals = SimpleNamespace(
        teacher_logits=torch.zeros((1, 2)),
        mask=torch.tensor([True]),
    )

    with pytest.raises(ContractError) as exc_info:
        ListwiseKLLoss(temperature=2.0).compute(batch, model_output, signals)

    assert "学生 logits 形状必须与 candidates.item_ids 一致" in str(exc_info.value)


def test_loss_compute_delegates_with_configured_temperature():
    logits = torch.tensor([[math.log(2), 0.0]])
    batch = SimpleNamespace(
        candidates=SimpleNamespace(item_ids=torch.zeros((1, 2), dtype=torch.long))
    )
    model_output = SimpleNamespace(candidate_logits=logits)
    signals = SimpleNamespace(
        teacher_logits=torch.zeros((1, 2)),
        mask=torch.tensor([True]),
    )

    result = ListwiseKLLoss(temperature=2.0).compute(batch, model_output, signals)

    expected = reference_listwise_kl(
        [[math.log(2), 0.0]],
        [[0.0, 0.0]],
        [True],
        2.0,
    )
    assert result.loss_sum.item() == pytest.approx(expected, rel=1e-5, abs=1e-8)
    assert result.valid_count == 1
