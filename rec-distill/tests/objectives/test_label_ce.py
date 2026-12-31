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

"""rec_distill.objectives.label_ce 的最小粒度单元测试。"""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import pytest

from rec_distill.core.errors import ContractError
from rec_distill.objectives.label_ce import LabelCELoss


def make_batch(logits, positive_index):
    return SimpleNamespace(
        candidates=SimpleNamespace(
            item_ids=torch.zeros(logits.shape, dtype=torch.long),
            positive_index=positive_index,
        )
    )


@pytest.mark.parametrize(
    ("logits", "positive_index", "expected_loss", "expected_count"),
    [
        pytest.param([[0.0, 0.0]], [0], math.log(2), 1, id="uniform-two-classes"),
        pytest.param([[0.0, 0.0]], [1], math.log(2), 1, id="second-target"),
        pytest.param(
            [[2.0, 0.0], [0.0, 2.0]],
            [0, 1],
            2 * math.log1p(math.exp(-2)),
            2,
            id="two-correct-predictions",
        ),
        pytest.param(
            [[1.0, 0.0], [0.0, 1.0]],
            [1, 0],
            2 * math.log1p(math.exp(1)),
            2,
            id="two-wrong-predictions",
        ),
    ],
)
def test_compute_matches_cross_entropy_sum(
    logits,
    positive_index,
    expected_loss,
    expected_count,
):
    logits_tensor = torch.tensor(logits)
    batch = make_batch(logits_tensor, torch.tensor(positive_index, dtype=torch.long))
    model_output = SimpleNamespace(candidate_logits=logits_tensor)

    result = LabelCELoss().compute(batch, model_output, signals=None)

    assert result.loss_sum.item() == pytest.approx(expected_loss, rel=1e-6)
    assert result.valid_count == expected_count


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_compute_returns_float32_loss_for_supported_input_dtypes(dtype):
    logits = torch.tensor([[0.0, 0.0]], dtype=dtype)
    batch = make_batch(logits, torch.tensor([0], dtype=torch.long))
    model_output = SimpleNamespace(candidate_logits=logits)

    result = LabelCELoss().compute(batch, model_output, signals=None)

    assert result.loss_sum.dtype == torch.float32
    assert result.loss_sum.item() == pytest.approx(math.log(2), rel=1e-6)


def test_compute_returns_zero_sum_for_empty_batch():
    logits = torch.empty((0, 3))
    batch = make_batch(logits, torch.empty(0, dtype=torch.long))
    model_output = SimpleNamespace(candidate_logits=logits)

    result = LabelCELoss().compute(batch, model_output, signals=None)

    assert result.loss_sum.item() == 0.0
    assert result.valid_count == 0


@pytest.mark.parametrize("signals", [object(), SimpleNamespace()], ids=["object", "signals"])
def test_compute_rejects_any_teacher_signals(signals):
    logits = torch.zeros((1, 2))
    batch = make_batch(logits, torch.tensor([0], dtype=torch.long))
    model_output = SimpleNamespace(candidate_logits=logits)

    with pytest.raises(ContractError) as exc_info:
        LabelCELoss().compute(batch, model_output, signals)

    assert str(exc_info.value) == "label_ce 只使用真实标签，不接收教师信号"


def test_compute_rejects_logits_shape_mismatch():
    logits = torch.zeros((1, 2))
    batch = SimpleNamespace(
        candidates=SimpleNamespace(
            item_ids=torch.zeros((1, 3), dtype=torch.long),
            positive_index=torch.tensor([0], dtype=torch.long),
        )
    )
    model_output = SimpleNamespace(candidate_logits=logits)

    with pytest.raises(ContractError) as exc_info:
        LabelCELoss().compute(batch, model_output, signals=None)

    assert "candidate_logits 必须与 candidates.item_ids 形状一致" in str(exc_info.value)


@pytest.mark.parametrize("dtype", [torch.int32, torch.float32, torch.bool])
def test_compute_rejects_non_int64_positive_index(dtype):
    logits = torch.zeros((1, 2))
    batch = make_batch(logits, torch.tensor([0], dtype=dtype))
    model_output = SimpleNamespace(candidate_logits=logits)

    with pytest.raises(ContractError) as exc_info:
        LabelCELoss().compute(batch, model_output, signals=None)

    assert str(exc_info.value) == "label_ce candidates.positive_index 必须是 int64 Tensor"


@pytest.mark.parametrize("positive_index", [-1, 2, 10])
def test_compute_rejects_out_of_range_positive_index(positive_index):
    logits = torch.zeros((1, 2))
    batch = make_batch(
        logits,
        torch.tensor([positive_index], dtype=torch.long),
    )
    model_output = SimpleNamespace(candidate_logits=logits)

    with pytest.raises(ContractError) as exc_info:
        LabelCELoss().compute(batch, model_output, signals=None)

    assert str(exc_info.value) == "label_ce candidates.positive_index 超出固定候选范围"
