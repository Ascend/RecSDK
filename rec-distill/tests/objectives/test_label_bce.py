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

"""rec_distill.objectives.label_bce 的最小粒度单元测试。"""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import pytest

from rec_distill.core.errors import ContractError
from rec_distill.objectives.label_bce import LabelBCELoss


def make_batch(logits, hard_labels):
    return SimpleNamespace(
        candidates=SimpleNamespace(
            item_ids=torch.zeros(logits.shape, dtype=torch.long)
        ),
        hard_labels=hard_labels,
    )


@pytest.mark.parametrize(
    ("logits", "hard_labels", "expected_loss", "expected_count"),
    [
        pytest.param(
            [[0.0, 0.0]],
            [[0.0, 1.0]],
            2 * math.log(2),
            2,
            id="uniform-binary-labels",
        ),
        pytest.param(
            [[2.0, -2.0]],
            [[1.0, 0.0]],
            2 * math.log1p(math.exp(-2)),
            2,
            id="two-correct-predictions",
        ),
        pytest.param(
            [[2.0, -2.0]],
            [[0.0, 1.0]],
            2 * math.log1p(math.exp(2)),
            2,
            id="two-wrong-predictions",
        ),
        pytest.param(
            [[0.0, 1.0], [-1.0, 2.0]],
            [[1, 1], [0, 0]],
            math.log(2) + 2 * math.log1p(math.exp(-1)) + math.log1p(math.exp(2)),
            4,
            id="integer-labels-and-multiple-events",
        ),
    ],
)
def test_compute_matches_binary_cross_entropy_sum(
    logits,
    hard_labels,
    expected_loss,
    expected_count,
):
    logits_tensor = torch.tensor(logits)
    labels_tensor = torch.tensor(hard_labels)
    batch = make_batch(logits_tensor, labels_tensor)
    model_output = SimpleNamespace(candidate_logits=logits_tensor)

    result = LabelBCELoss().compute(batch, model_output, signals=None)

    assert result.loss_sum.item() == pytest.approx(expected_loss, rel=1e-6)
    assert result.valid_count == expected_count


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_compute_returns_float32_loss_for_supported_input_dtypes(dtype):
    logits = torch.tensor([[0.0, 0.0]], dtype=dtype)
    labels = torch.tensor([[0.0, 1.0]], dtype=dtype)
    batch = make_batch(logits, labels)
    model_output = SimpleNamespace(candidate_logits=logits)

    result = LabelBCELoss().compute(batch, model_output, signals=None)

    assert result.loss_sum.dtype == torch.float32
    assert result.loss_sum.item() == pytest.approx(2 * math.log(2), rel=1e-6)


def test_compute_returns_zero_sum_for_empty_batch():
    logits = torch.empty((0, 3))
    labels = torch.empty((0, 3))
    batch = make_batch(logits, labels)
    model_output = SimpleNamespace(candidate_logits=logits)

    result = LabelBCELoss().compute(batch, model_output, signals=None)

    assert result.loss_sum.item() == 0.0
    assert result.valid_count == 0


@pytest.mark.parametrize("signals", [object(), SimpleNamespace()], ids=["object", "signals"])
def test_compute_rejects_any_teacher_signals(signals):
    logits = torch.zeros((1, 2))
    batch = make_batch(logits, torch.tensor([[0.0, 1.0]]))
    model_output = SimpleNamespace(candidate_logits=logits)

    with pytest.raises(ContractError) as exc_info:
        LabelBCELoss().compute(batch, model_output, signals)

    assert str(exc_info.value) == "label_bce 只使用真实标签，不接收教师信号"


def test_compute_rejects_logits_shape_mismatch():
    logits = torch.zeros((1, 2))
    batch = SimpleNamespace(
        candidates=SimpleNamespace(item_ids=torch.zeros((1, 3), dtype=torch.long)),
        hard_labels=torch.zeros((1, 2)),
    )
    model_output = SimpleNamespace(candidate_logits=logits)

    with pytest.raises(ContractError) as exc_info:
        LabelBCELoss().compute(batch, model_output, signals=None)

    assert "candidate_logits 必须与 candidates.item_ids 形状一致" in str(exc_info.value)


def test_compute_requires_hard_labels():
    logits = torch.zeros((1, 2))
    batch = make_batch(logits, None)
    model_output = SimpleNamespace(candidate_logits=logits)

    with pytest.raises(ContractError) as exc_info:
        LabelBCELoss().compute(batch, model_output, signals=None)

    assert str(exc_info.value) == "label_bce 要求 TrainBatch.hard_labels 不能为 None"


@pytest.mark.parametrize("labels_shape", [(2,), (1, 3), (2, 2)])
def test_compute_rejects_hard_labels_shape_mismatch(labels_shape):
    logits = torch.zeros((1, 2))
    batch = make_batch(logits, torch.zeros(labels_shape))
    model_output = SimpleNamespace(candidate_logits=logits)

    with pytest.raises(ContractError) as exc_info:
        LabelBCELoss().compute(batch, model_output, signals=None)

    assert "hard_labels 必须与 candidate_logits 形状一致" in str(exc_info.value)


@pytest.mark.parametrize("invalid_value", [math.nan, math.inf, -math.inf])
def test_compute_rejects_non_finite_hard_labels(invalid_value):
    logits = torch.zeros((1, 2))
    labels = torch.tensor([[0.0, invalid_value]])
    batch = make_batch(logits, labels)
    model_output = SimpleNamespace(candidate_logits=logits)

    with pytest.raises(ContractError) as exc_info:
        LabelBCELoss().compute(batch, model_output, signals=None)

    assert str(exc_info.value) == "label_bce hard_labels 不能包含 NaN 或无穷大"


@pytest.mark.parametrize("invalid_value", [-1.0, 0.5, 2.0])
def test_compute_rejects_non_binary_hard_labels(invalid_value):
    logits = torch.zeros((1, 2))
    labels = torch.tensor([[0.0, invalid_value]])
    batch = make_batch(logits, labels)
    model_output = SimpleNamespace(candidate_logits=logits)

    with pytest.raises(ContractError) as exc_info:
        LabelBCELoss().compute(batch, model_output, signals=None)

    assert str(exc_info.value) == "label_bce hard_labels 只能包含 0 或 1"
