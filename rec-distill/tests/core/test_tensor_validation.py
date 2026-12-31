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

"""rec_distill.core.tensor_validation 的最小粒度单元测试。"""

import torch
import pytest

from rec_distill.core import tensor_validation


def test_require_tensor_returns_same_tensor_when_all_constraints_match():
    value = torch.ones((2, 3), dtype=torch.float32)

    result = tensor_validation.require_tensor(
        "features",
        value,
        ndim=2,
        shape=(2, None),
        dtype=torch.float32,
        device="cpu",
    )

    assert result is value


@pytest.mark.parametrize(
    ("value", "options", "expected_message"),
    [
        pytest.param([1, 2], {}, "features 必须是 Tensor", id="not-tensor"),
        pytest.param(
            torch.ones(3),
            {"ndim": 2},
            "features 必须是 2 维 Tensor，实际为 1 维",
            id="wrong-ndim",
        ),
        pytest.param(
            torch.ones((2, 3)),
            {"shape": (2, 3, 1)},
            "features 形状必须为 (2, 3, 1)，实际为 (2, 3)",
            id="wrong-shape-rank",
        ),
        pytest.param(
            torch.ones((2, 3)),
            {"shape": (2, 4)},
            "features 形状必须为 (2, 4)，实际为 (2, 3)",
            id="wrong-shape-size",
        ),
        pytest.param(
            torch.ones(2, dtype=torch.float32),
            {"dtype": torch.int64},
            "features dtype 必须为 torch.int64，实际为 torch.float32",
            id="wrong-dtype",
        ),
        pytest.param(
            torch.ones(2),
            {"device": "cuda"},
            "features device 必须为 cuda，实际为 cpu",
            id="wrong-device",
        ),
    ],
)
def test_require_tensor_rejects_each_constraint_violation(
    value,
    options,
    expected_message,
):
    with pytest.raises(ValueError) as exc_info:
        tensor_validation.require_tensor("features", value, **options)

    assert str(exc_info.value) == expected_message


def test_require_tensor_uses_custom_error_type():
    with pytest.raises(RuntimeError, match="features 必须是 Tensor"):
        tensor_validation.require_tensor(
            "features",
            None,
            error_type=RuntimeError,
        )


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        pytest.param({"only": torch.ones((2, 3))}, (2, 3), id="single"),
        pytest.param(
            {"first": torch.ones(2), "second": torch.zeros(2)},
            (2,),
            id="multiple",
        ),
    ],
)
def test_require_same_shape_returns_common_shape(values, expected):
    assert tensor_validation.require_same_shape(values) == expected


def test_require_same_shape_requires_at_least_one_tensor():
    with pytest.raises(ValueError, match="同形校验至少需要一个 Tensor"):
        tensor_validation.require_same_shape({})


def test_require_same_shape_rejects_non_tensor_member():
    with pytest.raises(ValueError, match="second 必须是 Tensor"):
        tensor_validation.require_same_shape(
            {"first": torch.ones(2), "second": [1, 2]}
        )


def test_require_same_shape_reports_each_shape():
    with pytest.raises(ValueError) as exc_info:
        tensor_validation.require_same_shape(
            {"first": torch.ones(2), "second": torch.ones(3)}
        )

    assert str(exc_info.value) == "Tensor 形状不一致：first=(2,), second=(3,)"


@pytest.mark.parametrize(
    "value",
    [
        torch.tensor([1, 2]),
        torch.tensor([0.0, -1.5, float("1e30")]),
        torch.tensor(True),
    ],
)
def test_require_finite_tensor_returns_same_finite_tensor(value):
    assert tensor_validation.require_finite_tensor("features", value) is value


@pytest.mark.parametrize(
    "value",
    [
        torch.tensor(float("nan")),
        torch.tensor(float("inf")),
        torch.tensor(float("-inf")),
        torch.tensor([0.0, float("nan")]),
    ],
)
def test_require_finite_tensor_rejects_non_finite_values(value):
    with pytest.raises(ValueError, match="features 包含 NaN 或 Inf"):
        tensor_validation.require_finite_tensor("features", value)


def test_require_finite_tensor_rejects_non_tensor_before_finite_check():
    with pytest.raises(ValueError, match="features 必须是 Tensor"):
        tensor_validation.require_finite_tensor("features", [1.0])
