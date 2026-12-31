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

from __future__ import annotations

from typing import Any
from collections.abc import Mapping

import torch
from torch import Tensor


def require_tensor(
    name: str,
    value: Any,
    *,
    ndim: int | None = None,
    shape: tuple[int | None, ...] | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    error_type: type[Exception] = ValueError,
) -> Tensor:
    if not isinstance(value, Tensor):
        raise error_type(f"{name} 必须是 Tensor")
    if ndim is not None and value.ndim != ndim:
        raise error_type(f"{name} 必须是 {ndim} 维 Tensor，实际为 {value.ndim} 维")
    if shape is not None:
        actual = tuple(value.shape)
        if len(actual) != len(shape) or any(
            expected is not None and actual_size != expected
            for actual_size, expected in zip(actual, shape, strict=True)
        ):
            raise error_type(f"{name} 形状必须为 {shape}，实际为 {actual}")
    if dtype is not None and value.dtype != dtype:
        raise error_type(f"{name} dtype 必须为 {dtype}，实际为 {value.dtype}")
    if device is not None:
        expected = torch.device(device)
        device_matches = (
            value.device.type == expected.type
            if expected.index is None
            else value.device == expected
        )
        if not device_matches:
            raise error_type(f"{name} device 必须为 {device}，实际为 {value.device}")
    return value


def require_same_shape(
    values: Mapping[str, Tensor],
    *,
    error_type: type[Exception] = ValueError,
) -> tuple[int, ...]:
    if not values:
        raise error_type("同形校验至少需要一个 Tensor")
    shapes: dict[str, tuple[int, ...]] = {}
    for name, value in values.items():
        require_tensor(name, value, error_type=error_type)
        shapes[name] = tuple(value.shape)
    expected = next(iter(shapes.values()))
    if any(shape != expected for shape in shapes.values()):
        details = ", ".join(f"{name}={shape}" for name, shape in shapes.items())
        raise error_type(f"Tensor 形状不一致：{details}")
    return expected


def require_finite_tensor(
    name: str,
    value: Any,
    *,
    error_type: type[Exception] = ValueError,
) -> Tensor:
    tensor = require_tensor(name, value, error_type=error_type)
    if not torch.isfinite(tensor.detach()).all().item():
        raise error_type(f"{name} 包含 NaN 或 Inf")
    return tensor
