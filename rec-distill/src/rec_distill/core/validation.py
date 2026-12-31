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

import re
import math
from typing import Any
from collections.abc import Collection, Mapping, Sequence, Sized


_SHA256 = re.compile(r"[0-9a-f]{64}")


def require_non_empty_string(
    name: str,
    value: Any,
    *,
    error_type: type[Exception] = ValueError,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise error_type(f"{name} 必须是非空字符串，实际为 {value!r}")
    return value


def require_int(
    name: str,
    value: Any,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
    error_type: type[Exception] = ValueError,
) -> int:
    valid = not isinstance(value, bool) and isinstance(value, int)
    if valid and minimum is not None:
        valid = value >= minimum
    if valid and maximum is not None:
        valid = value <= maximum
    if not valid:
        if minimum is not None and maximum is None:
            requirement = f">= {minimum} 的整数"
        elif minimum is None and maximum is not None:
            requirement = f"<= {maximum} 的整数"
        elif minimum is not None and maximum is not None:
            requirement = f"位于 [{minimum},{maximum}] 的整数"
        else:
            requirement = "整数"
        raise error_type(f"{name} 必须是{requirement}，实际为 {value!r}")
    return value


def require_finite_number(
    name: str,
    value: Any,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    include_minimum: bool = True,
    include_maximum: bool = True,
    error_type: type[Exception] = ValueError,
) -> int | float:
    valid = (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )
    if valid and minimum is not None:
        valid = value >= minimum if include_minimum else value > minimum
    if valid and maximum is not None:
        valid = value <= maximum if include_maximum else value < maximum
    if not valid:
        if minimum == 0 and maximum is None and not include_minimum:
            requirement = "有限正数"
        elif minimum == 0 and maximum is None and include_minimum:
            requirement = "有限非负数"
        elif minimum == 0 and maximum == 1 and include_minimum and not include_maximum:
            requirement = "位于 [0,1) 的数"
        else:
            lower = "" if minimum is None else f"{'[' if include_minimum else '('}{minimum}"
            upper = "" if maximum is None else f"{maximum}{']' if include_maximum else ')'}"
            requirement = f"位于 {lower},{upper} 的有限数"
        raise error_type(f"{name} 必须是{requirement}，实际为 {value!r}")
    return value


def require_choice(
    name: str,
    value: Any,
    choices: Collection[str],
    *,
    error_type: type[Exception] = ValueError,
) -> str:
    if not isinstance(value, str) or value not in choices:
        raise error_type(f"{name} 仅支持 {sorted(choices)}，实际为 {value!r}")
    return value


def require_same_length(
    values: Mapping[str, Sized],
    *,
    error_type: type[Exception] = ValueError,
) -> int:
    if not values:
        raise error_type("等长校验至少需要一个序列")
    lengths = {name: len(value) for name, value in values.items()}
    expected = next(iter(lengths.values()))
    if any(length != expected for length in lengths.values()):
        details = ", ".join(f"{name}={length}" for name, length in lengths.items())
        raise error_type(f"序列长度不一致：{details}")
    return expected


def require_unique(
    name: str,
    values: Collection[Any],
    *,
    error_type: type[Exception] = ValueError,
) -> None:
    if len(set(values)) != len(values):
        raise error_type(f"{name} 不能包含重复值")


def require_sha256(
    name: str,
    value: Any,
    *,
    error_type: type[Exception] = ValueError,
) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise error_type(f"{name} 必须是 64 位小写 SHA256")
    return value


def require_non_decreasing(
    name: str,
    values: Sequence[Any],
    *,
    error_type: type[Exception] = ValueError,
) -> None:
    if any(current < previous for previous, current in zip(values, values[1:])):
        raise error_type(f"{name} 必须按非递减顺序排列")
