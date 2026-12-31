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

"""rec_distill.core.validation 的最小粒度单元测试。"""

import pytest

from rec_distill.core import validation


@pytest.mark.parametrize("value", ["cpu", "  cpu  ", "0"])
def test_require_non_empty_string_returns_original_valid_value(value):
    assert validation.require_non_empty_string("name", value) == value


@pytest.mark.parametrize("value", [None, "", "   ", 0, False, ["cpu"]])
def test_require_non_empty_string_rejects_invalid_values(value):
    with pytest.raises(ValueError) as exc_info:
        validation.require_non_empty_string("name", value)

    assert str(exc_info.value) == f"name 必须是非空字符串，实际为 {value!r}"


def test_require_non_empty_string_uses_custom_error_type():
    with pytest.raises(RuntimeError, match="name 必须是非空字符串"):
        validation.require_non_empty_string(
            "name",
            "",
            error_type=RuntimeError,
        )


@pytest.mark.parametrize(
    ("value", "options"),
    [
        pytest.param(0, {}, id="unbounded"),
        pytest.param(1, {"minimum": 1}, id="minimum-inclusive"),
        pytest.param(2, {"maximum": 2}, id="maximum-inclusive"),
        pytest.param(2, {"minimum": 1, "maximum": 3}, id="bounded"),
    ],
)
def test_require_int_returns_valid_integer(value, options):
    assert validation.require_int("count", value, **options) == value


@pytest.mark.parametrize(
    ("value", "options", "requirement"),
    [
        pytest.param(True, {}, "整数", id="bool"),
        pytest.param(1.0, {}, "整数", id="float"),
        pytest.param("1", {}, "整数", id="string"),
        pytest.param(0, {"minimum": 1}, ">= 1 的整数", id="below-minimum"),
        pytest.param(3, {"maximum": 2}, "<= 2 的整数", id="above-maximum"),
        pytest.param(
            0,
            {"minimum": 1, "maximum": 2},
            "位于 [1,2] 的整数",
            id="outside-bounds",
        ),
    ],
)
def test_require_int_rejects_invalid_values(value, options, requirement):
    with pytest.raises(ValueError) as exc_info:
        validation.require_int("count", value, **options)

    assert str(exc_info.value) == f"count 必须是{requirement}，实际为 {value!r}"


@pytest.mark.parametrize(
    ("value", "options"),
    [
        pytest.param(0, {}, id="integer"),
        pytest.param(0.5, {}, id="float"),
        pytest.param(0, {"minimum": 0}, id="minimum-inclusive"),
        pytest.param(1, {"maximum": 1}, id="maximum-inclusive"),
        pytest.param(0.5, {"minimum": 0, "include_minimum": False}, id="minimum-exclusive"),
        pytest.param(0.5, {"maximum": 1, "include_maximum": False}, id="maximum-exclusive"),
    ],
)
def test_require_finite_number_returns_valid_number(value, options):
    assert validation.require_finite_number("ratio", value, **options) == value


@pytest.mark.parametrize(
    ("value", "options", "requirement"),
    [
        pytest.param(True, {}, "位于 , 的有限数", id="bool"),
        pytest.param("1", {}, "位于 , 的有限数", id="string"),
        pytest.param(float("nan"), {}, "位于 , 的有限数", id="nan"),
        pytest.param(float("inf"), {}, "位于 , 的有限数", id="inf"),
        pytest.param(0, {"minimum": 0, "include_minimum": False}, "有限正数", id="not-positive"),
        pytest.param(-1, {"minimum": 0}, "有限非负数", id="negative"),
        pytest.param(1, {"minimum": 0, "maximum": 1, "include_maximum": False}, "位于 [0,1) 的数", id="upper-exclusive"),
        pytest.param(2, {"minimum": 0, "maximum": 1}, "位于 [0,1] 的有限数", id="above-maximum"),
        pytest.param(0, {"minimum": 1, "include_minimum": False}, "位于 (1, 的有限数", id="generic-lower-exclusive"),
        pytest.param(2, {"maximum": 1, "include_maximum": False}, "位于 ,1) 的有限数", id="generic-upper-exclusive"),
    ],
)
def test_require_finite_number_rejects_invalid_values(value, options, requirement):
    with pytest.raises(ValueError) as exc_info:
        validation.require_finite_number("ratio", value, **options)

    assert str(exc_info.value) == f"ratio 必须是{requirement}，实际为 {value!r}"


def test_require_choice_returns_selected_value():
    assert validation.require_choice("backend", "cpu", {"cpu", "gpu"}) == "cpu"


@pytest.mark.parametrize("value", ["npu", "", None, 1])
def test_require_choice_rejects_unknown_or_non_string_values(value):
    with pytest.raises(ValueError) as exc_info:
        validation.require_choice("backend", value, {"cpu", "gpu"})

    assert str(exc_info.value) == (
        f"backend 仅支持 ['cpu', 'gpu']，实际为 {value!r}"
    )


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        pytest.param({"first": [], "second": ()}, 0, id="empty-sequences"),
        pytest.param({"first": [1, 2], "second": "ab"}, 2, id="same-length"),
    ],
)
def test_require_same_length_returns_common_length(values, expected):
    assert validation.require_same_length(values) == expected


def test_require_same_length_requires_at_least_one_sequence():
    with pytest.raises(ValueError, match="等长校验至少需要一个序列"):
        validation.require_same_length({})


def test_require_same_length_reports_each_mismatched_length():
    with pytest.raises(ValueError) as exc_info:
        validation.require_same_length({"first": [1], "second": [1, 2]})

    assert str(exc_info.value) == "序列长度不一致：first=1, second=2"


@pytest.mark.parametrize("values", [[], [1], [1, 2, 3], ["a", "b"]])
def test_require_unique_accepts_unique_values(values):
    assert validation.require_unique("ids", values) is None


@pytest.mark.parametrize("values", [[1, 2, 1], ["a", "a"]])
def test_require_unique_rejects_duplicate_values(values):
    with pytest.raises(ValueError, match="ids 不能包含重复值"):
        validation.require_unique("ids", values)


@pytest.mark.parametrize(
    "value",
    [
        "0" * 64,
        "0123456789abcdef" * 4,
    ],
)
def test_require_sha256_accepts_lowercase_hex_digest(value):
    assert validation.require_sha256("digest", value) == value


@pytest.mark.parametrize("value", ["A" * 64, "0" * 63, "g" * 64, None, 0])
def test_require_sha256_rejects_non_canonical_digest(value):
    with pytest.raises(ValueError, match="digest 必须是 64 位小写 SHA256"):
        validation.require_sha256("digest", value)


@pytest.mark.parametrize("values", [[], [1], [1, 1, 2], ["a", "b", "b"]])
def test_require_non_decreasing_accepts_ordered_sequences(values):
    assert validation.require_non_decreasing("times", values) is None


@pytest.mark.parametrize("values", [[2, 1], [1, 3, 2], ["b", "a"]])
def test_require_non_decreasing_rejects_descending_pairs(values):
    with pytest.raises(ValueError, match="times 必须按非递减顺序排列"):
        validation.require_non_decreasing("times", values)
