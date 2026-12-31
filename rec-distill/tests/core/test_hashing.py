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

"""rec_distill.core.hashing 的最小粒度单元测试。"""

import hashlib
from pathlib import Path
from dataclasses import dataclass
from datetime import date, datetime

import pytest
import numpy as np
import pandas as pd

from rec_distill.core import hashing


@dataclass
class Payload:
    name: str
    count: int


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(None, None, id="none"),
        pytest.param(pd.NA, None, id="pandas-na"),
        pytest.param(pd.NaT, None, id="pandas-nat"),
        pytest.param("文本", "文本", id="string"),
        pytest.param(True, True, id="bool"),
        pytest.param(7, 7, id="integer"),
        pytest.param(1.5, 1.5, id="float"),
        pytest.param(np.int64(8), 8, id="numpy-scalar"),
        pytest.param(np.array([[1, 2], [3, 4]]), [[1, 2], [3, 4]], id="numpy-array"),
        pytest.param(datetime(2026, 1, 2, 3, 4, 5), "2026-01-02T03:04:05", id="datetime"),
        pytest.param(date(2026, 1, 2), "2026-01-02", id="date"),
        pytest.param(Path("data/input"), str(Path("data/input")), id="path"),
        pytest.param(Payload("sample", 2), {"name": "sample", "count": 2}, id="dataclass"),
        pytest.param({"items": (1, 2)}, {"items": [1, 2]}, id="nested-tuple"),
    ],
)
def test_normalize_json_value_converts_supported_values(value, expected):
    assert hashing.normalize_json_value(value) == expected


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_normalize_json_value_rejects_non_finite_float(value):
    with pytest.raises(ValueError, match="canonical_hash 不支持 NaN"):
        hashing.normalize_json_value(value)


@pytest.mark.parametrize("value", [{1: "ambiguous"}, {("key",): 1}])
def test_normalize_json_value_rejects_non_string_dictionary_keys(value):
    with pytest.raises(TypeError, match="字典键必须为 str"):
        hashing.normalize_json_value(value)


def test_normalize_json_value_rejects_unsupported_object():
    with pytest.raises(TypeError, match="不支持的对象类型：object"):
        hashing.normalize_json_value(object())


def test_normalize_json_value_rejects_non_finite_numpy_scalar():
    with pytest.raises(ValueError, match="canonical_hash 不支持 NaN"):
        hashing.normalize_json_value(np.float64("nan"))


def test_canonical_json_bytes_is_utf8_sorted_and_compact():
    value = {"second": "中文", "first": [1, True]}

    assert hashing.canonical_json_bytes(value) == (
        '{"first":[1,true],"second":"中文"}'.encode("utf-8")
    )


def test_canonical_json_bytes_can_skip_normalization_and_allow_nan():
    assert hashing.canonical_json_bytes(
        float("nan"),
        normalize=False,
        allow_nan=True,
    ) == b"NaN"


def test_canonical_json_bytes_rejects_nan_when_normalization_is_disabled_by_default():
    with pytest.raises(ValueError, match="Out of range float values"):
        hashing.canonical_json_bytes(float("nan"), normalize=False)


@pytest.mark.parametrize("data", [b"", b"abc", bytes(range(256))])
def test_sha256_digest_and_hex_match_standard_library(data):
    expected = hashlib.sha256(data)

    assert hashing.sha256_digest(data) == expected.digest()
    assert hashing.sha256_bytes(data) == expected.hexdigest()


def test_compute_file_sha256_hashes_binary_content(tmp_path):
    path = tmp_path / "payload.bin"
    content = bytes(range(256)) * 8193
    path.write_bytes(content)

    assert hashing.compute_file_sha256(path) == hashlib.sha256(content).hexdigest()


def test_canonical_hash_is_independent_of_dictionary_insertion_order():
    first = {"b": 2, "a": 1}
    second = {"a": 1, "b": 2}

    assert hashing.canonical_hash(first) == hashing.canonical_hash(second)
    assert hashing.canonical_hash(first) == hashlib.sha256(b'{"a":1,"b":2}').hexdigest()


def test_canonical_hash_changes_with_logical_content():
    assert hashing.canonical_hash({"value": 1}) != hashing.canonical_hash({"value": 2})
