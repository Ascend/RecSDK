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

"""rec_distill.data.utils 的最小粒度单元测试。"""

import re

import pytest
import numpy as np
import pandas as pd

from rec_distill.data.utils import _dataframe_cell, compute_dataframe_sha256


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(pd.NA, ["missing", "pd.NA"], id="pd-na"),
        pytest.param(pd.NaT, ["missing", "pd.NaT"], id="pd-nat"),
        pytest.param(None, ["null", None], id="none"),
        pytest.param(np.int64(7), ["value", 7], id="numpy-scalar"),
        pytest.param(float("nan"), ["float", "nan"], id="nan"),
        pytest.param(float("inf"), ["float", "+inf"], id="positive-inf"),
        pytest.param(float("-inf"), ["float", "-inf"], id="negative-inf"),
        pytest.param("movie", ["value", "movie"], id="plain-value"),
    ],
)
def test_dataframe_cell_adds_explicit_type_envelope(value, expected):
    assert _dataframe_cell(value) == expected


def test_compute_dataframe_sha256_returns_stable_sha256():
    frame = pd.DataFrame({"item_id": [1, 2], "label": [0.0, 1.0]})

    first_digest = compute_dataframe_sha256(frame)
    second_digest = compute_dataframe_sha256(frame.copy())

    assert first_digest == second_digest
    assert re.fullmatch(r"[0-9a-f]{64}", first_digest)


def test_compute_dataframe_sha256_ignores_dataframe_index():
    first = pd.DataFrame({"item_id": [1, 2]}, index=[0, 1])
    second = pd.DataFrame({"item_id": [1, 2]}, index=[100, 200])

    assert compute_dataframe_sha256(first) == compute_dataframe_sha256(second)


@pytest.mark.parametrize(
    "changed_frame",
    [
        pytest.param(
            pd.DataFrame({"item_id": [2, 1], "label": [1.0, 0.0]}),
            id="row-order",
        ),
        pytest.param(
            pd.DataFrame({"label": [0.0, 1.0], "item_id": [1, 2]}),
            id="column-order",
        ),
        pytest.param(
            pd.DataFrame({"item_id": [1.0, 2.0], "label": [0.0, 1.0]}),
            id="dtype",
        ),
        pytest.param(
            pd.DataFrame({"item_id": [1, 3], "label": [0.0, 1.0]}),
            id="cell-value",
        ),
        pytest.param(
            pd.DataFrame({"item_id": [1, 2]}),
            id="schema",
        ),
    ],
)
def test_compute_dataframe_sha256_detects_logical_content_changes(changed_frame):
    original = pd.DataFrame({"item_id": [1, 2], "label": [0.0, 1.0]})

    assert compute_dataframe_sha256(original) != compute_dataframe_sha256(changed_frame)


@pytest.mark.parametrize(
    ("first_value", "second_value"),
    [
        pytest.param(None, pd.NA, id="none-vs-pd-na"),
        pytest.param(float("nan"), float("inf"), id="nan-vs-inf"),
    ],
)
def test_compute_dataframe_sha256_distinguishes_special_cell_types(
    first_value,
    second_value,
):
    first = pd.DataFrame({"value": pd.Series([first_value], dtype=object)})
    second = pd.DataFrame({"value": pd.Series([second_value], dtype=object)})

    assert compute_dataframe_sha256(first) != compute_dataframe_sha256(second)


def test_compute_dataframe_sha256_handles_empty_frame_and_retains_schema():
    empty = pd.DataFrame({"item_id": pd.Series([], dtype="int64")})
    same_empty = empty.copy()
    different_schema = pd.DataFrame({"user_id": pd.Series([], dtype="int64")})

    digest = compute_dataframe_sha256(empty)

    assert digest == compute_dataframe_sha256(same_empty)
    assert digest != compute_dataframe_sha256(different_schema)
