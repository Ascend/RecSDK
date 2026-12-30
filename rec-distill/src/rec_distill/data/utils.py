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

import math
import hashlib
from typing import Any

import numpy as np
import pandas as pd

from rec_distill.core.hashing import canonical_json_bytes, normalize_json_value


def _dataframe_cell(value: Any) -> Any:
    """为 DataFrame 单元格添加类型信封，区分不同缺失值。"""
    if value is pd.NA:
        return ["missing", "pd.NA"]
    if value is pd.NaT:
        return ["missing", "pd.NaT"]
    if value is None:
        return ["null", None]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return ["float", "nan"]
        return ["float", "+inf" if value > 0 else "-inf"]
    return ["value", normalize_json_value(value)]


def compute_dataframe_sha256(df: pd.DataFrame) -> str:
    """计算包含列、dtype、行顺序和单元格类型的 DataFrame 逻辑摘要。"""
    digest = hashlib.sha256()

    def update(value: Any) -> None:
        digest.update(canonical_json_bytes(value))
        digest.update(b"\n")

    schema = {
        "format": "dataframe-content-v1",
        "index_included": False,
        "row_count": len(df),
        "columns": [
            {
                "name": normalize_json_value(name),
                "dtype": str(dtype),
            }
            for name, dtype in zip(
                df.columns.tolist(),
                df.dtypes.tolist(),
            )
        ],
    }
    update(schema)
    for row in df.itertuples(index=False, name=None):
        normalized_row = [_dataframe_cell(value) for value in row]
        update(normalized_row)
    return digest.hexdigest()
