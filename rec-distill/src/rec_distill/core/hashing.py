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

"""通用 SHA256、规范 JSON 和逻辑对象摘要。"""

from __future__ import annotations

import json
import math
import hashlib
from typing import Any
from pathlib import Path
from functools import lru_cache
from datetime import date, datetime
from dataclasses import asdict, is_dataclass


@lru_cache(maxsize=1)
def _data_libraries() -> tuple[Any, Any]:
    import numpy as np
    import pandas as pd

    return np, pd


def sha256_digest(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def sha256_bytes(data: bytes) -> str:
    return sha256_digest(data).hex()


def compute_file_sha256(file_path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as file:
        for byte_block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(byte_block)
    return digest.hexdigest()


def _json_value(value: Any, *, np: Any, pd: Any) -> Any:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("canonical_hash 不支持 NaN／Inf")
        return value
    if isinstance(value, np.generic):
        return _json_value(value.item(), np=np, pd=pd)
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist(), np=np, pd=pd)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return _json_value(asdict(value), np=np, pd=pd)
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("字典键必须为 str，避免键类型转换造成歧义")
        return {
            key: _json_value(item, np=np, pd=pd)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_json_value(item, np=np, pd=pd) for item in value]
    raise TypeError(f"不支持的对象类型：{type(value).__name__}")


def normalize_json_value(value: Any) -> Any:
    np, pd = _data_libraries()
    return _json_value(value, np=np, pd=pd)


def canonical_json_bytes(
    value: Any,
    *,
    normalize: bool = True,
    allow_nan: bool = False,
) -> bytes:
    normalized = normalize_json_value(value) if normalize else value
    return json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=allow_nan,
    ).encode("utf-8")


def canonical_hash(value: object) -> str:
    return sha256_bytes(canonical_json_bytes(value))
