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

import os
import json
from typing import Any
from uuid import uuid4
from pathlib import Path
from collections.abc import Callable, Iterable

import pandas as pd

from rec_distill.data.utils import compute_dataframe_sha256
from rec_distill.core.hashing import canonical_hash, compute_file_sha256


class DataFiles:
    """数据阶段固定文件名。"""

    EVENTS = "events.parquet"
    SPLIT_EVENTS = "split_events.parquet"
    USER_SEQUENCES = "user_sequences.parquet"
    EVENT_HISTORY_INDEX = "event_history_index.parquet"
    FULL_ITEM_POOL = "full_item_pool.json"
    CUMULATIVE_ITEM_POOL = "cumulative_item_pools.json"
    TRAIN_CANDIDATES = "train_candidates.parquet"
    VALIDATION_CANDIDATES = "validation_candidates.parquet"
    TEST_CANDIDATES = "test_candidates.parquet"
    MANIFEST = "data_manifest.json"


class ArtifactCommitter:
    """统一负责固定落盘和摘要提交。
    提交规则：
    1. begin() 清除本次运行之前的登记状态；
    2. 各产物通过临时文件原子写入；
    3. 每个产物记录逻辑内容哈希和文件字节哈希；
    4. 必需产物全部存在后，最后提交 manifest。
    """

    def __init__(
        self,
        output_dir: str | Path,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._records: dict[str, dict[str, Any]] = {}

    @property
    def manifest_path(self) -> Path:
        return self.output_dir / DataFiles.MANIFEST

    def begin(self) -> None:
        """开始一次新的数据产物提交。

        删除旧 manifest，防止本次写入中途失败时，
        调用方仍将旧 manifest 误认为本次产物已经完整提交。

        output_dir 应当是当前 run 独立的数据目录。
        """
        self._records.clear()   # 字典清空
        self.manifest_path.unlink(missing_ok=True)  # 安全移除"data_manifest.json"
        self._cleanup_temp_files()

    def write_dataframe(
        self,
        name: str,
        data: pd.DataFrame,
        schema_version: str,
    ) -> None:
        """将 DataFrame 原子保存为 Parquet。"""
        target = self._resolve_path(name)

        # 对逻辑表格内容计算摘要，不包含 DataFrame 索引。
        content_sha256 = compute_dataframe_sha256(data)

        def writer(temp_path: Path) -> None:
            data.to_parquet(
                temp_path,
                index=False,
                engine="pyarrow",
            )

        self._atomic_write(target, writer)

        self._records[name] = {
            "path": name,
            "format": "parquet",
            "schema_version": schema_version,
            "row_count": len(data),
            "column_count": len(data.columns),
            "columns": [
                str(column)
                for column in data.columns
            ],
            "content_hash_algorithm": (
                "dataframe-content-v1"
            ),
            "content_sha256": content_sha256,
            "file_hash_algorithm": (
                "file-bytes-sha256"
            ),
            "file_sha256": compute_file_sha256(
                target
            ),
            "size_bytes": target.stat().st_size,    # 文件大小
        }

    def write_json(
        self,
        name: str,
        data: Any,
        schema_version: str,
    ) -> None:
        """将逻辑 JSON 对象原子落盘。"""
        target = self._resolve_path(name)

        # 对逻辑 JSON 对象计算摘要，与缩进无关。
        content_sha256 = canonical_hash(data)
        payload = self._json_bytes(data)

        self._atomic_write(
            target,
            lambda temp_path: self._write_bytes(
                temp_path,
                payload,
            ),
        )

        self._records[name] = {
            "path": name,   # 如 "full_item_pool.json"
            "format": "json",
            "schema_version": schema_version,
            "content_hash_algorithm": (
                "canonical-json-sha256"
            ),
            "content_sha256": content_sha256,
            "file_hash_algorithm": (
                "file-bytes-sha256"
            ),
            "file_sha256": compute_file_sha256(
                target
            ),
            "size_bytes": target.stat().st_size,
        }

    def commit(
        self,
        dataset_version: str,
        config_sha256: str,
        required_files: Iterable[str],
        summary: dict[str, Any],
    ) -> dict[str, Any]:
        """检查必需产物并最后提交 data_manifest.json。"""
        required = sorted(set(required_files))

        missing_records = [
            name
            for name in required
            if name not in self._records
        ]

        if missing_records:
            raise RuntimeError(
                "以下必需产物尚未通过当前提交器写入："
                f"{missing_records}"
            )

        missing_files = [
            name
            for name in required
            if not (self.output_dir / name).is_file()
        ]

        if missing_files:
            raise RuntimeError(
                "以下必需产物未实际落盘："
                f"{missing_files}"
            )

        artifacts = [
            self._records[name]
            for name in sorted(self._records)
        ]

        manifest = {
            "schema_version": "data_manifest_v1",
            "status": "complete",
            "dataset_version": dataset_version,
            "config_sha256": config_sha256,
            "artifact_count": len(artifacts),
            "artifacts": artifacts,
            "summary": summary,
        }

        # manifest 最后写入，作为本阶段完整提交标志。
        self._atomic_write(
            self.manifest_path,
            lambda temp_path: self._write_bytes(
                temp_path,
                self._json_bytes(manifest),
            ),
        )

        return manifest

    def _resolve_path(self, name: str) -> Path:
        """限制产物只能使用当前目录下的固定文件名。"""
        relative = Path(name)

        if (
            relative.is_absolute()
            or ".." in relative.parts
            or len(relative.parts) != 1
        ):
            raise ValueError(
                "产物名必须是当前目录下的固定文件名，"
                f"实际为：{name}"
            )

        if name == DataFiles.MANIFEST:
            raise ValueError(
                "data_manifest.json 只能通过 commit() 写入"
            )

        return self.output_dir / relative

    @staticmethod
    def _json_bytes(value: Any) -> bytes:
        return (
            json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")

    @staticmethod
    def _write_bytes(
        path: Path,
        payload: bytes,
    ) -> None:
        """
        用于将二进制数据（bytes 类型）安全且持久地写入到指定路径的文件中
        :param path:
        :param payload:
        :return:
        """
        with path.open("wb") as file:
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())

    @staticmethod
    def _atomic_write(
        target: Path,
        writer: Callable[[Path], None],
    ) -> None:
        """
        通过临时文件和原子替换避免暴露部分写入；失败时已有目标保持原状，临时文件会被清理。
        :param target:
        :param writer:
        :return:
        """

        temp_path = target.with_name(
            f".{target.name}.{uuid4().hex}.tmp"
        )

        try:
            writer(temp_path)
            os.replace(temp_path, target)
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def abort(self) -> None:
        """终止本次提交。

        只清理临时文件和提交状态，不删除已经写入的正式文件。
        """
        self._records.clear()
        self.manifest_path.unlink(missing_ok=True)
        self._cleanup_temp_files()

    def _cleanup_temp_files(self) -> None:
        """清理当前产物目录中的临时文件。

        不递归清理子目录，也不删除正式产物。
        同一个 output_dir 不允许多个提交器并发写入。
        """
        for temp_path in self.output_dir.glob(".*.tmp"):
            if temp_path.is_file():
                temp_path.unlink(missing_ok=True)
