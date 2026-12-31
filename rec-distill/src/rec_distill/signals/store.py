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

"""内存调试存储和带原子提交、完整性校验的 Parquet 信号存储。"""

from __future__ import annotations

import os
import re
import json
import shutil
import tempfile
from typing import Any
from pathlib import Path
from dataclasses import replace
from collections.abc import Mapping, Sequence

import torch
import pyarrow as pa
import pyarrow.parquet as pq

from rec_distill.core.interfaces import SignalStore
from rec_distill.core.errors import ConfigError, SignalError
from rec_distill.signals.schema import SignalSchemaValidator
from rec_distill.core.types import CommitInfo, SignalKey, SignalReader, SignalRecord
from rec_distill.core.hashing import (
    canonical_hash,
    canonical_json_bytes,
    compute_file_sha256,
    sha256_bytes,
)

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_MANIFEST_FIELDS = {
    "partition",
    "record_count",
    "parquet_sha256",
    "commit_id",
    "manifest",
}


def _copy_record(record: SignalRecord) -> SignalRecord:
    return replace(
        record,
        values=record.values.detach().float().cpu().clone(),
    )


def _validate_partition_name(partition: str) -> None:
    if not isinstance(partition, str) or not partition.strip():
        raise SignalError("信号 partition 必须是非空字符串")


def _validate_uncommitted(
    records: Sequence[SignalRecord],
    validator: SignalSchemaValidator,
) -> None:
    if any(record.commit_id is not None for record in records):
        raise SignalError("write_partition 只接受 commit_id=null 的新信号")
    validator.validate_partition(records)


def _commit_identity(
    *,
    partition: str,
    record_count: int,
    parquet_sha256: str | None,
    manifest: Mapping[str, Any],
) -> tuple[str, dict[str, Any]]:
    payload: dict[str, Any] = {
        "partition": partition,
        "record_count": record_count,
        "parquet_sha256": parquet_sha256,
        "manifest": dict(manifest),
    }
    # commit_id 不包含 manifest 文件自身的摘要，避免循环依赖。
    return canonical_hash(payload), payload


class MemorySignalStore:
    """仅用于单元测试和单进程调试；进程退出后数据丢失。"""

    def __init__(
        self,
        *,
        validator: SignalSchemaValidator | None = None,
    ) -> None:
        self.validator = validator or SignalSchemaValidator()
        self._partitions: dict[str, tuple[SignalRecord, ...]] = {}  # 待提交分区，例如：{"teacher_v1/train": (record1, ...)}
        self._commits: dict[str, tuple[CommitInfo, tuple[SignalRecord, ...]]] = {}  #  已提交信号，例如：{"a1b2c3": (info, (record1, ...))}

    def write_partition(
        self,
        records: Sequence[SignalRecord],
        partition: str,
    ) -> None:
        _validate_partition_name(partition)
        _validate_uncommitted(records, self.validator)
        if partition in self._partitions:
            raise SignalError(f"未提交信号分区已存在：{partition!r}")
        self._partitions[partition] = tuple(
            _copy_record(record) for record in records
        )

    def commit(
        self,
        partition: str,
        manifest: Mapping[str, Any],
    ) -> CommitInfo:
        _validate_partition_name(partition)
        if not isinstance(manifest, Mapping):
            raise SignalError("commit manifest 必须是 Mapping")
        try:
            records = self._partitions[partition]
        except KeyError as exc:
            raise SignalError(f"未找到待提交信号分区：{partition!r}") from exc
        self.validator.validate_partition(records)
        commit_id, payload = _commit_identity(
            partition=partition,
            record_count=len(records),
            parquet_sha256=None,
            manifest=manifest,
        )
        manifest_sha256 = canonical_hash({**payload, "commit_id": commit_id})

        info = CommitInfo(
            commit_id=commit_id,
            partition=partition,
            record_count=len(records),
            manifest_sha256=manifest_sha256,
        )
        if commit_id not in self._commits:
            committed = tuple(
                replace(record, commit_id=commit_id) for record in records
            )
            self._commits[commit_id] = (info, committed)
        return self._commits[commit_id][0]  # CommitInfo

    def open_committed(self, commit_id: str) -> SignalReader:
        try:
            _, records = self._commits[commit_id]   # tuple[CommitInfo, tuple[SignalRecord, ...]]
        except KeyError as exc:
            raise SignalError(f"未找到已提交信号：{commit_id!r}") from exc
        self.validator.validate_partition(records)
        # 保留已绑定的 commit_id，仅克隆 values 以隔离读取方。
        return tuple(_copy_record(record) for record in records)


class ParquetSignalStore:
    """正式跨进程信号存储。

    暂存未提交信号
    → 原子发布不可变版本
    → 按 commit_id 完整校验并读取

    目录布局：
      root/_staging/<partition-sha256>.parquet
      root/commits/<commit-id>/data.parquet
      root/commits/<commit-id>/manifest.json

    commit 通过原子目录发布；open_committed 不信任目录中的既有文件。
    """

    def __init__(
        self,
        output_dir: str | Path,
        *,
        validator: SignalSchemaValidator | None = None,
    ) -> None:
        self.root = Path(output_dir).expanduser().resolve()
        self.validator = validator or SignalSchemaValidator()
        self._staging = self.root / "_staging"  # 暂存区
        self._commits = self.root / "commits"

    # 分区标识符 -> sha256唯一映射
    def _staging_path(self, partition: str) -> Path:
        partition_id = sha256_bytes(partition.encode("utf-8"))
        return self._staging / f"{partition_id}.parquet"

    def _commit_dir(self, commit_id: str) -> Path:
        return self._commits / commit_id

    def write_partition(
        self,
        records: Sequence[SignalRecord],
        partition: str,
    ) -> None:
        _validate_partition_name(partition)
        _validate_uncommitted(records, self.validator)
        path = self._staging_path(partition)
        # 当前实现：一个分区的全部记录收集完成后，只调用一次 write_partition()。同一个暂存分区不能重复写入，因此暂时不支持对同一分区多次追加。
        if path.exists():
            raise SignalError(f"未提交信号分区已存在：{partition!r}, 路径：{path.resolve()}")
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            self._write_parquet(temporary, records)
            try:
                os.link(temporary, path)
            except FileExistsError as exc:
                raise SignalError(
                    f"未提交信号分区已存在：{partition!r}, 路径：{path.resolve()}"
                ) from exc
            except OSError as exc:
                raise SignalError(
                    f"发布未提交信号分区失败：{partition!r}，"
                    f"路径：{path.resolve()}，原因={exc}"
                ) from exc
        finally:
            temporary.unlink(missing_ok=True)

    def commit(
        self,
        partition: str,
        manifest: Mapping[str, Any],
    ) -> CommitInfo:
        _validate_partition_name(partition)
        if not isinstance(manifest, Mapping):
            raise SignalError("commit manifest 必须是 Mapping")
        staging = self._staging_path(partition)
        if not staging.is_file():
            raise SignalError(f"未找到待提交信号分区：{partition!r}")
        # 提交前重新从磁盘解析，避免只校验内存中的另一份记录。
        records = self._read_parquet(staging)
        parquet_sha256 = compute_file_sha256(staging)
        commit_id, payload = _commit_identity(
            partition=partition,
            record_count=len(records),
            parquet_sha256=parquet_sha256,
            manifest=manifest,
        )
        final_dir = self._commit_dir(commit_id)
        if final_dir.exists():
            return self._reuse_committed(
                commit_id=commit_id,
                partition=partition,
                expected_record_count=len(records),
            )

        self._commits.mkdir(parents=True, exist_ok=True)
        temporary_dir = Path(
            tempfile.mkdtemp(prefix=f".{commit_id}.", dir=self._commits)
        )

        # 原子发布：先写入临时目录，再原子重命名；其他进程只会看到 1.完整提交目录尚不存在；2.完整提交目录已经存在。
        try:
            data_path = temporary_dir / "data.parquet"
            shutil.copyfile(staging, data_path)  # 复制 Parquet 文件，从暂存区到提交区
            if compute_file_sha256(data_path) != parquet_sha256:
                raise SignalError("提交副本的 Parquet SHA256 与暂存文件不一致")
            manifest_path = temporary_dir / "manifest.json"
            manifest_bytes = canonical_json_bytes({**payload, "commit_id": commit_id})
            with manifest_path.open("wb") as handle:
                handle.write(manifest_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_dir, final_dir)
        except FileExistsError as exc:
            # 另一进程可能同时发布同一内容；以下读取会执行完整校验。
            if not final_dir.is_dir():
                raise SignalError(f"原子发布信号 commit 失败：{exc}") from exc
            return self._reuse_committed(
                commit_id=commit_id,
                partition=partition,
                expected_record_count=len(records),
            )
        except OSError as exc:
            if not final_dir.is_dir():
                raise SignalError(f"原子发布信号 commit 失败：{exc}") from exc
            return self._reuse_committed(
                commit_id=commit_id,
                partition=partition,
                expected_record_count=len(records),
            )
        finally:
            if temporary_dir.exists():
                shutil.rmtree(temporary_dir)

        return self._build_commit_info(
            commit_id=commit_id,
            partition=partition,
            record_count=len(records),
        )

    def _reuse_committed(
        self,
        *,
        commit_id: str,
        partition: str,
        expected_record_count: int,
    ) -> CommitInfo:
        opened = self.open_committed(commit_id)
        if len(opened) != expected_record_count:
            raise SignalError(f"已存在 commit 的行数不一致：{commit_id}")
        return self._build_commit_info(
            commit_id=commit_id,
            partition=partition,
            record_count=len(opened),
        )

    def _build_commit_info(
        self,
        *,
        commit_id: str,
        partition: str,
        record_count: int,
    ) -> CommitInfo:
        manifest_path = self._commit_dir(commit_id) / "manifest.json"
        try:
            manifest_sha256 = compute_file_sha256(manifest_path)
        except OSError as exc:
            raise SignalError(
                f"无法读取信号 manifest：{manifest_path}，原因={exc}"
            ) from exc
        return CommitInfo(
            commit_id=commit_id,
            partition=partition,
            record_count=record_count,
            manifest_sha256=manifest_sha256,
        )

    def open_committed(self, commit_id: str) -> SignalReader:
        if not isinstance(commit_id, str) or not _SHA256.fullmatch(commit_id):
            raise SignalError("commit_id 必须是 64 位小写 SHA256")
        commit_dir = self._commit_dir(commit_id)
        manifest_path = commit_dir / "manifest.json"
        data_path = commit_dir / "data.parquet"
        try:
            manifest_bytes = manifest_path.read_bytes()
            payload = json.loads(manifest_bytes.decode("utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise SignalError(f"无法读取信号 manifest：{commit_id}，原因={exc}") from exc
        if not isinstance(payload, dict) or set(payload) != _MANIFEST_FIELDS:
            raise SignalError(f"信号 manifest 字段不完整或包含未知字段：{commit_id}")
        if payload["commit_id"] != commit_id:
            raise SignalError(f"信号 manifest 的 commit_id 与目录不一致：{commit_id}")

        base_payload = {key: value for key, value in payload.items() if key != "commit_id"}
        expected_id = canonical_hash(base_payload)
        if expected_id != commit_id:
            raise SignalError(f"信号 manifest 内容摘要与 commit_id 不一致：{commit_id}")
        if not isinstance(payload["record_count"], int) or payload["record_count"] <= 0:
            raise SignalError(f"信号 manifest record_count 非法：{commit_id}")
        if not isinstance(payload["parquet_sha256"], str) or not _SHA256.fullmatch(
            payload["parquet_sha256"]
        ):
            raise SignalError(f"信号 manifest parquet_sha256 非法：{commit_id}")
        try:
            actual_sha256 = compute_file_sha256(data_path)
        except OSError as exc:
            raise SignalError(f"无法读取信号 Parquet：{data_path}，原因={exc}") from exc
        if actual_sha256 != payload["parquet_sha256"]:
            raise SignalError(f"信号 Parquet SHA256 校验失败：{commit_id}")

        records = self._read_parquet(data_path)
        if len(records) != payload["record_count"]:
            raise SignalError(
                f"信号 Parquet 行数校验失败：manifest={payload['record_count']}，"
                f"实际={len(records)}"
            )
        # Parquet 行只保存未提交记录；读取时用已验证的目录 commit_id 绑定。
        # _read_parquet() 已新建 values Tensor，无需再次克隆。
        committed = tuple(
            replace(record, commit_id=commit_id) for record in records
        )
        return committed

    def cleanup_staging(
        self,
        partition: str,
        commit_id: str,
        *,
        expected_record_count: int | None = None,
    ) -> None:
        """验证正式提交后删除对应暂存文件；重复清理是无操作。

        清理不会删除或修改正式 commit。暂存文件必须仍与该 commit manifest
        记录的 partition、parquet_sha256 完全一致，否则拒绝删除。清理后不能
        再依赖暂存文件重试 commit(partition, manifest)，但 open_committed()
        和已提交版本身份不受影响。
        """
        _validate_partition_name(partition)
        # 先验证正式数据、manifest、schema 和记录，避免仅因目录存在就清理。
        committed = self.open_committed(commit_id)
        if expected_record_count is not None and len(committed) != expected_record_count:
            raise SignalError(
                "正式教师信号提交后的 record_count 校验失败："
                f"期望 {expected_record_count}，实际 {len(committed)}"
            )
        manifest_path = self._commit_dir(commit_id) / "manifest.json"
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise SignalError(
                f"清理前无法重新读取信号 manifest：{commit_id}，原因={exc}"
            ) from exc
        if payload["partition"] != partition:
            raise SignalError(
                f"暂存分区与 commit 不一致：partition={partition!r}，"
                f"commit 分区={payload['partition']!r}"
            )

        staging = self._staging_path(partition)
        if not staging.exists():
            return
        if not staging.is_file():
            raise SignalError(f"待清理暂存路径不是普通文件：{staging}")
        try:
            actual_sha256 = compute_file_sha256(staging)
        except FileNotFoundError:
            # 另一进程可能已完成同一次幂等清理。
            return
        except OSError as exc:
            raise SignalError(f"无法读取待清理暂存文件：{staging}，原因={exc}") from exc
        if actual_sha256 != payload["parquet_sha256"]:
            raise SignalError(
                f"暂存文件与 commit 内容不一致，拒绝清理：{staging}"
            )
        try:
            staging.unlink()
        except FileNotFoundError:
            return
        except OSError as exc:
            raise SignalError(f"删除暂存文件失败：{staging}，原因={exc}") from exc

    def _write_parquet(
        self,
        path: Path,
        records: Sequence[SignalRecord],
    ) -> None:
        """
        如果数据量大，建议使用 PyArrow 直接处理，性能更好。
        如果数据来自 Pandas，直接使用 df.to_parquet() 最方便。
        :param path:
        :param records:
        :return:
        """
        rows = [self._to_row(record) for record in records]
        try:
            # 使用 PyArrow (pa) 库，将 Python 列表 rows 转换为 Arrow Table 对象。
            table = pa.Table.from_pylist(rows, schema=self._arrow_schema(pa))
            pq.write_table(table, path, compression="zstd")
        except Exception as exc:
            raise SignalError(f"写入信号 Parquet 失败：{path}，原因={exc}") from exc

    def _read_parquet(self, path: Path) -> tuple[SignalRecord, ...]:
        try:
            table = pq.read_table(path)
        except Exception as exc:
            raise SignalError(f"读取信号 Parquet 失败：{path}，原因={exc}") from exc
        expected_schema = self._arrow_schema(pa)
        if not table.schema.equals(expected_schema, check_metadata=False):  # 校验Parquet文件的Schema（模式/结构是否符合预期
            raise SignalError(
                f"信号 Parquet schema 不一致：{path}；"
                f"实际={table.schema}，要求={expected_schema}"
            )
        records = tuple(self._from_row(row) for row in table.to_pylist())   # 将Parquet表转换为Python字典列表，并将每个字典转换为SignalRecord对象
        self.validator.validate_partition(records)
        return records

    @staticmethod
    def _arrow_schema(pa: Any) -> Any:
        list_int64 = pa.list_(pa.int64())
        list_float32 = pa.list_(pa.float32())
        return pa.schema([
            ("schema_version", pa.string()),
            ("namespace", pa.string()),
            ("event_id", pa.string()),
            ("task_id", pa.string()),
            ("view_id", pa.string()),
            ("teacher_version", pa.string()),
            ("checkpoint_sha256", pa.string()),
            ("event_time", pa.int64()),
            ("feature_cutoff", pa.int64()),
            ("label_available_time", pa.int64()),
            ("teacher_train_start", pa.int64()),
            ("teacher_train_end", pa.int64()),
            ("teacher_label_cutoff", pa.int64()),
            ("history_hash", pa.string()),
            ("candidate_ids", list_int64),
            ("candidate_order_hash", pa.string()),
            ("signal_type", pa.string()),
            ("dtype", pa.string()),
            ("shape", list_int64),
            ("temperature_applied", pa.float64()),
            ("values", list_float32),
            ("commit_id", pa.string()),
        ])

    @staticmethod
    def _to_row(record: SignalRecord) -> dict[str, Any]:
        return {
            "schema_version": record.schema_version,
            "namespace": record.key.namespace,
            "event_id": record.key.event_id,
            "task_id": record.key.task_id,
            "view_id": record.key.view_id,
            "teacher_version": record.key.teacher_version,
            "checkpoint_sha256": record.checkpoint_sha256,
            "event_time": record.event_time,
            "feature_cutoff": record.feature_cutoff,
            "label_available_time": record.label_available_time,
            "teacher_train_start": record.teacher_train_start,
            "teacher_train_end": record.teacher_train_end,
            "teacher_label_cutoff": record.teacher_label_cutoff,
            "history_hash": record.history_hash,
            "candidate_ids": list(record.candidate_ids),
            "candidate_order_hash": record.candidate_order_hash,
            "signal_type": record.signal_type,
            "dtype": record.dtype,
            "shape": list(record.shape),
            "temperature_applied": record.temperature_applied,
            "values": record.values.detach().cpu().tolist(),
            "commit_id": record.commit_id,
        }

    @staticmethod
    def _from_row(row: Mapping[str, Any]) -> SignalRecord:
        try:
            values = torch.tensor(row["values"], dtype=torch.float32)
            return SignalRecord(
                schema_version=row["schema_version"],
                key=SignalKey(
                    namespace=row["namespace"],
                    event_id=row["event_id"],
                    task_id=row["task_id"],
                    view_id=row["view_id"],
                    teacher_version=row["teacher_version"],
                ),
                checkpoint_sha256=row["checkpoint_sha256"],
                event_time=row["event_time"],
                feature_cutoff=row["feature_cutoff"],
                label_available_time=row["label_available_time"],
                teacher_train_start=row["teacher_train_start"],
                teacher_train_end=row["teacher_train_end"],
                teacher_label_cutoff=row["teacher_label_cutoff"],
                history_hash=row["history_hash"],
                candidate_ids=tuple(row["candidate_ids"]),
                candidate_order_hash=row["candidate_order_hash"],
                signal_type=row["signal_type"],
                dtype=row["dtype"],
                shape=tuple(row["shape"]),
                temperature_applied=row["temperature_applied"],
                values=values,
                commit_id=row["commit_id"],
            )
        except Exception as exc:
            raise SignalError(f"信号 Parquet 行无法转换为 SignalRecord：{exc}") from exc


class SignalStoreFactory:
    """按 signals.store 创建存储；不隐式降级为内存实现。"""

    @staticmethod
    def create(
        config: Mapping[str, Any],
        *,
        validator: SignalSchemaValidator | None = None,
    ) -> SignalStore:
        if not isinstance(config, Mapping):
            raise ConfigError("signals 配置必须是 Mapping")
        store = config.get("store")
        if store == "memory":
            return MemorySignalStore(validator=validator)
        if store == "parquet":
            output_dir = config.get("output_dir")
            if not isinstance(output_dir, (str, Path)) or not str(output_dir).strip():
                raise ConfigError("signals.output_dir 必须是 Parquet 存储目录")
            return ParquetSignalStore(output_dir, validator=validator)
        raise ConfigError(f"未知信号存储：{store!r}；支持 memory、parquet")
