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

"""教师 checkpoint 的原子保存、摘要登记与完整性校验。"""

from __future__ import annotations

import os
import json
import math
from pathlib import Path
from typing import Any, Literal
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields

import torch
from torch import Tensor, nn

from rec_distill.core.errors import ContractError
from rec_distill.core.hashing import compute_file_sha256

CheckpointKind = Literal["last", "best", "frozen"]
CHECKPOINT_FORMAT_VERSION = "teacher_checkpoint_v1"


@dataclass(frozen=True)
class TeacherCheckpoint:
    """一个已落盘教师 checkpoint 的外部摘要；SHA 不写入被摘要文件自身。"""

    path: str
    sha256: str
    kind: CheckpointKind
    teacher_version: str
    epoch: int
    global_step: int
    validation_loss: float | None
    train_start: int
    train_end: int
    label_cutoff: int
    code_version: str
    config_sha256: str
    full_item_pool_sha256: str

    def __post_init__(self) -> None:
        for name in (
            "path",
            "teacher_version",
            "code_version",
            "config_sha256",
            "full_item_pool_sha256",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ContractError(f"TeacherCheckpoint.{name} 不能为空")
        if self.kind not in {"last", "best", "frozen"}:
            raise ContractError(f"未知教师 checkpoint 类型：{self.kind!r}")
        if self.epoch < 0 or self.global_step < 0:
            raise ContractError("checkpoint epoch/global_step 不能为负数")
        if self.validation_loss is not None and not math.isfinite(
            self.validation_loss
        ):
            raise ContractError("checkpoint validation_loss 必须是有限数或 None")
        for name in ("sha256", "config_sha256", "full_item_pool_sha256"):
            value = getattr(self, name)
            if len(value) != 64 or any(
                char not in "0123456789abcdef" for char in value
            ):
                raise ContractError(f"{name} 必须是 64 位小写 SHA256")


class TeacherCheckpointStore:
    """保存某一教师版本的 last、best 和不可覆盖 frozen 产物。"""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        teacher_version: str,
        train_start: int,
        train_end: int,
        label_cutoff: int,
        code_version: str,
        config_sha256: str,
        full_item_pool_sha256: str,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir).expanduser().resolve()
        self.teacher_version = teacher_version
        self.train_start = train_start
        self.train_end = train_end
        self.label_cutoff = label_cutoff
        self.code_version = code_version
        self.config_sha256 = config_sha256
        self.full_item_pool_sha256 = full_item_pool_sha256
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, kind: CheckpointKind) -> Path:
        if kind not in {"last", "best", "frozen"}:
            raise ContractError(f"未知教师 checkpoint 类型：{kind!r}")
        return self.checkpoint_dir / f"{kind}.pt"

    def exists(self, kind: CheckpointKind) -> bool:
        path = self.path_for(kind)
        return path.exists() or self._manifest_path(path).exists()

    def save_training(
        self,
        kind: Literal["last", "best"],
        *,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        model_config: Mapping[str, Any],
        training_config: Mapping[str, Any],
        epoch: int,
        global_step: int,
        validation_loss: float,
    ) -> TeacherCheckpoint:
        if kind not in {"last", "best"}:
            raise ContractError("训练 checkpoint 仅支持 last 或 best")
        path = self.path_for(kind)
        payload = {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "kind": kind,
            **self._identity_metadata(),
            "epoch": epoch,
            "global_step": global_step,
            "validation_loss": validation_loss,
            "model_config": dict(model_config),
            "training_config": dict(training_config),
            "model_state_dict": _to_cpu(model.state_dict()),
            "optimizer_state_dict": _to_cpu(optimizer.state_dict()),
        }
        return self._commit(path, payload, immutable=False)

    def save_frozen(
        self,
        *,
        model: nn.Module,
        model_config: Mapping[str, Any],
        source: TeacherCheckpoint,
    ) -> TeacherCheckpoint:
        path = self.path_for("frozen")
        payload = {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "kind": "frozen",
            **self._identity_metadata(),
            "epoch": source.epoch,
            "global_step": source.global_step,
            "validation_loss": source.validation_loss,
            "model_config": dict(model_config),
            "model_state_dict": _to_cpu(model.state_dict()),
            "source_checkpoint_sha256": source.sha256,
        }
        return self._commit(path, payload, immutable=True)

    def load_payload(
        self,
        checkpoint: TeacherCheckpoint,
    ) -> dict[str, Any]:
        """加载前重新校验实际文件 SHA，并检查格式和教师身份。"""
        path = Path(checkpoint.path)
        if not path.is_file():
            raise FileNotFoundError(f"教师 checkpoint 不存在：{path}")
        actual_sha256 = compute_file_sha256(path)
        if actual_sha256 != checkpoint.sha256:
            raise ContractError(
                "教师 checkpoint SHA256 不一致："
                f"manifest={checkpoint.sha256}，actual={actual_sha256}"
            )
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            raise ContractError("教师 checkpoint 顶层必须是 dict")
        if payload.get("format_version") != CHECKPOINT_FORMAT_VERSION:
            raise ContractError("教师 checkpoint format_version 不受支持")
        if payload.get("kind") != checkpoint.kind:
            raise ContractError("教师 checkpoint 类型与 manifest 不一致")
        for name in (
            "teacher_version",
            "train_start",
            "train_end",
            "label_cutoff",
            "code_version",
            "config_sha256",
            "full_item_pool_sha256",
        ):
            if payload.get(name) != getattr(self, name):
                raise ContractError(f"教师 checkpoint 的 {name} 不匹配")
        return payload

    def read_info(self, kind: CheckpointKind) -> TeacherCheckpoint:
        path = self.path_for(kind)
        manifest_path = self._manifest_path(path)
        with manifest_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ContractError("教师 checkpoint manifest 必须是 JSON object")
        expected_fields = {field.name for field in fields(TeacherCheckpoint)}
        if set(data) != expected_fields:
            raise ContractError("教师 checkpoint manifest 字段不完整或包含未知字段")
        data["path"] = str(path)
        try:
            return TeacherCheckpoint(**data)
        except TypeError as exc:
            raise ContractError(f"教师 checkpoint manifest 字段值不合法：{exc}") from exc

    def _commit(
        self,
        path: Path,
        payload: dict[str, Any],
        *,
        immutable: bool,
    ) -> TeacherCheckpoint:
        if immutable and (path.exists() or self._manifest_path(path).exists()):
            raise FileExistsError(f"冻结教师版本不可覆盖：{path}")

        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            with temporary.open("wb") as handle:
                torch.save(dict(payload), handle)
                handle.flush()
                os.fsync(handle.fileno())
            info = TeacherCheckpoint(
                path=str(path),
                sha256=compute_file_sha256(temporary),
                kind=payload["kind"],
                teacher_version=self.teacher_version,
                epoch=payload["epoch"],
                global_step=payload["global_step"],
                validation_loss=payload["validation_loss"],
                train_start=self.train_start,
                train_end=self.train_end,
                label_cutoff=self.label_cutoff,
                code_version=self.code_version,
                config_sha256=self.config_sha256,
                full_item_pool_sha256=self.full_item_pool_sha256,
            )
            os.replace(temporary, path)
            _atomic_write_text(
                self._manifest_path(path),
                json.dumps(
                    asdict(info),
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
            )
            return info
        finally:
            temporary.unlink(missing_ok=True)

    def _identity_metadata(self) -> dict[str, Any]:
        return {
            "teacher_version": self.teacher_version,
            "train_start": self.train_start,
            "train_end": self.train_end,
            "label_cutoff": self.label_cutoff,
            "code_version": self.code_version,
            "config_sha256": self.config_sha256,
            "full_item_pool_sha256": self.full_item_pool_sha256,
        }

    @staticmethod
    def _manifest_path(path: Path) -> Path:
        return path.with_name(path.name + ".json")


def _to_cpu(value: Any) -> Any:
    if isinstance(value, Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return type(value)((key, _to_cpu(item)) for key, item in value.items())
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return type(value)(_to_cpu(item) for item in value)
    return value


def _atomic_write_text(path: Path, content: str) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
