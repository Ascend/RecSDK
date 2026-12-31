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

"""学生权重的不可变导出包、独立加载和输出一致性验证。"""

from __future__ import annotations

import os
import re
import json
import math
import shutil
import tempfile
from typing import Any
from pathlib import Path
from dataclasses import asdict, dataclass
from collections.abc import Callable, Mapping

import torch
from torch import Tensor

from rec_distill.backends.base import Backend
from rec_distill.core.types import HistoryBatch, ModelOutput
from rec_distill.core.errors import ConfigError, ContractError
from rec_distill.models.adapters.hstu.config import HSTUConfig
from rec_distill.models.adapters.hstu.adapter import HSTUAdapter, build_hstu
from rec_distill.core.hashing import (
    canonical_json_bytes,
    compute_file_sha256,
    sha256_bytes,
)

STUDENT_EXPORT_FORMAT_VERSION = "student_export_v1"
_MANIFEST_NAME = "manifest.json"
_WEIGHTS_NAME = "student.pt"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_MANIFEST_FIELDS = {
    "format_version",
    "model_type",
    "model_config",
    "model_config_sha256",
    "weights_file",
    "weights_sha256",
    "metadata",
}
ModelBuilder = Callable[[HSTUConfig], HSTUAdapter]


@dataclass(frozen=True)
class StudentExportInfo:
    export_dir: str
    manifest_path: str
    weights_path: str
    model_config_sha256: str
    weights_sha256: str


@dataclass(frozen=True)
class StudentExportValidationResult:
    export_dir: str
    passed: bool
    message: str
    logits_shape: tuple[int, ...]
    max_abs_diff: float | None
    compared_outputs: tuple[str, ...]


def _canonical_json(value: Any) -> bytes:
    try:
        return canonical_json_bytes(value, normalize=False)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"学生导出配置和 metadata 必须是合法 JSON：{exc}") from exc


def _cpu_state_dict(model: HSTUAdapter) -> dict[str, Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }


def _write_torch_file(path: Path, value: Mapping[str, Tensor]) -> None:
    with path.open("wb") as handle:
        torch.save(dict(value), handle)
        handle.flush()
        os.fsync(handle.fileno())


def _write_manifest(path: Path, payload: Mapping[str, Any]) -> None:
    manifest_bytes = json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ).encode("utf-8") + b"\n"
    with path.open("wb") as handle:
        handle.write(manifest_bytes)
        handle.flush()
        os.fsync(handle.fileno())


def _read_package(
    export_dir: str | Path,
) -> tuple[HSTUConfig, dict[str, Tensor], dict[str, Any]]:
    root = Path(export_dir).expanduser().resolve()
    manifest_path = root / _MANIFEST_NAME
    weights_path = root / _WEIGHTS_NAME
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError(f"无法读取学生导出 manifest：{manifest_path}，原因={exc}") from exc
    if not isinstance(manifest, dict) or set(manifest) != _MANIFEST_FIELDS:
        raise ContractError("学生导出 manifest 字段不完整或包含未知字段")
    if manifest["format_version"] != STUDENT_EXPORT_FORMAT_VERSION:
        raise ContractError("学生导出 format_version 不受支持")
    if manifest["model_type"] != "hstu" or manifest["weights_file"] != _WEIGHTS_NAME:
        raise ContractError("学生导出包必须包含 HSTU 和 student.pt")
    if not isinstance(manifest["model_config"], Mapping):
        raise ContractError("学生导出 model_config 必须是 Mapping")

    config_sha256 = sha256_bytes(_canonical_json(manifest["model_config"]))
    if config_sha256 != manifest["model_config_sha256"]:
        raise ContractError("学生导出 model_config_sha256 校验失败")
    weights_sha256 = manifest["weights_sha256"]
    if not isinstance(weights_sha256, str) or not _SHA256.fullmatch(weights_sha256):
        raise ContractError("学生导出 weights_sha256 非法")
    try:
        actual_sha256 = compute_file_sha256(weights_path)
    except OSError as exc:
        raise ContractError(f"无法读取学生导出权重：{weights_path}，原因={exc}") from exc
    if actual_sha256 != weights_sha256:
        raise ContractError("学生导出权重 SHA256 校验失败")

    try:
        config = HSTUConfig.from_recipe(manifest["model_config"])
    except (ConfigError, TypeError, ValueError) as exc:
        raise ContractError(f"学生导出模型结构非法：{exc}") from exc
    if config.role != "student":
        raise ContractError("学生导出包中的 model_config.role 必须是 student")
    try:
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ContractError(f"学生导出权重无法反序列化：{exc}") from exc
    if (
        not isinstance(state_dict, dict)
        or any(not isinstance(name, str) for name in state_dict)
        or any(not isinstance(value, Tensor) for value in state_dict.values())
    ):
        raise ContractError("student.pt 必须是 dict[str, Tensor] 学生 state_dict")
    return config, state_dict, manifest


def load_student_export(
    export_dir: str | Path,
    *,
    model_builder: ModelBuilder | None = None,
) -> HSTUAdapter:
    """只根据导出目录构造新学生；不读取教师、optimizer、训练状态或信号。"""
    config, state_dict, _ = _read_package(export_dir)
    builder = model_builder or build_hstu
    model = builder(config)
    if not isinstance(model, HSTUAdapter) or model.config.role != "student":
        raise ContractError("model_builder 必须返回 role=student 的 HSTUAdapter")
    try:
        model.load_state_dict(state_dict, strict=True)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ContractError(f"学生导出权重与模型结构不一致：{exc}") from exc
    model.eval()
    return model


class StudentExporter:
    """将训练后的 HSTUAdapter 发布为不可覆盖的独立学生目录。"""

    def __init__(self, *, model: HSTUAdapter) -> None:
        if not isinstance(model, HSTUAdapter) or model.config.role != "student":
            raise ConfigError("StudentExporter 要求 role=student 的 HSTUAdapter")
        self.model = model

    def export(
        self,
        output_dir: str | Path,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> StudentExportInfo:
        output = Path(output_dir).expanduser().resolve()
        if output.exists():
            raise FileExistsError(f"学生导出目录不可覆盖：{output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        model_config = asdict(self.model.config)
        config_sha256 = sha256_bytes(_canonical_json(model_config))
        export_metadata = dict(metadata or {})
        # 在创建临时目录前验证 metadata，避免留下无效产物。
        _canonical_json(export_metadata)
        temporary = Path(tempfile.mkdtemp(
            prefix=f".{output.name}.",
            dir=output.parent,
        ))
        try:
            weights_path = temporary / _WEIGHTS_NAME
            _write_torch_file(weights_path, _cpu_state_dict(self.model))
            weights_sha256 = compute_file_sha256(weights_path)
            manifest = {
                "format_version": STUDENT_EXPORT_FORMAT_VERSION,
                "model_type": "hstu",
                "model_config": model_config,
                "model_config_sha256": config_sha256,
                "weights_file": _WEIGHTS_NAME,
                "weights_sha256": weights_sha256,
                "metadata": export_metadata,
            }
            _write_manifest(temporary / _MANIFEST_NAME, manifest)
            os.replace(temporary, output)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

        return StudentExportInfo(
            export_dir=str(output),
            manifest_path=str(output / _MANIFEST_NAME),
            weights_path=str(output / _WEIGHTS_NAME),
            model_config_sha256=config_sha256,
            weights_sha256=weights_sha256,
        )


class ExportValidator:
    """从导出包新建学生，并与参考学生在相同后端、相同输入下比较输出。"""

    def __init__(
        self,
        *,
        backend: Backend,
        model_builder: ModelBuilder | None = None,
    ) -> None:
        if not isinstance(backend, Backend):
            raise ConfigError("ExportValidator.backend 必须是 Backend")
        self.backend = backend
        self.model_builder = model_builder

    def validate_isolated(
        self,
        *,
        export_dir: str | Path,
        reference_model: HSTUAdapter,
        history: HistoryBatch,
        candidate_ids: Tensor,
        rtol: float = 1e-5,
        atol: float = 1e-6,
    ) -> StudentExportValidationResult:
        if not isinstance(reference_model, HSTUAdapter) or reference_model.config.role != "student":
            raise ConfigError("ExportValidator.reference_model 必须是学生 HSTUAdapter")
        if not isinstance(history, HistoryBatch) or not isinstance(candidate_ids, Tensor):
            raise ContractError("验证输入必须是 HistoryBatch 和 candidate_ids Tensor")
        for name, value in (("rtol", rtol), ("atol", atol)):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or value < 0.0
            ):
                raise ConfigError(f"ExportValidator.{name} 必须是有限非负数")

        resolved_export_dir = str(Path(export_dir).expanduser().resolve())
        try:
            # 独立加载路径只使用导出目录；reference_model 不参与权重恢复。
            loaded = load_student_export(
                export_dir,
                model_builder=self.model_builder,
            )
            if loaded.config != reference_model.config:
                raise ContractError("导出学生与参考学生的 HSTUConfig 不一致")
            prepared_loaded = self.backend.prepare_model(loaded)
            moved_history = self.backend.to_device(history)
            moved_candidates = self.backend.to_device(candidate_ids)
            training_modes = {
                module: module.training for module in reference_model.modules()
            }
            reference_model.eval()
            prepared_loaded.eval()
            try:
                with torch.no_grad(), self.backend.autocast():
                    expected = reference_model(moved_history, moved_candidates)
                    actual = prepared_loaded(moved_history, moved_candidates)
            finally:
                for module, training in training_modes.items():
                    module.training = training

            compared_outputs = _assert_outputs_close(
                expected,
                actual,
                rtol=float(rtol),
                atol=float(atol),
            )
            max_abs_diff = (
                (expected.candidate_logits.float() - actual.candidate_logits.float())
                .abs()
                .max()
                .item()
            )
        except ContractError as exc:
            return StudentExportValidationResult(
                export_dir=resolved_export_dir,
                passed=False,
                message=str(exc),
                logits_shape=(),
                max_abs_diff=None,
                compared_outputs=(),
            )

        return StudentExportValidationResult(
            export_dir=resolved_export_dir,
            passed=True,
            message="学生独立加载与输出一致性校验通过",
            logits_shape=tuple(actual.candidate_logits.shape),
            max_abs_diff=float(max_abs_diff),
            compared_outputs=compared_outputs,
        )


def _assert_outputs_close(
    expected: ModelOutput,
    actual: ModelOutput,
    *,
    rtol: float,
    atol: float,
) -> int:
    if not isinstance(expected, ModelOutput) or not isinstance(actual, ModelOutput):
        raise ContractError("学生验证前向必须返回 ModelOutput")
    try:
        torch.testing.assert_close(
            actual.candidate_logits,
            expected.candidate_logits,
            rtol=rtol,
            atol=atol,
        )
        compared_outputs = ["candidate_logits"]
        if (expected.history_vector is None) != (actual.history_vector is None):
            raise ContractError("导出学生与参考学生的 user_vector 存在性不一致")
        if expected.history_vector is not None and actual.history_vector is not None:
            torch.testing.assert_close(
                actual.history_vector,
                expected.history_vector,
                rtol=rtol,
                atol=atol,
            )
            compared_outputs.append("history_vector")
        if set(actual.extras) != set(expected.extras):
            raise ContractError("导出学生与参考学生的 extras 键不一致")
        for name in expected.extras:
            torch.testing.assert_close(
                actual.extras[name],
                expected.extras[name],
                rtol=rtol,
                atol=atol,
            )
            compared_outputs.append(f"extras.{name}")
        return tuple(compared_outputs)
    except AssertionError as exc:
        raise ContractError(f"独立加载后的学生输出与原模型不一致：{exc}") from exc
