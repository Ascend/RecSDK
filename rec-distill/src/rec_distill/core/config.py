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
import re
import copy
from typing import Any
from pathlib import Path
from dataclasses import dataclass
from collections.abc import Mapping

import yaml

from rec_distill.core.errors import CapabilityError, ConfigError
from rec_distill.core.hashing import canonical_json_bytes, sha256_bytes

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

SUPPORTED_COMPONENTS = {
    "models": frozenset({"hstu"}),
    "backends": frozenset({"cpu", "gpu", "npu"}),
    "signal_stores": frozenset({"memory", "parquet"}),
    "objectives": frozenset({
        "label_ce",
        "label_bce",
        "listwise_kl",
    }),
}


def _canonical_sha256(value: Any) -> str:
    try:
        payload = canonical_json_bytes(
            value,
            normalize=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError("配置必须为可序列化的 YAML/JSON 值") from exc
    return sha256_bytes(payload)


def _deep_merge(base: Any, override: Any) -> Any:
    if isinstance(base, Mapping) and isinstance(override, Mapping):
        merged = copy.deepcopy(dict(base))
        for key, value in override.items():
            if key in merged:
                merged[key] = _deep_merge(merged[key], value)
            else:
                merged[key] = copy.deepcopy(value)
        return merged
    return copy.deepcopy(override)


@dataclass(frozen=True)
class ResolvedConfig:
    """已展开配置及其内容摘要；模型公共参数已合并到各模型配置。"""

    data: dict[str, Any]
    config_sha256: str
    source_path: str | None

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.data)


class ConfigLoader:
    @staticmethod
    def load(path: str | Path) -> dict[str, Any]:
        source = Path(path)
        try:
            with source.open("r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle)
        except OSError as exc:
            raise ConfigError(f"无法读取配置文件：{source}") from exc
        except yaml.YAMLError as exc:
            raise ConfigError(f"YAML 解析失败：{source}") from exc

        if not isinstance(data, dict):
            raise ConfigError("recipe 顶层必须是 Mapping")
        return data


class ConfigResolver:
    def resolve(
        self,
        raw: Mapping[str, Any],
        *,
        source_path: str | Path | None = None,
    ) -> ResolvedConfig:
        if not isinstance(raw, Mapping):
            raise ConfigError("raw 必须是 Mapping")

        expanded = self._expand_model_common(copy.deepcopy(dict(raw)))
        expanded = self._expand_environment(expanded)

        source = Path(source_path).resolve() if source_path else None   # 路径标准化为绝对路径
        base_dir = source.parent if source else None
        expanded = self._resolve_paths(expanded, base_dir=base_dir) # 有 base_dir 时，将非 URL 的 _path/_dir 值解析为绝对路径
        self._assert_fully_resolved(expanded, path="config")

        return ResolvedConfig(
            data=expanded,
            config_sha256=_canonical_sha256(expanded),
            source_path=str(source) if source else None,
        )

    @staticmethod
    def _expand_model_common(raw: dict[str, Any]) -> dict[str, Any]:
        models = raw.get("models")
        if models is None:
            return raw
        if not isinstance(models, Mapping):
            raise ConfigError("models 必须是 Mapping")

        common = models.get("common", {})
        if not isinstance(common, Mapping):
            raise ConfigError("models.common 必须是 Mapping")

        resolved_models = {
            key: copy.deepcopy(value)
            for key, value in models.items()
            if key != "common"
        }

        if "teacher" in models:
            teacher = models["teacher"]
            if not isinstance(teacher, Mapping):
                raise ConfigError("models.teacher 必须是 Mapping")
            resolved_models["teacher"] = _deep_merge(common, teacher)

        if "students" in models:
            students = models["students"]
            if not isinstance(students, Mapping):
                raise ConfigError("models.students 必须是 Mapping")

            resolved_students: dict[str, Any] = {}
            for name, student in students.items():
                if not isinstance(student, Mapping):
                    raise ConfigError(
                        f"models.students.{name} 必须是 Mapping"
                    )
                resolved_students[name] = _deep_merge(common, student)
            resolved_models["students"] = resolved_students

        raw["models"] = resolved_models
        return raw

    def _expand_environment(self, node: Any) -> Any:
        if isinstance(node, Mapping):
            return {
                key: self._expand_environment(value)
                for key, value in node.items()
            }
        if isinstance(node, list):
            return [self._expand_environment(value) for value in node]
        if isinstance(node, tuple):
            return tuple(self._expand_environment(value) for value in node)
        if isinstance(node, str):
            missing = [
                name
                for name in _ENV_PATTERN.findall(node)
                if name not in os.environ
            ]
            if missing:
                raise ConfigError(f"缺少环境变量：{sorted(set(missing))}")
            return _ENV_PATTERN.sub(
                lambda match: os.environ[match.group(1)],
                node,
            )
        return node

    def _resolve_paths(self, node: Any, base_dir: Path | None) -> Any:
        if isinstance(node, Mapping):
            resolved: dict[str, Any] = {}
            for key, value in node.items():
                value = self._resolve_paths(value, base_dir)
                if (
                    base_dir is not None
                    and isinstance(value, str)
                    and key.endswith(("_path", "_dir"))
                    and "://" not in value
                ):
                    path = Path(value).expanduser() # 用户主目录缩写（如 ~ 或 ~username）替换为实际的用户主目录绝对路径
                    if not path.is_absolute():
                        path = base_dir / path
                    value = str(path.resolve())
                resolved[key] = value
            return resolved
        if isinstance(node, list):
            return [self._resolve_paths(value, base_dir) for value in node]
        if isinstance(node, tuple):
            return tuple(self._resolve_paths(value, base_dir) for value in node)
        return node

    def _assert_fully_resolved(self, node: Any, path: str) -> None:
        if isinstance(node, Mapping):
            for key, value in node.items():
                self._assert_fully_resolved(value, f"{path}.{key}")
        elif isinstance(node, (list, tuple)):
            for index, value in enumerate(node):
                self._assert_fully_resolved(value, f"{path}[{index}]")
        elif isinstance(node, str) and _ENV_PATTERN.search(node):
            raise ConfigError(f"{path} 仍存在未展开环境变量：{node!r}")


class ConfigValidator:
    """启动期结构及已知能力检查；详细模型参数由各自 ModelConfig 校验。"""

    _REQUIRED_SECTIONS = {"dataset", "models", "training", "signals", "backend"}    # yaml文件的顶层键名必须包含这些字段
    _KNOWN_SECTIONS = _REQUIRED_SECTIONS | {
        "run",
        "evaluation",
        "export",
    }

    def __init__(
        self,
        *,
        known_models: set[str] | None = None,
        known_backends: set[str] | None = None,
        known_stores: set[str] | None = None,
        known_objectives: set[str] | None = None,
    ) -> None:
        self.known_models = set(
            SUPPORTED_COMPONENTS["models"]
            if known_models is None
            else known_models
        )
        self.known_backends = set(
            SUPPORTED_COMPONENTS["backends"]
            if known_backends is None
            else known_backends
        )
        self.known_stores = set(
            SUPPORTED_COMPONENTS["signal_stores"]
            if known_stores is None
            else known_stores
        )
        self.known_objectives = set(
            SUPPORTED_COMPONENTS["objectives"]
            if known_objectives is None
            else known_objectives
        )

    def validate(self, config: ResolvedConfig) -> None:
        data = config.data
        missing = sorted(self._REQUIRED_SECTIONS - set(data))
        if missing:
            raise ConfigError(f"缺少配置顶层字段：{missing}")

        unknown = sorted(set(data) - self._KNOWN_SECTIONS)
        if unknown:
            raise ConfigError(f"未知配置顶层字段：{unknown}")

        for section in self._REQUIRED_SECTIONS:
            if not isinstance(data[section], Mapping):
                raise ConfigError(f"{section} 必须是 Mapping")

        self._validate_models(data["models"])
        self._validate_backend(data["backend"])
        self._validate_compute_dtype(data)
        self._validate_signals(data["signals"])
        self._validate_training(data["training"])

    def _validate_compute_dtype(self, data: Mapping[str, Any]) -> None:
        backend_dtype = data["backend"].get("compute_dtype")
        models = [("models.teacher", data["models"]["teacher"])]
        models.extend(
            (f"models.students.{name}", model)
            for name, model in data["models"]["students"].items()
        )
        for path, model in models:
            model_dtype = model.get("compute_dtype")
            if model_dtype is None or model_dtype == backend_dtype:
                continue
            raise ConfigError(
                f"{path}.compute_dtype={model_dtype!r} 与 "
                f"backend.compute_dtype={backend_dtype!r} 不一致"
            )

    def _validate_models(self, models: Mapping[str, Any]) -> None:
        teacher = models.get("teacher")
        students = models.get("students")
        if not isinstance(teacher, Mapping):
            raise ConfigError("models.teacher 必须是 Mapping")
        if not isinstance(students, Mapping) or not students:
            raise ConfigError("models.students 必须是非空 Mapping")

        self._validate_model("models.teacher", teacher)
        for name, model in students.items():
            self._validate_model(f"models.students.{name}", model)

    def _validate_model(self, path: str, model: Mapping[str, Any]) -> None:
        model_type = model.get("model_type")
        if not isinstance(model_type, str) or not model_type:
            raise ConfigError(f"{path}.model_type 必须是非空字符串")
        if model_type not in self.known_models:
            raise CapabilityError(
                f"{path} 未知模型 {model_type!r}；"
                f"支持：{sorted(self.known_models)}"
            )

    def _validate_backend(self, backend: Mapping[str, Any]) -> None:
        name = backend.get("name")
        if name not in self.known_backends:
            raise CapabilityError(
                f"未知后端 {name!r}；支持：{sorted(self.known_backends)}"
            )

    def _validate_signals(self, signals: Mapping[str, Any]) -> None:
        store = signals.get("store")
        if store not in self.known_stores:
            raise CapabilityError(
                f"未知信号存储 {store!r}；支持：{sorted(self.known_stores)}"
            )

    def _validate_training(self, training: Mapping[str, Any]) -> None:
        objectives = training.get("objectives")
        if not isinstance(objectives, list) or not objectives:
            raise ConfigError("training.objectives 必须是非空列表")
        for index, objective in enumerate(objectives):
            if not isinstance(objective, Mapping):
                raise ConfigError(f"objectives[{index}] 必须是 Mapping")
            name = objective.get("name")
            if name not in self.known_objectives:
                raise CapabilityError(
                    f"未知损失 {name!r}；支持：{sorted(self.known_objectives)}"
                )
            weight = objective.get("weight")
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise ConfigError(f"objectives[{index}].weight 必须是数值")
