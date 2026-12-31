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

"""模型注册、构造与后端准备。"""

from __future__ import annotations

from typing import Any
from collections.abc import Callable, Mapping

from torch import nn

from rec_distill.backends.base import Backend
from rec_distill.core.registry import Registry
from rec_distill.core.errors import ConfigError
from rec_distill.models.adapters.hstu.config import HSTUConfig
from rec_distill.models.adapters.hstu.adapter import build_hstu

ModelConfig = HSTUConfig | Mapping[str, Any]
ModelBuilder = Callable[[Any], nn.Module]


class ModelFactory:
    """按 model_type 创建模型，并交给后端完成设备迁移或 DDP 包装。"""

    def __init__(
        self,
        registry: Registry[nn.Module, Any] | None = None,
    ) -> None:
        self._registry = (
            registry
            if registry is not None
            else Registry[nn.Module, Any]("模型")
        )
        if registry is None:
            self.register("hstu", build_hstu)

    @property
    def names(self) -> tuple[str, ...]:
        return self._registry.names

    def register(
        self,
        name: str,
        builder: ModelBuilder,
        *,
        replace: bool = False,
    ) -> None:
        self._registry.register(name, builder, replace=replace)

    def create(
        self,
        config: ModelConfig,
        backend: Backend,
    ) -> nn.Module:
        """创建并准备模型；不初始化优化器，也不加载 checkpoint。"""
        model_type = self._get_model_type(config)
        model = self._registry.create(model_type, config)
        return backend.prepare_model(model, config)

    @staticmethod
    def _get_model_type(config: ModelConfig) -> str:
        if isinstance(config, HSTUConfig):
            return config.model_type
        if not isinstance(config, Mapping):
            raise ConfigError("模型配置必须是 HSTUConfig 或 Mapping")
        model_type = config.get("model_type")
        if not isinstance(model_type, str) or not model_type.strip():
            raise ConfigError("模型配置 type 必须是非空字符串")
        return model_type