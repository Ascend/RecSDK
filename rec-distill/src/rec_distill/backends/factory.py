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

"""后端注册与显式初始化工厂。"""

from __future__ import annotations

from typing import Any
from collections.abc import Callable

from rec_distill.core.registry import Registry
from rec_distill.backends.cpu import CPUBackend
from rec_distill.backends.gpu import GPUBackend
from rec_distill.backends.npu import NPUBackend
from rec_distill.backends.base import Backend, BackendConfig

# 可调用对象（callable），它接受一个 BackendConfig 类型的参数，并返回一个 Backend 类型的对象
BackendBuilder = Callable[[BackendConfig], Backend]


class BackendFactory:
    """按名称创建后端；创建失败时不自动降级到 CPU。"""

    def __init__(
        self,
        registry: Registry[Backend, BackendConfig] | None = None,
    ) -> None:
        self._registry = registry or Registry[Backend, BackendConfig]("后端")
        if registry is None:
            self.register("cpu", CPUBackend)    # 实例方法
            self.register("gpu", GPUBackend)
            self.register("npu", NPUBackend)

    @property
    def names(self) -> tuple[str, ...]:
        return self._registry.names

    def register(
        self,
        name: str,
        builder: BackendBuilder,
        *,
        replace: bool = False,
    ) -> None:
        self._registry.register(name, builder, replace=replace)

    def create(
        self,
        config: BackendConfig | dict[str, Any],
    ) -> Backend:
        if not isinstance(config, BackendConfig):
            config = BackendConfig.from_recipe(config)
        backend = self._registry.create(config.name, config)
        backend.initialize()
        return backend
