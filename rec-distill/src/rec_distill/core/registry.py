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

"""通用名称注册表，不包含具体业务实现。"""

from __future__ import annotations

from typing import Generic, TypeVar
from collections.abc import Callable

from rec_distill.core.errors import CapabilityError

T = TypeVar("T")
ConfigT = TypeVar("ConfigT")


class Registry(Generic[T, ConfigT]):
    def __init__(self, capability: str) -> None:    # 说明注册表管理哪类能力，例如“模型”“后端”“损失”
        if not capability.strip():
            raise ValueError("capability 不能为空")
        self._capability = capability
        self._builders: dict[str, Callable[[ConfigT], T]] = {}

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._builders))

    def register(
        self,
        name: str,
        builder: Callable[[ConfigT], T],
        *,
        replace: bool = False,
    ) -> None:
        if not name.strip():
            raise ValueError("注册名称不能为空")
        if not callable(builder):
            raise TypeError("builder 必须可调用")
        if name in self._builders and not replace:
            raise CapabilityError(
                f"{self._capability} 已注册：{name!r}"
            )
        self._builders[name] = builder

    def create(self, name: str, config: ConfigT) -> T:
        try:
            builder = self._builders[name]
        except KeyError as exc:
            raise CapabilityError(
                f"未知{self._capability}：{name!r}；"
                f"已注册能力：{list(self.names)}"
            ) from exc
        return builder(config)


