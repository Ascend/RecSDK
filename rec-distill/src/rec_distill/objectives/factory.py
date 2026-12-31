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

"""训练目标注册与配置驱动构造。"""

from __future__ import annotations

from typing import Any
from collections.abc import Callable, Mapping

from rec_distill.core.registry import Registry
from rec_distill.core.errors import ConfigError
from rec_distill.core.interfaces import Objective
from rec_distill.objectives.label_ce import LabelCELoss
from rec_distill.objectives.label_bce import LabelBCELoss
from rec_distill.objectives.listwise_kl import ListwiseKLLoss

ObjectiveConfig = Mapping[str, Any]
ObjectiveBuilder = Callable[[ObjectiveConfig], Objective]


def _build_label_ce(config: ObjectiveConfig) -> Objective:
    del config
    return LabelCELoss()


def _build_label_bce(config: ObjectiveConfig) -> Objective:
    del config
    return LabelBCELoss()


def _build_listwise_kl(config: ObjectiveConfig) -> Objective:
    if "temperature" not in config:
        raise ConfigError("listwise_kl 缺少必填字段 temperature")
    return ListwiseKLLoss(temperature=config["temperature"])


class ObjectiveFactory:
    """按 name 创建 Objective；新损失通过 register() 扩展。

    工厂只负责配置到实例的转换，不处理 weight、多损失组合或训练流程。
    注入自定义 Registry 时，内置损失不会自动注册，与模型和后端工厂一致。
    """

    def __init__(
        self,
        registry: Registry[Objective, ObjectiveConfig] | None = None,
    ) -> None:
        self._registry = registry or Registry[Objective, ObjectiveConfig]("损失")
        if registry is None:
            self.register("label_ce", _build_label_ce)
            self.register("label_bce", _build_label_bce)
            self.register("listwise_kl", _build_listwise_kl)

    @property
    def names(self) -> tuple[str, ...]:
        return self._registry.names

    def register(
        self,
        name: str,
        builder: ObjectiveBuilder,
        *,
        replace: bool = False,
    ) -> None:
        self._registry.register(name, builder, replace=replace)

    def create(self, config: ObjectiveConfig) -> Objective:
        if not isinstance(config, Mapping):
            raise ConfigError("损失配置必须是 Mapping")
        name = config.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ConfigError("损失配置 name 必须是非空字符串")
        return self._registry.create(name, config)