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

"""rec_distill.objectives.factory 的最小粒度单元测试。"""

from __future__ import annotations

import pytest

from rec_distill.core.registry import Registry
from rec_distill.objectives.label_ce import LabelCELoss
from rec_distill.objectives.label_bce import LabelBCELoss
from rec_distill.objectives.factory import ObjectiveFactory
from rec_distill.objectives.listwise_kl import ListwiseKLLoss
from rec_distill.core.errors import CapabilityError, ConfigError


def test_default_factory_registers_exact_builtin_names():
    factory = ObjectiveFactory()

    assert factory.names == ("label_bce", "label_ce", "listwise_kl")


@pytest.mark.parametrize(
    ("config", "expected_type", "expected_temperature"),
    [
        pytest.param({"name": "label_ce"}, LabelCELoss, None, id="label-ce"),
        pytest.param({"name": "label_bce"}, LabelBCELoss, None, id="label-bce"),
        pytest.param(
            {"name": "listwise_kl", "temperature": 2.0},
            ListwiseKLLoss,
            2.0,
            id="listwise-explicit-temperature",
        ),
        pytest.param(
            {"name": "listwise_kl", "temperature": 3.5},
            ListwiseKLLoss,
            3.5,
            id="listwise-custom-temperature",
        ),
    ],
)
def test_create_builds_builtin_objective_from_config(
    config,
    expected_type,
    expected_temperature,
):
    objective = ObjectiveFactory().create(config)

    assert isinstance(objective, expected_type)
    if expected_temperature is not None:
        assert objective.temperature == expected_temperature


@pytest.mark.parametrize("config", [None, [], "label_ce", 1])
def test_create_rejects_non_mapping_config(config):
    with pytest.raises(ConfigError) as exc_info:
        ObjectiveFactory().create(config)

    assert str(exc_info.value) == "损失配置必须是 Mapping"


@pytest.mark.parametrize(
    "config",
    [
        pytest.param({}, id="missing-name"),
        pytest.param({"name": ""}, id="empty-name"),
        pytest.param({"name": "   "}, id="blank-name"),
        pytest.param({"name": None}, id="none-name"),
        pytest.param({"name": 1}, id="non-string-name"),
    ],
)
def test_create_rejects_missing_or_invalid_name(config):
    with pytest.raises(ConfigError) as exc_info:
        ObjectiveFactory().create(config)

    assert str(exc_info.value) == "损失配置 name 必须是非空字符串"


def test_create_rejects_unknown_name_and_lists_available_objectives():
    with pytest.raises(CapabilityError) as exc_info:
        ObjectiveFactory().create({"name": "unknown"})

    message = str(exc_info.value)
    assert "未知损失：'unknown'" in message
    assert "['label_bce', 'label_ce', 'listwise_kl']" in message


def test_injected_registry_does_not_receive_builtin_registrations():
    registry = Registry("自定义损失")

    factory = ObjectiveFactory(registry=registry)

    assert factory.names == ()
    with pytest.raises(CapabilityError):
        factory.create({"name": "label_ce"})


def test_register_delegates_builder_and_create_passes_original_config():
    registry = Registry("自定义损失")
    factory = ObjectiveFactory(registry=registry)
    received = []
    objective = LabelCELoss()

    def build(config):
        received.append(config)
        return objective

    factory.register("custom", build)
    config = {"name": "custom", "weight": 2.0}
    result = factory.create(config)

    assert result is objective
    assert received == [config]
    assert received[0] is config


def test_register_supports_replacing_custom_builder():
    registry = Registry("自定义损失")
    factory = ObjectiveFactory(registry=registry)
    first = LabelCELoss()
    second = LabelBCELoss()
    factory.register("custom", lambda config: first)

    with pytest.raises(CapabilityError):
        factory.register("custom", lambda config: second)

    factory.register("custom", lambda config: second, replace=True)

    assert factory.create({"name": "custom"}) is second


@pytest.mark.parametrize(
    "config",
    [
        pytest.param({"name": "listwise_kl"}, id="only-name"),
        pytest.param(
            {"name": "listwise_kl", "weight": 1.0},
            id="other-fields-without-temperature",
        ),
    ],
)
def test_create_rejects_listwise_kl_missing_temperature(config):
    with pytest.raises(ConfigError) as exc_info:
        ObjectiveFactory().create(config)

    assert str(exc_info.value) == "listwise_kl 缺少必填字段 temperature"
