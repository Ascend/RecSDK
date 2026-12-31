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

"""rec_distill.core.registry 的最小粒度单元测试。"""

import pytest

from rec_distill.core.registry import Registry
from rec_distill.core.errors import CapabilityError


@pytest.mark.parametrize("capability", ["模型", " backend "])
def test_registry_initializes_with_non_empty_capability(capability):
    registry = Registry(capability)

    assert registry.names == ()


@pytest.mark.parametrize("capability", ["", "   "])
def test_registry_rejects_blank_capability(capability):
    with pytest.raises(ValueError, match="capability 不能为空"):
        Registry(capability)


def test_register_stores_builder_and_names_are_sorted():
    registry = Registry("后端")

    registry.register("npu", lambda config: ("npu", config))
    registry.register("cpu", lambda config: ("cpu", config))

    assert registry.names == ("cpu", "npu")


@pytest.mark.parametrize("name", ["", "   "])
def test_register_rejects_blank_name(name):
    registry = Registry("后端")

    with pytest.raises(ValueError, match="注册名称不能为空"):
        registry.register(name, lambda config: config)


@pytest.mark.parametrize("builder", [None, "builder", 1])
def test_register_rejects_non_callable_builder(builder):
    registry = Registry("后端")

    with pytest.raises(TypeError, match="builder 必须可调用"):
        registry.register("cpu", builder)


def test_register_rejects_duplicate_name_by_default():
    registry = Registry("后端")
    registry.register("cpu", lambda config: config)

    with pytest.raises(CapabilityError, match="后端 已注册：'cpu'"):
        registry.register("cpu", lambda config: None)


def test_register_replaces_existing_builder_when_requested():
    registry = Registry("后端")
    registry.register("cpu", lambda config: "old")
    registry.register("cpu", lambda config: "new", replace=True)

    assert registry.create("cpu", {}) == "new"


def test_create_passes_original_config_to_selected_builder():
    registry = Registry("后端")
    received = []

    def build(config):
        received.append(config)
        return {"built": True}

    registry.register("cpu", build)
    config = {"name": "cpu"}

    result = registry.create("cpu", config)

    assert result == {"built": True}
    assert received == [config]
    assert received[0] is config


def test_create_rejects_unknown_name_and_lists_registered_names():
    registry = Registry("后端")
    registry.register("npu", lambda config: config)
    registry.register("cpu", lambda config: config)

    with pytest.raises(CapabilityError) as exc_info:
        registry.create("gpu", {})

    assert str(exc_info.value) == "未知后端：'gpu'；已注册能力：['cpu', 'npu']"
