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

"""rec_distill.backends.factory 的最小粒度单元测试。"""

from unittest.mock import Mock

import pytest

from rec_distill.backends import factory
from rec_distill.backends.base import BackendConfig


def make_config(**overrides):
    parameters = {
        "name": "cpu",
        "device_index": 0,
        "compute_dtype": "float32",
        "loss_dtype": "float32",
        "deterministic": True,
        "allow_tf32_or_hf32": False,
        "distributed": False,
        "distributed_backend": None,
        "distributed_init_method": "env://",
    }
    parameters.update(overrides)
    return parameters


def test_default_factory_registers_cpu_gpu_and_npu():
    backend_factory = factory.BackendFactory()

    assert backend_factory.names == ("cpu", "gpu", "npu")


def test_custom_registry_disables_default_registrations():
    registry = factory.Registry("自定义后端")

    backend_factory = factory.BackendFactory(registry)

    assert backend_factory.names == ()


def test_register_delegates_to_registry():
    registry = factory.Registry("自定义后端")
    backend_factory = factory.BackendFactory(registry)
    builder = Mock()

    backend_factory.register("custom", builder)

    assert backend_factory.names == ("custom",)
    assert registry.create("custom", {"value": 1}) is builder.return_value


def test_register_supports_explicit_replacement():
    registry = factory.Registry("自定义后端")
    backend_factory = factory.BackendFactory(registry)
    backend_factory.register("custom", lambda config: "old")

    backend_factory.register("custom", lambda config: "new", replace=True)

    assert registry.create("custom", {}) == "new"


@pytest.mark.parametrize("use_recipe", [True, False])
def test_create_builds_from_typed_config_and_initializes_backend(use_recipe):
    registry = factory.Registry("自定义后端")
    backend_factory = factory.BackendFactory(registry)
    backend = Mock()
    builder = Mock(return_value=backend)
    backend_factory.register("cpu", builder)
    config = make_config()

    result = backend_factory.create(config if use_recipe else BackendConfig(**config))

    assert result is backend
    builder.assert_called_once()
    passed_config = builder.call_args.args[0]
    assert isinstance(passed_config, BackendConfig)
    assert passed_config.name == "cpu"
    backend.initialize.assert_called_once_with()


def test_create_propagates_initialize_failure_without_cpu_fallback():
    registry = factory.Registry("自定义后端")
    backend_factory = factory.BackendFactory(registry)
    cpu_builder = Mock()
    gpu_backend = Mock()
    gpu_backend.initialize.side_effect = RuntimeError("GPU unavailable")
    gpu_builder = Mock(return_value=gpu_backend)
    backend_factory.register("cpu", cpu_builder)
    backend_factory.register("gpu", gpu_builder)

    with pytest.raises(RuntimeError, match="GPU unavailable"):
        backend_factory.create(make_config(name="gpu"))

    gpu_builder.assert_called_once()
    cpu_builder.assert_not_called()
    gpu_backend.initialize.assert_called_once_with()
