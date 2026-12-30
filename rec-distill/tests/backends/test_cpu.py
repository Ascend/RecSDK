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

"""rec_distill.backends.cpu 的最小粒度单元测试。"""

from unittest.mock import Mock

import torch
import pytest

from rec_distill.backends import cpu
from rec_distill.backends.base import BackendConfig
from rec_distill.core.errors import ConfigError, ContractError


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
    return BackendConfig(**parameters)


def make_initialized_backend():
    backend = cpu.CPUBackend(make_config())
    backend._initialized = True
    backend._device = torch.device("cpu")
    return backend


def test_cpu_backend_accepts_only_valid_cpu_config():
    backend = cpu.CPUBackend(make_config())

    assert backend.config.name == "cpu"
    assert backend.config.compute_dtype == "float32"


@pytest.mark.parametrize(
    ("overrides", "expected_message"),
    [
        pytest.param({"name": "gpu"}, "CPUBackend 要求 backend.name=cpu", id="name"),
        pytest.param({"device_index": 1}, "CPU 后端不使用 device_index", id="index"),
        pytest.param(
            {"compute_dtype": "float16"},
            "CPUBackend 仅支持 compute_dtype=float32",
            id="dtype",
        ),
    ],
)
def test_cpu_backend_rejects_invalid_config(overrides, expected_message):
    with pytest.raises(ConfigError, match=expected_message):
        cpu.CPUBackend(make_config(**overrides))


def test_initialize_binds_cpu_device_and_compute_mode(monkeypatch):
    deterministic = Mock()
    monkeypatch.setattr(torch, "use_deterministic_algorithms", deterministic)
    backend = cpu.CPUBackend(make_config())

    backend.initialize()

    assert backend.device == torch.device("cpu")
    deterministic.assert_called_once_with(True)


@pytest.mark.parametrize(
    "method_name",
    ["autocast", "synchronize", "max_memory_allocated"],
)
def test_runtime_methods_require_initialization(method_name):
    backend = cpu.CPUBackend(make_config())

    with pytest.raises(ContractError, match="cpu 后端尚未初始化"):
        getattr(backend, method_name)()


def test_autocast_is_always_null_context_on_cpu():
    backend = make_initialized_backend()

    with backend.autocast() as context:
        assert context is None


def test_synchronize_is_initialized_no_op():
    backend = make_initialized_backend()

    assert backend.synchronize() is None


def test_max_memory_allocated_is_not_reported_on_cpu():
    backend = make_initialized_backend()

    assert backend.max_memory_allocated() is None
