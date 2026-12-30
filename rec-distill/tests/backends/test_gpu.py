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

"""rec_distill.backends.gpu 的最小粒度单元测试。"""

from unittest.mock import Mock

import torch
import pytest

from rec_distill.backends import gpu
from rec_distill.backends.base import BackendConfig
from rec_distill.core.errors import BackendUnavailableError, ConfigError, ContractError


def make_config(**overrides):
    parameters = {
        "name": "gpu",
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


def make_initialized_backend(**overrides):
    backend = gpu.GPUBackend(make_config(**overrides))
    backend._initialized = True
    backend._device = torch.device("cuda", 0)
    return backend


def test_gpu_backend_rejects_non_gpu_config():
    with pytest.raises(ConfigError, match="GPUBackend 要求 backend.name=gpu"):
        gpu.GPUBackend(make_config(name="cpu"))


def test_initialize_device_requires_available_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    backend = gpu.GPUBackend(make_config(device_index=2))

    with pytest.raises(BackendUnavailableError) as exc_info:
        backend._initialize_device()

    assert "CUDA 未就绪" in str(exc_info.value)
    assert "device_index=2" in str(exc_info.value)


def test_initialize_device_rejects_out_of_range_index(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    backend = gpu.GPUBackend(make_config(device_index=1))

    with pytest.raises(BackendUnavailableError) as exc_info:
        backend._initialize_device()

    assert "GPU 设备序号越界" in str(exc_info.value)
    assert "可用设备数=1" in str(exc_info.value)


def test_initialize_device_wraps_set_device_failure(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "set_device",
        Mock(side_effect=RuntimeError("invalid device")),
    )
    backend = gpu.GPUBackend(make_config())

    with pytest.raises(BackendUnavailableError) as exc_info:
        backend._initialize_device()

    assert "GPU 设备初始化失败" in str(exc_info.value)
    assert "原因=invalid device" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, RuntimeError)


def test_initialize_device_sets_and_binds_requested_cuda_device(monkeypatch):
    set_device = Mock()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "set_device", set_device)
    backend = gpu.GPUBackend(make_config(device_index=1))

    backend._initialize_device()

    assert backend._device == torch.device("cuda", 1)
    set_device.assert_called_once_with(1)


@pytest.mark.parametrize(
    ("allow_tf32", "deterministic"),
    [
        pytest.param(False, True, id="deterministic-without-tf32"),
        pytest.param(True, False, id="tf32-without-deterministic"),
    ],
)
def test_setup_compute_mode_applies_all_cuda_flags(
    monkeypatch,
    allow_tf32,
    deterministic,
):
    use_deterministic = Mock()
    matmul = Mock()
    matmul.allow_tf32 = not allow_tf32
    monkeypatch.setattr(torch, "use_deterministic_algorithms", use_deterministic)
    monkeypatch.setattr(torch.backends.cuda, "matmul", matmul)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", not allow_tf32)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", True)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", not deterministic)
    backend = gpu.GPUBackend(
        make_config(
            allow_tf32_or_hf32=allow_tf32,
            deterministic=deterministic,
        )
    )

    backend.setup_compute_mode()

    use_deterministic.assert_called_once_with(deterministic)
    assert matmul.allow_tf32 is allow_tf32
    assert torch.backends.cudnn.allow_tf32 is allow_tf32
    assert torch.backends.cudnn.benchmark is False
    assert torch.backends.cudnn.deterministic is deterministic


def test_autocast_returns_null_context_for_float32():
    backend = make_initialized_backend(compute_dtype="float32")

    with backend.autocast() as context:
        assert context is None


def test_autocast_uses_cuda_for_reduced_precision(monkeypatch):
    autocast = Mock(return_value="context")
    monkeypatch.setattr(torch, "autocast", autocast)
    backend = make_initialized_backend(compute_dtype="float16")

    assert backend.autocast() == "context"
    autocast.assert_called_once_with(device_type="cuda", dtype=torch.float16)


def test_synchronize_uses_bound_cuda_device(monkeypatch):
    synchronize = Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    backend = make_initialized_backend()

    assert backend.synchronize() is None
    synchronize.assert_called_once_with(backend.device)


def test_synchronize_requires_initialization():
    backend = gpu.GPUBackend(make_config())

    with pytest.raises(ContractError, match="gpu 后端尚未初始化"):
        backend.synchronize()


def test_max_memory_allocated_returns_integer_bytes(monkeypatch):
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 1024.0)
    backend = make_initialized_backend()

    result = backend.max_memory_allocated()

    assert result == 1024
    assert isinstance(result, int)
