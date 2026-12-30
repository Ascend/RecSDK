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

"""rec_distill.backends.npu 的最小粒度单元测试。"""

from unittest.mock import Mock

import torch
import pytest

from rec_distill.backends import npu
from rec_distill.backends.base import BackendConfig
from rec_distill.core.errors import BackendUnavailableError, ConfigError, ContractError


def make_config(**overrides):
    parameters = {
        "name": "npu",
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


def make_initialized_backend(npu_runtime=None, **overrides):
    backend = npu.NPUBackend(make_config(**overrides))
    backend._initialized = True
    backend._device = torch.device("cpu")
    backend._npu = Mock() if npu_runtime is None else npu_runtime
    return backend


def install_npu_runtime(monkeypatch, runtime):
    import_module = Mock()
    monkeypatch.setattr(npu.importlib, "import_module", import_module)
    monkeypatch.setattr(torch, "npu", runtime, raising=False)
    return import_module


def test_npu_backend_rejects_non_npu_config():
    with pytest.raises(ConfigError, match="NPUBackend 要求 backend.name=npu"):
        npu.NPUBackend(make_config(name="cpu"))


def test_initialize_device_lazily_imports_torch_npu(monkeypatch):
    runtime = Mock()
    runtime.is_available.return_value = True
    runtime.device_count.return_value = 1
    import_module = install_npu_runtime(monkeypatch, runtime)
    device_factory = Mock(return_value="npu-device")
    monkeypatch.setattr(npu.torch, "device", device_factory)
    backend = npu.NPUBackend(make_config())

    backend._initialize_device()

    import_module.assert_called_once_with("torch_npu")
    device_factory.assert_called_once_with("npu", 0)
    assert backend._device == "npu-device"


@pytest.mark.parametrize(
    "error_type",
    [
        pytest.param(ImportError, id="import-error"),
        pytest.param(ModuleNotFoundError, id="module-not-found"),
    ],
)
def test_initialize_device_wraps_torch_npu_import_failure(monkeypatch, error_type):
    import_error = error_type("torch_npu")
    monkeypatch.setattr(
        npu.importlib,
        "import_module",
        Mock(side_effect=import_error),
    )
    backend = npu.NPUBackend(make_config())

    with pytest.raises(BackendUnavailableError) as exc_info:
        backend._initialize_device()

    assert "torch_npu 导入失败" in str(exc_info.value)
    assert "device_index=0" in str(exc_info.value)
    assert exc_info.value.__cause__ is import_error


def test_initialize_device_requires_registered_torch_npu(monkeypatch):
    import_module = Mock()
    monkeypatch.setattr(npu.importlib, "import_module", import_module)
    monkeypatch.delattr(torch, "npu", raising=False)
    backend = npu.NPUBackend(make_config())

    with pytest.raises(BackendUnavailableError) as exc_info:
        backend._initialize_device()

    assert "torch.npu 未注册" in str(exc_info.value)
    assert "device_index=0" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert str(exc_info.value.__cause__) == "torch.npu 未注册"
    import_module.assert_called_once_with("torch_npu")


def test_initialize_device_requires_available_npu_runtime(monkeypatch):
    runtime = Mock()
    runtime.is_available.return_value = False
    install_npu_runtime(monkeypatch, runtime)
    backend = npu.NPUBackend(make_config(device_index=2))

    with pytest.raises(BackendUnavailableError) as exc_info:
        backend._initialize_device()

    assert "NPU 运行时或设备不可用" in str(exc_info.value)
    assert "device_index=2" in str(exc_info.value)


def test_initialize_device_rejects_out_of_range_index(monkeypatch):
    runtime = Mock()
    runtime.is_available.return_value = True
    runtime.device_count.return_value = 1
    install_npu_runtime(monkeypatch, runtime)
    backend = npu.NPUBackend(make_config(device_index=1))

    with pytest.raises(BackendUnavailableError) as exc_info:
        backend._initialize_device()

    assert "NPU 设备序号越界" in str(exc_info.value)
    assert "可用设备数=1" in str(exc_info.value)


def test_initialize_device_wraps_set_device_failure(monkeypatch):
    runtime = Mock()
    runtime.is_available.return_value = True
    runtime.device_count.return_value = 1
    runtime.set_device.side_effect = RuntimeError("invalid device")
    install_npu_runtime(monkeypatch, runtime)
    backend = npu.NPUBackend(make_config())

    with pytest.raises(BackendUnavailableError) as exc_info:
        backend._initialize_device()

    assert "NPU 设备初始化失败" in str(exc_info.value)
    assert "原因=invalid device" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, RuntimeError)


def test_initialize_device_sets_and_binds_requested_npu_device(monkeypatch):
    runtime = Mock()
    runtime.is_available.return_value = True
    runtime.device_count.return_value = 2
    install_npu_runtime(monkeypatch, runtime)
    device_factory = Mock(return_value="npu-device")
    monkeypatch.setattr(npu.torch, "device", device_factory)
    backend = npu.NPUBackend(make_config(device_index=1))

    backend._initialize_device()

    assert backend._npu is runtime
    assert backend._device == "npu-device"
    device_factory.assert_called_once_with("npu", 1)
    runtime.set_device.assert_called_once_with(1)


@pytest.mark.parametrize("allow_hf32", [True, False])
def test_setup_compute_mode_applies_hf32_flag(monkeypatch, allow_hf32):
    use_deterministic = Mock()
    monkeypatch.setattr(torch, "use_deterministic_algorithms", use_deterministic)
    runtime = Mock()
    runtime.matmul.allow_hf32 = not allow_hf32
    backend = npu.NPUBackend(make_config(allow_tf32_or_hf32=allow_hf32))
    backend._npu = runtime

    backend.setup_compute_mode()

    use_deterministic.assert_called_once_with(True)
    assert runtime.matmul.allow_hf32 is allow_hf32


def test_autocast_returns_null_context_for_float32():
    backend = make_initialized_backend(compute_dtype="float32")

    with backend.autocast() as context:
        assert context is None


def test_autocast_uses_npu_for_reduced_precision(monkeypatch):
    autocast = Mock(return_value="context")
    monkeypatch.setattr(torch, "autocast", autocast)
    backend = make_initialized_backend(compute_dtype="bfloat16")

    assert backend.autocast() == "context"
    autocast.assert_called_once_with(device_type="npu", dtype=torch.bfloat16)


def test_synchronize_uses_bound_device_and_lazy_runtime():
    runtime = Mock()
    backend = make_initialized_backend(runtime)

    assert backend.synchronize() is None
    runtime.synchronize.assert_called_once_with(backend.device)


def test_synchronize_requires_initialization():
    backend = npu.NPUBackend(make_config())

    with pytest.raises(ContractError, match="npu 后端尚未初始化"):
        backend.synchronize()


def test_max_memory_allocated_returns_integer_bytes():
    runtime = Mock()
    runtime.max_memory_allocated.return_value = 2048.0
    backend = make_initialized_backend(runtime)

    result = backend.max_memory_allocated()

    assert result == 2048
    assert isinstance(result, int)
    runtime.max_memory_allocated.assert_called_once_with(backend.device)
