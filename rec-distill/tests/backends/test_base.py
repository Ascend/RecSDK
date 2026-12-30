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

"""rec_distill.backends.base 的最小粒度单元测试。"""

import collections
import dataclasses
from unittest.mock import Mock

import torch
import pytest

from rec_distill.backends import base
from rec_distill.core.errors import (
    BackendUnavailableError,
    ConfigError,
    ContractError,
)


Pair = collections.namedtuple("Pair", ["value", "label"])

DEFAULT_CONFIG = {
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


@dataclasses.dataclass(frozen=True)
class MovedPayload:
    value: object
    label: str


class DummyBackend(base.BaseBackend):
    def __init__(self, config):
        super().__init__(config)
        self.device_initialize_count = 0
        self.compute_mode_count = 0

    def _initialize_device(self):
        self.device_initialize_count += 1
        self._device = torch.device("cpu")

    def setup_compute_mode(self):
        self.compute_mode_count += 1
        super().setup_compute_mode()

    def autocast(self):
        return self._autocast_for("cpu")

    def synchronize(self):
        self._require_initialized()

    def max_memory_allocated(self):
        self._require_initialized()
        return None


class DistributedDummyBackend(DummyBackend):
    DEFAULT_DISTRIBUTED_BACKEND = "gloo"


def make_config(**overrides):
    return base.BackendConfig(**{**DEFAULT_CONFIG, **overrides})


def make_backend(backend_type=DummyBackend, **overrides):
    return backend_type(make_config(**overrides))


def make_distributed_backend(**overrides):
    """构造 DEFAULT_DISTRIBUTED_BACKEND=gloo 的 gpu 分布式后端。"""
    overrides.setdefault("name", "gpu")
    overrides.setdefault("distributed", True)
    return make_backend(DistributedDummyBackend, **overrides)


def mark_initialized(backend, device=None):
    backend._initialized = True
    backend._device = torch.device("cpu") if device is None else device
    return backend


def mock_torch_distributed(monkeypatch, *, available=True, initialized=False, rank=0, world_size=1):
    """打桩 torch.distributed 全局状态，返回 init_process_group 的 Mock。"""
    init_process_group = Mock()
    monkeypatch.setattr(torch.distributed, "is_available", lambda: available)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: initialized)
    monkeypatch.setattr(torch.distributed, "init_process_group", init_process_group)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: world_size)
    return init_process_group


def test_backend_config_constructs_complete_config():
    assert dataclasses.asdict(make_config()) == DEFAULT_CONFIG


@pytest.mark.parametrize(
    ("compute_dtype", "expected_dtype"),
    [
        pytest.param("float32", torch.float32, id="float32"),
        pytest.param("float16", torch.float16, id="float16"),
        pytest.param("bfloat16", torch.bfloat16, id="bfloat16"),
    ],
)
def test_backend_config_maps_compute_dtype_to_torch_dtype(compute_dtype, expected_dtype):
    config = make_config(compute_dtype=compute_dtype)

    assert config.compute_torch_dtype is expected_dtype
    assert config.loss_torch_dtype is torch.float32


@pytest.mark.parametrize(
    ("overrides", "expected_message"),
    [
        pytest.param({"name": ""}, "backend.name 必须是非空字符串", id="empty-name"),
        pytest.param({"name": None}, "backend.name 必须是非空字符串", id="non-string-name"),
        pytest.param({"device_index": True}, "backend.device_index 必须是非负整数", id="bool-index"),
        pytest.param({"device_index": 1.0}, "backend.device_index 必须是非负整数", id="float-index"),
        pytest.param({"device_index": -1}, "backend.device_index 必须是非负整数", id="negative-index"),
        pytest.param({"compute_dtype": "float64"}, "backend.compute_dtype 仅支持", id="compute-dtype"),
        pytest.param({"loss_dtype": "float16"}, "backend.loss_dtype 仅支持 float32", id="loss-dtype"),
        pytest.param({"deterministic": 1}, "backend.deterministic 必须是 bool", id="deterministic-type"),
        pytest.param({"allow_tf32_or_hf32": 1}, "backend.allow_tf32_or_hf32 必须是 bool", id="tf32-type"),
        pytest.param(
            {"allow_tf32_or_hf32": True, "compute_dtype": "float16"},
            "allow_tf32_or_hf32 只能与 compute_dtype=float32 同用",
            id="tf32-combination",
        ),
        pytest.param({"distributed": 1}, "backend.distributed 必须是 bool", id="distributed-type"),
        pytest.param({"distributed": True}, "本期 CPU 后端不支持 distributed", id="cpu-distributed"),
        pytest.param(
            {"distributed_backend": ""}, "backend.distributed_backend 必须是非空字符串或 null", id="empty-backend"
        ),
        pytest.param(
            {"distributed_backend": 1}, "backend.distributed_backend 必须是非空字符串或 null", id="backend-type"
        ),
        pytest.param(
            {"distributed_init_method": ""}, "backend.distributed_init_method 必须是非空字符串", id="empty-init-method"
        ),
        pytest.param(
            {"distributed_init_method": None}, "backend.distributed_init_method 必须是非空字符串", id="init-method-type"
        ),
    ],
)
def test_backend_config_rejects_each_invalid_field(overrides, expected_message):
    with pytest.raises(ConfigError, match=expected_message):
        make_config(**overrides)


def test_backend_config_from_recipe_constructs_typed_config():
    recipe = dataclasses.asdict(make_config(name="gpu", device_index=2, compute_dtype="float16"))

    config = base.BackendConfig.from_recipe(recipe)

    assert config == make_config(name="gpu", device_index=2, compute_dtype="float16")


@pytest.mark.parametrize("recipe", [None, [], "cpu", 1])
def test_backend_config_from_recipe_rejects_non_dictionary(recipe):
    with pytest.raises(ConfigError, match="backend 配置必须是 Mapping"):
        base.BackendConfig.from_recipe(recipe)


def test_backend_config_from_recipe_rejects_unknown_fields():
    with pytest.raises(ConfigError) as exc_info:
        base.BackendConfig.from_recipe({"name": "cpu", "unknown": 1})

    assert str(exc_info.value) == "未知 backend 配置字段：['unknown']"


def test_backend_config_from_recipe_wraps_missing_required_fields():
    with pytest.raises(ConfigError) as exc_info:
        base.BackendConfig.from_recipe({"device_index": 0})

    assert "backend 配置不完整" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, TypeError)


def test_backend_protocol_accepts_complete_backend_and_rejects_plain_object():
    backend = mark_initialized(make_backend())

    assert isinstance(backend, base.Backend)
    assert not isinstance(object(), base.Backend)


def test_base_backend_initializes_rank_world_size_and_main_process_state():
    backend = make_backend()

    assert (backend.rank, backend.world_size, backend.is_main_process) == (0, 1, True)
    assert backend._initialized is False


def test_device_requires_successful_initialization():
    backend = make_backend()

    with pytest.raises(ContractError, match="cpu 后端尚未初始化"):
        _ = backend.device


def test_device_rejects_initialized_backend_without_device():
    backend = make_backend()
    backend._initialized = True

    with pytest.raises(ContractError, match="后端已初始化但未设置 device"):
        _ = backend.device


def test_initialize_is_idempotent_and_sets_device(monkeypatch):
    deterministic = Mock()
    monkeypatch.setattr(torch, "use_deterministic_algorithms", deterministic)
    backend = make_backend()

    backend.initialize()
    first_device = backend.device
    backend.initialize()

    assert backend.device is first_device
    assert backend.device_initialize_count == 1
    assert backend.compute_mode_count == 1
    deterministic.assert_called_once_with(True)


def test_initialize_failure_resets_state_and_destroys_owned_group(monkeypatch):
    backend = make_backend()
    destroy = Mock()
    monkeypatch.setattr(backend, "_destroy_owned_process_group", destroy)
    monkeypatch.setattr(backend, "_initialize_device", Mock(side_effect=RuntimeError("device failed")))

    with pytest.raises(RuntimeError, match="device failed"):
        backend.initialize()

    assert backend._initialized is False
    destroy.assert_called_once_with()


@pytest.mark.parametrize(
    ("overrides", "local_rank", "expected_index"),
    [
        pytest.param({"device_index": 3}, "9", 3, id="config-for-non-distributed"),
        pytest.param({"name": "gpu", "device_index": 7, "distributed": True}, "2", 2, id="rank-for-distributed"),
    ],
)
def test_resolve_device_index(monkeypatch, overrides, local_rank, expected_index):
    monkeypatch.setenv("LOCAL_RANK", local_rank)

    assert make_backend(**overrides)._resolve_device_index() == expected_index


@pytest.mark.parametrize(
    ("local_rank", "expected_message"),
    [
        pytest.param(None, "distributed=true 时必须设置 LOCAL_RANK", id="missing"),
        pytest.param("bad", "LOCAL_RANK 必须是整数", id="not-integer"),
        pytest.param("-1", "LOCAL_RANK 必须是非负整数", id="negative"),
    ],
)
def test_resolve_device_index_rejects_invalid_local_rank(monkeypatch, local_rank, expected_message):
    if local_rank is None:
        monkeypatch.delenv("LOCAL_RANK", raising=False)
    else:
        monkeypatch.setenv("LOCAL_RANK", local_rank)
    backend = make_backend(name="gpu", distributed=True)

    with pytest.raises(ConfigError, match=expected_message):
        backend._resolve_device_index()


def test_initialize_distributed_skips_non_distributed_backend():
    backend = make_backend()

    assert backend._initialize_distributed() is None
    assert (backend.rank, backend.world_size) == (0, 1)


def test_initialize_distributed_rejects_unsupported_backend():
    backend = make_backend(name="gpu", distributed=True)

    with pytest.raises(ConfigError, match="gpu 后端不支持 distributed"):
        backend._initialize_distributed()


def test_initialize_distributed_requires_torch_distributed(monkeypatch):
    mock_torch_distributed(monkeypatch, available=False)
    backend = make_distributed_backend()

    with pytest.raises(BackendUnavailableError, match="当前 PyTorch 未提供分布式能力"):
        backend._initialize_distributed()


@pytest.mark.parametrize(
    ("configured_backend", "expected_backend"),
    [
        pytest.param(None, "gloo", id="default"),
        pytest.param("custom", "custom", id="configured"),
    ],
)
def test_initialize_distributed_creates_owned_process_group(monkeypatch, configured_backend, expected_backend):
    init_process_group = mock_torch_distributed(monkeypatch, rank=1, world_size=4)
    backend = make_distributed_backend(
        distributed_backend=configured_backend,
        distributed_init_method="tcp://127.0.0.1:12345",
    )

    backend._initialize_distributed()

    assert (backend.rank, backend.world_size, backend.is_main_process) == (1, 4, False)
    assert backend._owns_process_group is True
    init_process_group.assert_called_once_with(backend=expected_backend, init_method="tcp://127.0.0.1:12345")


def test_initialize_distributed_reuses_existing_process_group(monkeypatch):
    init_process_group = mock_torch_distributed(monkeypatch, initialized=True, rank=0, world_size=2)
    backend = make_distributed_backend()

    backend._initialize_distributed()

    assert backend._owns_process_group is False
    assert backend.world_size == 2
    init_process_group.assert_not_called()


def test_initialize_distributed_wraps_process_group_errors(monkeypatch):
    init_process_group = mock_torch_distributed(monkeypatch)
    init_process_group.side_effect = RuntimeError("boom")
    backend = make_distributed_backend()

    with pytest.raises(BackendUnavailableError) as exc_info:
        backend._initialize_distributed()

    assert str(exc_info.value) == "gpu 分布式初始化失败：backend=gloo，device_index=0，原因=boom"
    assert isinstance(exc_info.value.__cause__, RuntimeError)


@pytest.mark.parametrize(
    ("owns_group", "available", "initialized", "expected_destroy_calls"),
    [
        pytest.param(False, True, True, 0, id="not-owned"),
        pytest.param(True, False, True, 0, id="unavailable"),
        pytest.param(True, True, False, 0, id="not-initialized"),
        pytest.param(True, True, True, 1, id="owned-active"),
    ],
)
def test_destroy_owned_process_group_only_destroys_owned_active_group(
    monkeypatch, owns_group, available, initialized, expected_destroy_calls
):
    destroy = Mock()
    mock_torch_distributed(monkeypatch, available=available, initialized=initialized)
    monkeypatch.setattr(torch.distributed, "destroy_process_group", destroy)
    backend = make_backend()
    backend._owns_process_group = owns_group

    backend._destroy_owned_process_group()

    assert backend._owns_process_group is False
    assert destroy.call_count == expected_destroy_calls


def test_barrier_skips_non_distributed_backend_without_initialization():
    assert make_backend().barrier() is None


def test_barrier_requires_initialization_for_distributed_backend():
    backend = make_distributed_backend()

    with pytest.raises(ContractError, match="gpu 后端尚未初始化"):
        backend.barrier()


def test_barrier_delegates_to_torch_distributed(monkeypatch):
    barrier = Mock()
    monkeypatch.setattr(torch.distributed, "barrier", barrier)
    backend = mark_initialized(make_distributed_backend())

    assert backend.barrier() is None
    barrier.assert_called_once_with()


def test_close_destroys_owned_group_and_clears_initialized_state(monkeypatch):
    destroy = Mock()
    backend = mark_initialized(make_backend())
    monkeypatch.setattr(backend, "_destroy_owned_process_group", destroy)

    backend.close()

    assert backend._initialized is False
    destroy.assert_called_once_with()


@pytest.mark.parametrize("deterministic", [True, False])
def test_setup_compute_mode_applies_deterministic_flag(monkeypatch, deterministic):
    use_deterministic = Mock()
    monkeypatch.setattr(torch, "use_deterministic_algorithms", use_deterministic)
    backend = make_backend(deterministic=deterministic)

    base.BaseBackend.setup_compute_mode(backend)

    use_deterministic.assert_called_once_with(deterministic)


def test_prepare_model_moves_model_without_ddp_for_single_process():
    backend = mark_initialized(make_backend())
    model = Mock()
    moved_model = Mock()
    model.to.return_value = moved_model

    result = backend.prepare_model(model, config={"ignored": True})

    assert result is moved_model
    model.to.assert_called_once_with(backend.device)


def test_prepare_model_requires_device_index_for_distributed_backend():
    backend = mark_initialized(make_distributed_backend(), device=torch.device("cpu"))
    model = Mock()
    model.to.return_value = model

    with pytest.raises(ContractError, match="分布式后端 device 必须包含本地设备序号"):
        backend.prepare_model(model)


def test_prepare_model_wraps_moved_model_with_ddp(monkeypatch):
    wrapper = Mock(return_value="wrapped")
    monkeypatch.setattr(base, "DistributedDataParallel", wrapper)
    backend = mark_initialized(make_distributed_backend(), device=torch.device("cpu", 0))
    model = Mock()
    moved_model = Mock()
    model.to.return_value = moved_model

    result = backend.prepare_model(model)

    assert result == "wrapped"
    wrapper.assert_called_once_with(moved_model, device_ids=[0], output_device=0)


@pytest.mark.parametrize(
    "value",
    [
        None, "text", b"bytes", True, 1, 1.5, 1 + 2j,
        pytest.param(object(), id="unknown-object"),
    ],
)
def test_to_device_preserves_non_tensor_metadata(value):
    backend = mark_initialized(make_backend())

    assert backend.to_device(value) is value


def test_to_device_moves_tensor_to_backend_device():
    backend = mark_initialized(make_backend())
    value = torch.tensor([1.0])

    moved = backend.to_device(value)

    assert moved.device == backend.device
    assert torch.equal(moved, value)


def test_to_device_recursively_moves_all_supported_containers_without_mutating_input():
    backend = mark_initialized(make_backend())
    tensor = torch.tensor([1.0])
    payload = MovedPayload(tensor, "metadata")
    value = {
        "list": [tensor],
        "tuple": (tensor,),
        "namedtuple": Pair(tensor, "metadata"),
        "set": {tensor},
        "frozenset": frozenset({tensor}),
        "dataclass": payload,
    }

    moved = backend.to_device(value)

    assert isinstance(moved, dict)
    assert isinstance(moved["list"], list)
    assert isinstance(moved["tuple"], tuple)
    assert isinstance(moved["namedtuple"], Pair)
    assert isinstance(moved["set"], set)
    assert isinstance(moved["frozenset"], frozenset)
    assert isinstance(moved["dataclass"], MovedPayload)
    assert torch.equal(moved["list"][0], tensor)
    assert torch.equal(moved["tuple"][0], tensor)
    assert torch.equal(moved["namedtuple"].value, tensor)
    assert torch.equal(next(iter(moved["set"])), tensor)
    assert torch.equal(next(iter(moved["frozenset"])), tensor)
    assert torch.equal(moved["dataclass"].value, tensor)
    assert moved["dataclass"] is not payload
    assert moved["dataclass"].label == "metadata"
    assert payload.value is tensor


def test_autocast_for_requires_initialization():
    with pytest.raises(ContractError, match="cpu 后端尚未初始化"):
        make_backend()._autocast_for("cpu")


def test_autocast_for_returns_null_context_for_float32():
    backend = mark_initialized(make_backend())

    with backend._autocast_for("cpu") as context:
        assert context is None


@pytest.mark.parametrize(
    ("compute_dtype", "expected_dtype"),
    [
        pytest.param("float16", torch.float16, id="float16"),
        pytest.param("bfloat16", torch.bfloat16, id="bfloat16"),
    ],
)
def test_autocast_for_uses_requested_device_and_configured_dtype(monkeypatch, compute_dtype, expected_dtype):
    autocast = Mock(return_value="context")
    monkeypatch.setattr(torch, "autocast", autocast)
    backend = mark_initialized(make_backend(compute_dtype=compute_dtype))

    assert backend._autocast_for("cuda") == "context"
    autocast.assert_called_once_with(device_type="cuda", dtype=expected_dtype)
