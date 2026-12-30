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

"""后端公共配置、接口和设备无关的迁移逻辑。"""

from __future__ import annotations

import os
import copy
from contextlib import nullcontext
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Protocol, TypeVar, runtime_checkable

import torch
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel

from rec_distill.core.errors import (
    BackendUnavailableError,
    ConfigError,
    ContractError,
)

T = TypeVar("T")

_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


@dataclass(frozen=True)
class BackendConfig:
    """后端声明；设备可用性由具体后端在 initialize() 中检查。"""

    name: str
    device_index: int
    compute_dtype: str
    loss_dtype: str
    deterministic: bool
    allow_tf32_or_hf32: bool
    distributed: bool
    distributed_backend: str | None
    distributed_init_method: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigError("backend.name 必须是非空字符串")
        if (
            isinstance(self.device_index, bool)
            or not isinstance(self.device_index, int)
            or self.device_index < 0
        ):
            raise ConfigError("backend.device_index 必须是非负整数")
        if self.compute_dtype not in _DTYPES:
            raise ConfigError(
                "backend.compute_dtype 仅支持："
                f"{sorted(_DTYPES)}"
            )
        # 本期公共损失契约固定使用 FP32，避免 autocast 改变损失语义。
        if self.loss_dtype != "float32":
            raise ConfigError("本期 backend.loss_dtype 仅支持 float32")
        if not isinstance(self.deterministic, bool):
            raise ConfigError("backend.deterministic 必须是 bool")
        if not isinstance(self.allow_tf32_or_hf32, bool):
            raise ConfigError("backend.allow_tf32_or_hf32 必须是 bool")
        if self.allow_tf32_or_hf32 and self.compute_dtype != "float32":
            raise ConfigError(
                "allow_tf32_or_hf32 只能与 compute_dtype=float32 同用"
            )
        if not isinstance(self.distributed, bool):
            raise ConfigError("backend.distributed 必须是 bool")
        if self.name == "cpu" and self.distributed:
            raise ConfigError("本期 CPU 后端不支持 distributed")
        if self.distributed_backend is not None and (
            not isinstance(self.distributed_backend, str)
            or not self.distributed_backend.strip()
        ):
            raise ConfigError(
                "backend.distributed_backend 必须是非空字符串或 null"
            )
        if (
            not isinstance(self.distributed_init_method, str)
            or not self.distributed_init_method.strip()
        ):
            raise ConfigError(
                "backend.distributed_init_method 必须是非空字符串"
            )

    @property
    def compute_torch_dtype(self) -> torch.dtype:
        return _DTYPES[self.compute_dtype]

    @property
    def loss_torch_dtype(self) -> torch.dtype:
        return _DTYPES[self.loss_dtype]

    @classmethod
    def from_recipe(cls, config: dict[str, Any]) -> "BackendConfig":
        if not isinstance(config, dict):
            raise ConfigError("backend 配置必须是 Mapping")
        allowed = {field.name for field in fields(cls)}
        unknown = sorted(set(config) - allowed)
        if unknown:
            raise ConfigError(f"未知 backend 配置字段：{unknown}")
        try:
            return cls(**config)
        except TypeError as exc:
            raise ConfigError(f"backend 配置不完整：{exc}") from exc


@runtime_checkable
class Backend(Protocol):
    """runtime 使用的设备能力契约。"""

    config: BackendConfig

    @property
    def device(self) -> torch.device:
        ...

    @property
    def rank(self) -> int:
        ...

    @property
    def world_size(self) -> int:
        ...

    @property
    def is_main_process(self) -> bool:
        ...

    def initialize(self) -> None:
        ...

    def prepare_model(
        self,
        model: nn.Module,
        config: Any | None = None,
    ) -> nn.Module:
        ...

    def to_device(self, value: T) -> T:
        ...

    def autocast(self) -> Any:
        ...

    def synchronize(self) -> None:
        ...

    def max_memory_allocated(self) -> int | None:
        ...

    def setup_compute_mode(self) -> None:
        ...

    def barrier(self) -> None:
        ...

    def close(self) -> None:
        ...


class BaseBackend(ABC):
    """具体后端基类；不包含模型、损失或训练算法。"""

    DEFAULT_DISTRIBUTED_BACKEND: str | None = None

    def __init__(self, config: BackendConfig) -> None:
        self.config = config
        self._device: torch.device | None = None
        self._device_index = config.device_index
        self._initialized = False
        self._rank = 0
        self._world_size = 1
        self._owns_process_group = False

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0

    @property
    def device(self) -> torch.device:
        self._require_initialized()
        if self._device is None:
            raise ContractError("后端已初始化但未设置 device")
        return self._device

    def initialize(self) -> None:
        if self._initialized:
            return
        try:
            self._device_index = self._resolve_device_index()
            self._initialize_device()
            self._initialize_distributed()
            self._initialized = True
            self.setup_compute_mode()
        except Exception:
            self._initialized = False
            self._destroy_owned_process_group()
            raise

    def _resolve_device_index(self) -> int:
        """解析当前进程的设备序号；分布式模式不使用 YAML 初始序号。"""
        if not self.config.distributed:
            return self.config.device_index

        value = os.environ.get("LOCAL_RANK")
        if value is None:
            raise ConfigError(
                "distributed=true 时必须设置 LOCAL_RANK；"
                "请使用 torchrun 启动，或为每个进程显式设置该变量"
            )
        try:
            local_rank = int(value)
        except ValueError as exc:
            raise ConfigError(
                f"LOCAL_RANK 必须是整数，实际为 {value!r}"
            ) from exc
        if local_rank < 0:
            raise ConfigError(
                f"LOCAL_RANK 必须是非负整数，实际为 {local_rank}"
            )
        return local_rank

    def _initialize_distributed(self) -> None:
        if not self.config.distributed:
            return
        if self.DEFAULT_DISTRIBUTED_BACKEND is None:
            raise ConfigError(
                f"{self.config.name} 后端不支持 distributed"
            )
        if not torch.distributed.is_available():
            raise BackendUnavailableError(
                "当前 PyTorch 未提供分布式能力"
            )

        communication_backend = (
            self.config.distributed_backend
            or self.DEFAULT_DISTRIBUTED_BACKEND
        )
        try:
            if not torch.distributed.is_initialized():
                torch.distributed.init_process_group(
                    backend=communication_backend,
                    init_method=self.config.distributed_init_method,
                )
                self._owns_process_group = True
            self._rank = torch.distributed.get_rank()
            self._world_size = torch.distributed.get_world_size()
        except Exception as exc:
            raise BackendUnavailableError(
                f"{self.config.name} 分布式初始化失败："
                f"backend={communication_backend}，"
                f"device_index={self._device_index}，原因={exc}"
            ) from exc

    def _destroy_owned_process_group(self) -> None:
        if (
            self._owns_process_group
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
        ):
            torch.distributed.destroy_process_group()
        self._owns_process_group = False

    def barrier(self) -> None:
        if not self.config.distributed:
            return
        self._require_initialized()
        torch.distributed.barrier()

    def close(self) -> None:
        self._destroy_owned_process_group()
        self._initialized = False

    @abstractmethod
    def _initialize_device(self) -> None:
        """检查依赖和设备序号，并设置 self._device。"""

    def setup_compute_mode(self) -> None:
        # 推理或训练过程中的计算确定性，主要影响的是卷积、池化、归一化、注意力机制等算子在前向/反向传播中的计算路径
        torch.use_deterministic_algorithms(self.config.deterministic)

    def prepare_model(
        self,
        model: nn.Module,
        config: Any | None = None,
    ) -> nn.Module:
        """迁移模型；分布式训练时按当前本地设备包装 DDP。"""
        del config
        device = self.device
        model = model.to(device)
        if not self.config.distributed:
            return model

        index = device.index
        if index is None:
            raise ContractError("分布式后端 device 必须包含本地设备序号")
        return DistributedDataParallel(
            model,
            device_ids=[index],
            output_device=index,
        )

    def to_device(self, value: T) -> T:
        """递归迁移 Tensor；每次调用只解析和校验一次目标设备。"""
        device = self.device
        return self._move_value(value, device)

    def _move_value(self, value: Any, device: torch.device) -> Any:
        if isinstance(value, Tensor):
            return value.to(device)

        if value is None or isinstance(
            value,
            (str, bytes, bool, int, float, complex),
        ):
            return value

        if is_dataclass(value) and not isinstance(value, type):
            # 输入对象在构造时已经完成语义校验。设备迁移只替换字段，
            # 不使用 dataclasses.replace() 重复执行 __post_init__()。
            moved = copy.copy(value)
            for field in fields(value):
                object.__setattr__(
                    moved,
                    field.name,
                    self._move_value(getattr(value, field.name), device),
                )
            return moved

        if isinstance(value, dict):
            return type(value)(
                (key, self._move_value(item, device))
                for key, item in value.items()
            )

        if isinstance(value, list):
            return [self._move_value(item, device) for item in value]

        if isinstance(value, tuple):
            items = [self._move_value(item, device) for item in value]
            if hasattr(value, "_fields"):
                return type(value)(*items)
            return type(value)(items)

        if isinstance(value, set):
            return {self._move_value(item, device) for item in value}

        if isinstance(value, frozenset):
            return frozenset(self._move_value(item, device) for item in value)

        # 非 Tensor 元数据不在设备迁移中复制或隐式转换。
        return value

    def _autocast_for(self, device_type: str) -> Any:
        self._require_initialized()
        if self.config.compute_dtype == "float32":
            return nullcontext()    # 空上下文
        return torch.autocast(
            device_type=device_type,
            dtype=self.config.compute_torch_dtype,
        )

    def _require_initialized(self) -> None:
        if not self._initialized:
            raise ContractError(
                f"{self.config.name} 后端尚未初始化，"
                "请先调用 initialize()，或通过 BackendFactory.create() 创建后端"
            )

    @abstractmethod
    def autocast(self) -> Any:
        ...

    @abstractmethod
    def synchronize(self) -> None:
        ...

    @abstractmethod
    def max_memory_allocated(self) -> int | None:
        ...
