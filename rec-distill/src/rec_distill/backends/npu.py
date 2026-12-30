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

"""昇腾 NPU 后端；torch_npu 仅在显式初始化时延迟导入。"""

from __future__ import annotations

import importlib
from typing import Any

import torch

from rec_distill.backends.base import BaseBackend, BackendConfig
from rec_distill.core.errors import BackendUnavailableError, ConfigError


class NPUBackend(BaseBackend):
    DEFAULT_DISTRIBUTED_BACKEND = "hccl"

    def __init__(self, config: BackendConfig) -> None:
        if config.name != "npu":
            raise ConfigError("NPUBackend 要求 backend.name=npu")
        super().__init__(config)
        self._npu: Any | None = None

    def _initialize_device(self) -> None:
        """检查 NPU 运行时，并绑定基类解析出的当前进程设备。"""
        index = self._device_index

        try:
            importlib.import_module("torch_npu")
        except ImportError as exc:
            raise BackendUnavailableError(
                "NPU 后端不可用：torch_npu 导入失败；"
                "请安装与当前 torch 版本匹配的 torch_npu，"
                f"device_index={index}，原因={exc}"
            ) from exc

        npu = getattr(torch, "npu", None) # npu 等价于 torch.npu
        if npu is None:
            exc = RuntimeError("torch.npu 未注册")
            raise BackendUnavailableError(
                "torch_npu 已导入，但 torch.npu 未注册；"
                "请检查 torch 与 torch_npu 的版本是否匹配，"
                f"device_index={index}"
            ) from exc
        self._npu = npu

        if not npu.is_available():
            raise BackendUnavailableError(
                "torch.npu 已注册，但 NPU 运行时或设备不可用；"
                f"device_index={index}"
            )

        count = npu.device_count()
        if index >= count:
            raise BackendUnavailableError(
                f"NPU 设备序号越界：device_index={index}，可用设备数={count}"
            )

        try:
            npu.set_device(index)
        except RuntimeError as exc:
            raise BackendUnavailableError(
                f"NPU 设备初始化失败：device_index={index}，原因={exc}"
            ) from exc

        self._device = torch.device("npu", index)


    def setup_compute_mode(self) -> None:
        super().setup_compute_mode()
        self._npu.matmul.allow_hf32 = self.config.allow_tf32_or_hf32

    def autocast(self) -> Any:
        return self._autocast_for("npu")

    def synchronize(self) -> None:
        device = self.device
        self._npu.synchronize(device)

    def max_memory_allocated(self) -> int:
        device = self.device
        return int(self._npu.max_memory_allocated(device))
