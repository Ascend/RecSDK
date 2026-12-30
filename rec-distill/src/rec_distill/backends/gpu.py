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

"""CUDA GPU 后端；模块导入时不探测设备。"""

from __future__ import annotations

import os
from typing import Any

import torch

from rec_distill.backends.base import BaseBackend, BackendConfig
from rec_distill.core.errors import BackendUnavailableError, ConfigError


class GPUBackend(BaseBackend):
    DEFAULT_DISTRIBUTED_BACKEND = "nccl"

    def __init__(self, config: BackendConfig) -> None:
        if config.name != "gpu":
            raise ConfigError("GPUBackend 要求 backend.name=gpu")
        super().__init__(config)

    def _initialize_device(self) -> None:
        """检查 CUDA 运行时，并绑定基类解析出的当前进程设备。"""
        index = self._device_index
        if not torch.cuda.is_available():
            raise BackendUnavailableError(
                f"GPU 后端不可用：CUDA 未就绪，device_index={index}"
            )

        count = torch.cuda.device_count()
        if index >= count:
            raise BackendUnavailableError(
                f"GPU 设备序号越界：device_index={index}，可用设备数={count}"
            )

        if self.config.deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

        try:
            torch.cuda.set_device(index)
        except RuntimeError as exc:
            raise BackendUnavailableError(
                f"GPU 设备初始化失败：device_index={index}，原因={exc}"
            ) from exc
        self._device = torch.device("cuda", index)

    def setup_compute_mode(self) -> None:
        super().setup_compute_mode()
        enabled = self.config.allow_tf32_or_hf32
        torch.backends.cuda.matmul.allow_tf32 = enabled
        torch.backends.cudnn.allow_tf32 = enabled
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = self.config.deterministic

    def autocast(self) -> Any:
        return self._autocast_for("cuda")

    def synchronize(self) -> None:
        device = self.device
        torch.cuda.synchronize(device)

    def max_memory_allocated(self) -> int:
        device = self.device
        return int(torch.cuda.max_memory_allocated(device))
