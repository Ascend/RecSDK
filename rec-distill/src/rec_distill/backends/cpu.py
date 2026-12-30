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

"""CPU FP32 后端。"""

from __future__ import annotations

from typing import Any
from contextlib import nullcontext

import torch

from rec_distill.core.errors import ConfigError
from rec_distill.backends.base import BaseBackend, BackendConfig


class CPUBackend(BaseBackend):
    def __init__(self, config: BackendConfig) -> None:
        if config.name != "cpu":
            raise ConfigError("CPUBackend 要求 backend.name=cpu")
        if config.device_index != 0:
            raise ConfigError(
                "CPU 后端不使用 device_index，请保留默认值 0，"
                f"实际为 {config.device_index}"
            )
        if config.compute_dtype != "float32":
            raise ConfigError("CPUBackend 仅支持 compute_dtype=float32")
        super().__init__(config)

    def _initialize_device(self) -> None:
        self._device = torch.device("cpu")

    def autocast(self) -> Any:
        self._require_initialized()
        # CPU 本期不启用 autocast；TF32/HF32 开关在 CPU 上忽略。
        return nullcontext()

    def synchronize(self) -> None:
        self._require_initialized()

    def max_memory_allocated(self) -> int | None:
        self._require_initialized()
        return None
