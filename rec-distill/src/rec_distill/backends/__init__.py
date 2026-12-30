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

"""设备后端公共入口；导入本包不会初始化设备或导入 torch_npu。"""

from rec_distill.backends.cpu import CPUBackend
from rec_distill.backends.gpu import GPUBackend
from rec_distill.backends.npu import NPUBackend
from rec_distill.backends.factory import BackendFactory
from rec_distill.backends.base import Backend, BackendConfig

__all__ = [
    "Backend",
    "BackendConfig",
    "BackendFactory",
    "CPUBackend",
    "GPUBackend",
    "NPUBackend",
]
