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

"""教师信号生成、提交存储和学生 batch 对齐。"""

from rec_distill.signals.producer import SignalProducer
from rec_distill.signals.schema import SignalSchemaValidator
from rec_distill.signals.joiner import AlignmentValidator, SignalJoiner
from rec_distill.signals.store import (
    MemorySignalStore,
    ParquetSignalStore,
    SignalStoreFactory,
)

__all__ = [
    "AlignmentValidator",
    "MemorySignalStore",
    "ParquetSignalStore",
    "SignalJoiner",
    "SignalProducer",
    "SignalSchemaValidator",
    "SignalStoreFactory",
]
