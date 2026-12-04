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
# ==============================================================================

from .data import TestDataGenerator
from .record import Record, BenchmarkRecord  # noqa: F401
from .seq_stats import SeqStats  # noqa: F401


def create_data_generator(seed, seq_all_equal, seq_max_ratio=1):
    return TestDataGenerator(seed, seq_all_equal, seq_max_ratio)
