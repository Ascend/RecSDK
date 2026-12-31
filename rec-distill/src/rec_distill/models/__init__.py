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

"""模型公共入口；仅转发调用方需要的公共接口。"""

from rec_distill.models.adapters.hstu.config import HSTUConfig
from rec_distill.models.adapters.hstu.adapter import build_hstu
from rec_distill.models.student_dataloader import (
    ParquetHistoryAccessor,
    build_student_dataloader,
)
from rec_distill.models.adapters.hstu.objective import (
    HSTUAutoregressiveObjective,
    HSTUTeacherObjectiveConfig,
)
from rec_distill.models.adapters.hstu.dataloader import (
    HSTUDataLoaderConfig,
    HSTUUserSequence,
    build_hstu_dataloader,
    make_hstu_user_sequence_view,
)

__all__ = [
    "HSTUAutoregressiveObjective",
    "HSTUConfig",
    "HSTUDataLoaderConfig",
    "HSTUTeacherObjectiveConfig",
    "HSTUUserSequence",
    "ParquetHistoryAccessor",
    "build_hstu",
    "build_hstu_dataloader",
    "build_student_dataloader",
    "make_hstu_user_sequence_view",
]
