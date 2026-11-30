#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2023 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os

from rec_sdk_common.log.log import LoggingProxy as logger
from rec_sdk_common.communication.hccl.hccl_info import get_rank_id, get_rank_size, get_device_id
from mx_rec.util.global_env_conf import global_env


def set_ascend_env():
    """
    配置昇腾相关的参数和环境变量
    """
    logger.debug("Ascend env set start.")

    device_id = str(get_device_id())
    os.environ["ASCEND_DEVICE_ID"] = device_id

    if global_env.rank_table_file:
        os.environ["RANK_ID"] = str(get_rank_id())
        rank_size = get_rank_size()
        os.environ["RANK_SIZE"] = str(rank_size)

    os.environ["JOB_ID"] = "10086"
    logger.debug("Ascend env has been set.")
