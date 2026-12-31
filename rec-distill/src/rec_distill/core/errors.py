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

"""公共异常层级。

规则：
- 配置、能力、接口契约和分区完整性问题应显式失败；
- 样本级信号降级由 signals 模块返回 mask 和原因计数，不在 core 中决定。
"""


class RecDistillError(Exception):
    """项目公共异常基类。"""


class ConfigError(RecDistillError, ValueError):
    """配置缺失、类型错误、继承无法展开或配置组合不合法。"""


class CapabilityError(ConfigError):
    """模型、损失、存储或后端能力未注册或不受支持。"""


class ContractError(RecDistillError, ValueError):
    """公共 batch、模型输出或损失输出的结构契约不满足。"""


class DataError(RecDistillError):
    """数据生产、校验或提交失败。"""


class SignalError(RecDistillError):
    """信号生产、存储、提交或分区级读取失败。"""


class BackendUnavailableError(RecDistillError):
    """请求的后端、设备或依赖不可用。"""
