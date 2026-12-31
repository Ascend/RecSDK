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

"""rec_distill.core.errors 的最小粒度单元测试。"""

import pytest

from rec_distill.core import errors


@pytest.mark.parametrize(
    ("error_type", "expected_parents"),
    [
        pytest.param(errors.RecDistillError, (Exception,), id="base"),
        pytest.param(errors.ConfigError, (errors.RecDistillError, ValueError), id="config"),
        pytest.param(errors.CapabilityError, (errors.ConfigError,), id="capability"),
        pytest.param(errors.ContractError, (errors.RecDistillError, ValueError), id="contract"),
        pytest.param(errors.DataError, (errors.RecDistillError,), id="data"),
        pytest.param(errors.SignalError, (errors.RecDistillError,), id="signal"),
        pytest.param(errors.BackendUnavailableError, (errors.RecDistillError,), id="backend"),
    ],
)
def test_error_types_have_expected_public_hierarchy(error_type, expected_parents):
    assert all(issubclass(error_type, parent) for parent in expected_parents)


@pytest.mark.parametrize(
    "error_type",
    [
        errors.RecDistillError,
        errors.ConfigError,
        errors.CapabilityError,
        errors.ContractError,
        errors.DataError,
        errors.SignalError,
        errors.BackendUnavailableError,
    ],
)
def test_error_instances_preserve_message(error_type):
    error = error_type("具体失败原因")

    assert str(error) == "具体失败原因"
    assert error.args == ("具体失败原因",)
