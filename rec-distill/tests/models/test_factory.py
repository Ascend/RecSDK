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

"""rec_distill.models.factory 的最小粒度参数化单元测试。"""

from __future__ import annotations

from typing import Any

import pytest
from torch import nn

from rec_distill.core.registry import Registry
from rec_distill.core.errors import CapabilityError, ConfigError
from rec_distill.models.factory import ModelFactory
from rec_distill.models.adapters.hstu.config import HSTUConfig


class RecordingBackend:
    """记录 prepare_model 调用并返回标记结果的后端替身。"""

    def __init__(self) -> None:
        self.calls: list = []

    def prepare_model(self, model: nn.Module, config: Any = None) -> Any:
        self.calls.append((model, config))
        return ("prepared", model)


def make_hstu_config(**overrides: Any) -> HSTUConfig:
    parameters = {
        "model_type": "hstu",
        "role": "student",
        "upstream_commit": "a" * 40,
        "config_version": "test-v1",
        "max_sequence_len": 4,
        "max_output_len": 0,
        "num_blocks": 1,
        "num_heads": 1,
        "embedding_dim": 4,
        "dqk": 4,
        "dv": 4,
        "num_embeddings": 128,
        "padding_idx": 0,
        "normalization": "softmax_rel_bias",
        "linear_config": "uvqk",
        "linear_activation": "none",
        "linear_dropout_rate": 0.0,
        "attn_dropout_rate": 0.0,
        "enable_relative_attention_bias": False,
        "concat_ua": False,
        "input_dropout_rate": 0.0,
        "user_embedding_norm": "l2_norm",
        "output_norm_eps": 1e-6,
        "compute_dtype": "float32",
        "verbose": False,
        "precision_mode": False,
    }
    parameters.update(overrides)
    return HSTUConfig(**parameters)


def make_toy_factory() -> ModelFactory:
    registry = Registry[nn.Module, Any]("模型")
    factory = ModelFactory(registry)
    factory.register("toy", lambda config: nn.Linear(2, 2))
    return factory


def test_default_factory_registers_hstu() -> None:
    factory = ModelFactory()

    assert factory.names == ("hstu",)


def test_custom_registry_disables_default_registration() -> None:
    factory = ModelFactory(Registry[nn.Module, Any]("模型"))

    assert factory.names == ()


def test_register_appends_sorted_names() -> None:
    factory = make_toy_factory()
    factory.register("another", lambda config: nn.Linear(1, 1))

    assert factory.names == ("another", "toy")


def test_register_rejects_duplicate_without_replace() -> None:
    factory = make_toy_factory()

    with pytest.raises(CapabilityError, match="已注册"):
        factory.register("toy", lambda config: nn.Linear(3, 3))


def test_register_replace_swaps_builder() -> None:
    factory = make_toy_factory()
    backend = RecordingBackend()
    replacement = nn.Linear(3, 3)
    factory.register("toy", lambda config: replacement, replace=True)

    result = factory.create({"model_type": "toy"}, backend)

    assert result == ("prepared", replacement)


def test_create_builds_model_and_delegates_to_backend() -> None:
    factory = make_toy_factory()
    backend = RecordingBackend()
    config = {"model_type": "toy", "hidden": 2}

    result = factory.create(config, backend)

    assert len(backend.calls) == 1
    model, received_config = backend.calls[0]
    assert isinstance(model, nn.Linear)
    assert received_config is config
    assert result == ("prepared", model)


def test_create_rejects_unknown_model_type() -> None:
    factory = make_toy_factory()

    with pytest.raises(CapabilityError, match="未知模型"):
        factory.create({"model_type": "missing"}, RecordingBackend())


def test_get_model_type_reads_hstu_config() -> None:
    assert ModelFactory._get_model_type(make_hstu_config()) == "hstu"


@pytest.mark.parametrize("model_type", ["toy", " hstu "])
def test_get_model_type_reads_mapping(model_type: str) -> None:
    assert ModelFactory._get_model_type({"model_type": model_type}) == model_type


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"model_type": ""},
        {"model_type": "   "},
        {"model_type": 1},
        {"model_type": None},
        ["model_type"],
        object(),
    ],
)
def test_get_model_type_rejects_invalid_config(config: Any) -> None:
    with pytest.raises(ConfigError):
        ModelFactory._get_model_type(config)


@pytest.mark.parametrize(
    ("name", "builder", "expected_error"),
    [
        ("  ", lambda config: nn.Linear(1, 1), ValueError),
        ("toy", "not-callable", TypeError),
    ],
)
def test_register_validates_name_and_builder(
    name: str,
    builder: Any,
    expected_error: type[Exception],
) -> None:
    factory = make_toy_factory()

    with pytest.raises(expected_error):
        factory.register(name, builder)
