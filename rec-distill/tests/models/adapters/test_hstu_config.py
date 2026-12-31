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

"""rec_distill.models.adapters.hstu.config 的最小粒度参数化单元测试。"""

from __future__ import annotations

from typing import Any

import pytest

from rec_distill.core.errors import ConfigError
from rec_distill.models.adapters.hstu.config import HSTUConfig


def make_config(**overrides: Any) -> HSTUConfig:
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


def make_recipe(**overrides: Any) -> dict:
    recipe = {
        field: getattr(make_config(), field)
        for field in HSTUConfig.__dataclass_fields__
    }
    recipe.update(overrides)
    return recipe


@pytest.mark.parametrize("role", ["teacher", "student"])
def test_config_accepts_valid_roles(role: str) -> None:
    assert make_config(role=role).role == role


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"model_type": "other"}, "model_type 仅支持"),
        ({"role": "inference"}, "role 仅支持"),
        ({"upstream_commit": ""}, "upstream_commit 必须是非空字符串"),
        ({"upstream_commit": "abc123"}, "40 位 Git commit SHA"),
        ({"upstream_commit": "g" * 40}, "40 位 Git commit SHA"),
        ({"config_version": " "}, "config_version 必须是非空字符串"),
        ({"num_embeddings": 1}, "num_embeddings 必须是>= 2 的整数"),
        ({"padding_idx": -1}, "padding_idx 必须是>= 0 的整数"),
        ({"padding_idx": 1}, "padding_idx=0"),
        ({"max_output_len": -1}, "max_output_len 必须是>= 0 的整数"),
        ({"num_blocks": 0}, "num_blocks 必须是>= 1 的整数"),
        ({"embedding_dim": 0}, "embedding_dim 必须是>= 1 的整数"),
        ({"max_sequence_len": 0}, "max_sequence_len 必须是>= 1 的整数"),
        ({"num_heads": 0}, "num_heads 必须是>= 1 的整数"),
        ({"dqk": 0}, "dqk 必须是>= 1 的整数"),
        ({"dv": 0}, "dv 必须是>= 1 的整数"),
        ({"normalization": "other"}, "normalization 仅支持"),
        ({"linear_config": "other"}, "linear_config 仅支持"),
        ({"linear_activation": "gelu"}, "linear_activation 仅支持"),
        ({"user_embedding_norm": "other"}, "user_embedding_norm 仅支持"),
        ({"compute_dtype": "float64"}, "compute_dtype 仅支持"),
        ({"linear_dropout_rate": 1.0}, "linear_dropout_rate 必须是位于"),
        ({"linear_dropout_rate": -0.1}, "linear_dropout_rate 必须是位于"),
        ({"attn_dropout_rate": 1.0}, "attn_dropout_rate 必须是位于"),
        ({"input_dropout_rate": float("nan")}, "input_dropout_rate 必须是位于"),
        ({"enable_relative_attention_bias": 1, "normalization": "softmax_rel_bias"}, "enable_relative_attention_bias 必须是 bool"),
        ({"concat_ua": 0}, "concat_ua 必须是 bool"),
        ({"output_norm_eps": 0.0}, "output_norm_eps 必须是有限正数"),
        ({"output_norm_eps": -1e-6}, "output_norm_eps 必须是有限正数"),
        ({"output_norm_eps": True}, "output_norm_eps 必须是有限正数"),
        ({"output_norm_eps": float("inf")}, "output_norm_eps 必须是有限正数"),
        (
            {"normalization": "rel_bias", "enable_relative_attention_bias": False},
            "必须启用相对注意力偏置",
        ),
    ],
)
def test_config_rejects_invalid_values(overrides: dict, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        make_config(**overrides)


@pytest.mark.parametrize(
    "normalization",
    ["rel_attn_bias", "rel_bias", "hstu_rel_bias"],
)
def test_config_requires_relative_attention_bias_for_bias_paths(
    normalization: str,
) -> None:
    config = make_config(
        normalization=normalization,
        enable_relative_attention_bias=True,
    )

    assert config.normalization == normalization
    assert config.enable_relative_attention_bias is True


@pytest.mark.parametrize(
    ("normalization", "upstream"),
    [
        ("rel_attn_bias", "hstu_rel_bias"),
        ("rel_bias", "rel_bias"),
        ("hstu_rel_bias", "hstu_rel_bias"),
        ("softmax_rel_bias", "softmax_rel_bias"),
    ],
)
def test_to_hstu_kwargs_maps_normalization(normalization: str, upstream: str) -> None:
    config = make_config(
        normalization=normalization,
        enable_relative_attention_bias=normalization != "softmax_rel_bias",
    )

    kwargs = config.to_hstu_kwargs()

    assert kwargs["normalization"] == upstream


def test_to_hstu_kwargs_returns_structure_parameters() -> None:
    config = make_config(max_output_len=2, verbose=True)

    kwargs = config.to_hstu_kwargs()

    assert kwargs == {
        "max_sequence_len": 4,
        "max_output_len": 2,
        "embedding_dim": 4,
        "num_blocks": 1,
        "num_heads": 1,
        "linear_dim": config.dv,
        "attention_dim": config.dqk,
        "normalization": "softmax_rel_bias",
        "linear_config": "uvqk",
        "linear_activation": "none",
        "linear_dropout_rate": 0.0,
        "attn_dropout_rate": 0.0,
        "enable_relative_attention_bias": False,
        "concat_ua": False,
        "verbose": True,
        "precision_mode": False,
    }
    # 三个组合模块与词表参数不属于 HSTU.__init__ 结构参数。
    assert "num_embeddings" not in kwargs
    assert "input_dropout_rate" not in kwargs
    assert "user_embedding_norm" not in kwargs


def test_from_recipe_roundtrip() -> None:
    recipe = make_recipe(role="teacher")

    config = HSTUConfig.from_recipe(recipe)

    assert isinstance(config, HSTUConfig)
    assert config.role == "teacher"
    assert config.to_hstu_kwargs() == make_config(role="teacher").to_hstu_kwargs()


def test_from_recipe_rejects_non_mapping() -> None:
    with pytest.raises(ConfigError, match="模型配置必须是 Mapping"):
        HSTUConfig.from_recipe([("model_type", "hstu")])


def test_from_recipe_rejects_unknown_fields() -> None:
    with pytest.raises(ConfigError, match="未知 HSTU 配置字段"):
        HSTUConfig.from_recipe(make_recipe(unknown_field=1))


def test_from_recipe_rejects_missing_fields() -> None:
    recipe = make_recipe()
    del recipe["num_heads"]

    with pytest.raises(ConfigError, match="HSTU 配置不完整"):
        HSTUConfig.from_recipe(recipe)
