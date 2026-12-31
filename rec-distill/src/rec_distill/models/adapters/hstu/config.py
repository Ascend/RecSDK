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

"""HSTU 配置校验与上游构造参数映射。"""

from __future__ import annotations

import re
import math
from typing import Any
from functools import partial
from collections.abc import Mapping
from dataclasses import dataclass, fields

from rec_distill.core.errors import ConfigError
from rec_distill.core.validation import (
    require_choice,
    require_finite_number,
    require_int,
    require_non_empty_string,
)


_NORMALIZATION_TO_UPSTREAM = {
    "rel_attn_bias": "hstu_rel_bias",
    "rel_bias": "rel_bias",
    "hstu_rel_bias": "hstu_rel_bias",
    "softmax_rel_bias": "softmax_rel_bias",
}


_require_int = partial(require_int, error_type=ConfigError)
_require_non_empty_string = partial(require_non_empty_string, error_type=ConfigError)
_require_choice = partial(require_choice, error_type=ConfigError)


def _require_rate(name: str, value: Any) -> None:
    require_finite_number(
        name,
        value,
        minimum=0.0,
        maximum=1.0,
        include_maximum=False,
        error_type=ConfigError,
    )


@dataclass(frozen=True)
class HSTUConfig:
    """
    一份完整的 HSTU 结构声明；所有字段显式来自 recipe。

    num_embeddings 表示 Embedding 表总行数，包含 padding 行。
    对保留原始 movie_id 的全量词表，通常设置为 max_item_id + 1。
    """

    # 身份与版本
    model_type: str
    role: str
    upstream_commit: str
    config_version: str

    # 序列结构。
    max_sequence_len: int   # 200
    max_output_len: int     # 11
    num_blocks: int     # HSTU Block块数
    num_heads: int
    embedding_dim: int  # dqk * num_heads，item_embedding维度
    dqk: int    # attention_dim
    dv: int     # linear_dim
    num_embeddings: int  # max_item_id + 1, 表示物品表数量，包含padding值
    padding_idx: int    # padding用padding_idx填充

    # HSTU Block 参数。
    normalization: str  # "rel_bias"
    linear_config: str  # 'uvqk'
    linear_activation: str  # 'silu' or 'none'
    linear_dropout_rate: float  # 0.2, Linear层dropout
    attn_dropout_rate: float    # 0.2, 没使用
    enable_relative_attention_bias: bool
    concat_ua: bool

    # 输入、输出与数值配置。
    input_dropout_rate: float
    user_embedding_norm: str
    output_norm_eps: float
    compute_dtype: str

    # 调试相关
    verbose: bool   # 控制打印模型信息
    precision_mode: bool    # 调试精度模式；仅保证支持该开关的 HSTU 内部参数使用常数初始化

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require_choice("model_type", self.model_type, {"hstu"})
        _require_choice("role", self.role, {"teacher", "student"})

        _require_non_empty_string("upstream_commit", self.upstream_commit)
        if re.fullmatch(r"[0-9a-fA-F]{40}", self.upstream_commit) is None:
            raise ConfigError(
                "upstream_commit 必须是完整的 40 位 Git commit SHA"
            )
        _require_non_empty_string("config_version", self.config_version)

        # num_embeddings 包含 padding，因此至少为 2；当前上游固定 padding_idx=0。
        _require_int("num_embeddings", self.num_embeddings, minimum=2)
        _require_int("padding_idx", self.padding_idx, minimum=0)
        if self.padding_idx != 0:
            raise ConfigError("当前上游 HSTU 输入预处理固定要求 padding_idx=0")
        _require_int("max_output_len", self.max_output_len, minimum=0)

        for name in (
            "num_blocks",
            "embedding_dim",
            "max_sequence_len",
            "num_heads",
            "dqk",
            "dv",
        ):
            _require_int(name, getattr(self, name), minimum=1)

        _require_choice(
            "normalization",
            self.normalization,
            _NORMALIZATION_TO_UPSTREAM,
        )
        _require_choice("linear_config", self.linear_config, {"uvqk"})
        _require_choice(
            "linear_activation",
            self.linear_activation,
            {"silu", "none"},
        )
        _require_choice(
            "user_embedding_norm",
            self.user_embedding_norm,
            {"l2_norm", "layer_norm"},
        )
        _require_choice(
            "compute_dtype",
            self.compute_dtype,
            {"float32", "float16", "bfloat16"},
        )

        for name in (
            "linear_dropout_rate",
            "attn_dropout_rate",
            "input_dropout_rate",
        ):
            _require_rate(name, getattr(self, name))

        for name in ("enable_relative_attention_bias", "concat_ua"):
            if not isinstance(getattr(self, name), bool):
                raise ConfigError(f"{name} 必须是 bool")

        if (
            isinstance(self.output_norm_eps, bool)
            or not isinstance(self.output_norm_eps, (int, float))
            or not math.isfinite(self.output_norm_eps)
            or self.output_norm_eps <= 0
        ):
            raise ConfigError("output_norm_eps 必须是有限正数")

        if (
            self.normalization != "softmax_rel_bias"
            and not self.enable_relative_attention_bias
        ):
            raise ConfigError(
                "rel_attn_bias／rel_bias 路径必须启用相对注意力偏置"
            )

    @classmethod
    def from_recipe(cls, config: Mapping[str, Any]) -> "HSTUConfig":
        if not isinstance(config, Mapping):
            raise ConfigError("模型配置必须是 Mapping")
        allowed = {field.name for field in fields(cls)}
        unknown = sorted(set(config) - allowed)
        if unknown:
            raise ConfigError(f"未知 HSTU 配置字段：{unknown}")
        try:
            return cls(**dict(config))
        except TypeError as exc:
            raise ConfigError(f"HSTU 配置不完整：{exc}") from exc

    def to_hstu_kwargs(self) -> dict[str, Any]:
        """返回官方 HSTU.__init__ 的结构参数，不包含三个组合模块。"""
        return {
            "max_sequence_len": self.max_sequence_len,
            "max_output_len": self.max_output_len,
            "embedding_dim": self.embedding_dim,
            "num_blocks": self.num_blocks,
            "num_heads": self.num_heads,
            "linear_dim": self.dv,
            "attention_dim": self.dqk,
            "normalization": _NORMALIZATION_TO_UPSTREAM[self.normalization],
            "linear_config": self.linear_config,
            "linear_activation": self.linear_activation,
            "linear_dropout_rate": self.linear_dropout_rate,
            "attn_dropout_rate": self.attn_dropout_rate,
            "enable_relative_attention_bias": (
                self.enable_relative_attention_bias
            ),
            "concat_ua": self.concat_ua,
            "verbose": self.verbose,
            "precision_mode": self.precision_mode,
        }