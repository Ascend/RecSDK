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

"""官方 HSTU user 序列自回归训练目标适配。"""

from __future__ import annotations

import math
import importlib
from typing import Any
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from rec_distill.core.errors import ConfigError, ContractError
from rec_distill.core.types import LossResult, UserSequenceBatch
from rec_distill.models.adapters.hstu.adapter import HSTUAdapter
from rec_distill.models.upstream.hstu.autoregressive_losses import SampledSoftmaxLoss, InBatchNegativesSampler

@dataclass(frozen=True)
class HSTUTeacherObjectiveConfig:
    """官方 SampledSoftmax 与 rank-local in-batch 动态负例参数。"""

    num_negatives: int
    softmax_temperature: float = 1.0
    item_l2_norm: bool = False
    l2_norm_eps: float = 1e-6
    activation_checkpoint: bool = False

    def __post_init__(self) -> None:
        if (
            isinstance(self.num_negatives, bool)
            or not isinstance(self.num_negatives, int)
            or self.num_negatives <= 0
        ):
            raise ConfigError("teacher.num_negatives 必须是正整数")

        for name in ("softmax_temperature", "l2_norm_eps"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ConfigError(f"teacher.{name} 必须是有限正数")

        for name in ("item_l2_norm", "activation_checkpoint"):
            if not isinstance(getattr(self, name), bool):
                raise ConfigError(f"teacher.{name} 必须是 bool")


class HSTUAutoregressiveObjective:
    """把公共 user 序列 batch 转换为官方下一物品 SampledSoftmax 调用。

    官方 HSTU 使用自身因果 mask；当前路径不读取学生固定候选或严格历史索引。
    target_mask=True 且非 padding 的下一物品参与训练和动态负例构造。
    """

    def __init__(
        self,
        *,
        adapter: HSTUAdapter,
        autoregressive_loss: nn.Module,
        negatives_sampler: Any,
    ) -> None:
        if adapter.config.role != "teacher":
            raise ConfigError("HSTU 教师目标要求 role=teacher")
        self._adapter = adapter
        self._autoregressive_loss = autoregressive_loss
        self._negatives_sampler = negatives_sampler

    @classmethod
    def from_upstream(
        cls,
        adapter: HSTUAdapter,
        config: HSTUTeacherObjectiveConfig,
    ) -> "HSTUAutoregressiveObjective":
        """构造锁定接口对应的官方损失和 in-batch 负例采样器。"""
        autoregressive_loss = SampledSoftmaxLoss(
            num_to_sample=config.num_negatives,
            softmax_temperature=config.softmax_temperature,
            model=adapter.official_hstu,
            activation_checkpoint=config.activation_checkpoint,
        )
        negatives_sampler = InBatchNegativesSampler(
            l2_norm=config.item_l2_norm,
            l2_norm_eps=config.l2_norm_eps,
            dedup_embeddings=True,
        )
        return cls(
            adapter=adapter,
            autoregressive_loss=autoregressive_loss,
            negatives_sampler=negatives_sampler,
        )

    def compute(
        self,
        model: nn.Module,
        batch: UserSequenceBatch,
    ) -> LossResult:
        official_hstu = self._adapter.official_hstu
        # 有效前缀包含历史和 target；官方 history_lengths 不包含 target。
        past_lengths = (~batch.padding_mask).sum(
            dim=1,
            dtype=torch.int64,
        ) - 1   # [B]
        if bool((past_lengths <= 0).any()):
            raise ContractError("教师自回归训练要求每个用户至少一个历史事件")

        # 输入已包含 target 和 max_output_len 个额外输出位置，不再追加序列。
        past_ids = batch.item_ids
        event_times = batch.event_times
        if past_ids.size(1) != (
            self._adapter.config.max_sequence_len
            + self._adapter.config.max_output_len
        ):
            raise ContractError(
                "教师输入长度必须等于 max_sequence_len + max_output_len"
            )
        if batch.target_mask.size(1) > 0 and bool(batch.target_mask[:, 0].any()):
            raise ContractError("教师 target_mask 首位置必须全部为 False")
        if bool((batch.target_mask & batch.padding_mask).any()):
            raise ContractError("教师 target_mask 的 padding 位置必须为 False")

        input_embeddings = official_hstu.get_item_embeddings(past_ids)
        sequence_embeddings = model(
            past_lengths=past_lengths,
            past_ids=past_ids,
            past_embeddings=input_embeddings,
            past_payloads={"event_times": event_times},
        )
        if not isinstance(sequence_embeddings, Tensor) or sequence_embeddings.shape != (
            past_ids.size(0),
            past_ids.size(1),
            self._adapter.config.embedding_dim,
        ):
            actual = (
                tuple(sequence_embeddings.shape)
                if isinstance(sequence_embeddings, Tensor)
                else type(sequence_embeddings)
            )
            raise ContractError(
                "官方 HSTU.forward() 必须返回 [B,N,D]，"
                f"实际为 {actual}"
            )

        output_embeddings = sequence_embeddings[:, :-1, :]
        supervision_ids = past_ids[:, 1:]
        supervision_embeddings = input_embeddings[:, 1:, :]
        # target_mask 对齐物品位置；下一物品监督轴需要去掉首位置。
        supervision_weights = (
            batch.target_mask[:, 1:] & supervision_ids.ne(0)
        ).float()
        valid_count = supervision_weights.sum()

        if valid_count.item() == 0:
            # 保留与 DDP 前向相连的零损失，由 runner 在全局统一决定是否反传。
            return LossResult(
                loss_sum=sequence_embeddings.sum() * 0.0,
                valid_count=valid_count,
            )

        self._negatives_sampler.process_batch(
            ids=supervision_ids,
            presences=supervision_weights.bool(),
            embeddings=supervision_embeddings,
        )
        loss_mean, aux_losses = self._autoregressive_loss(
            lengths=past_lengths,
            output_embeddings=output_embeddings,
            supervision_ids=supervision_ids,
            supervision_embeddings=supervision_embeddings,
            supervision_weights=supervision_weights,
            negatives_sampler=self._negatives_sampler,
        )
        if aux_losses:
            raise ContractError("当前教师目标不支持未配置权重的官方辅助损失")
        if not isinstance(loss_mean, Tensor) or loss_mean.ndim != 0:
            raise ContractError("官方 SampledSoftmaxLoss 必须返回标量损失")

        # 官方损失除以本地有效目标数；公共训练循环统一使用损失之和。
        return LossResult(
            loss_sum=loss_mean.float() * valid_count,
            valid_count=valid_count,
        )
