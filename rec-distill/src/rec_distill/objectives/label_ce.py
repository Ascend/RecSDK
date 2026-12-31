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

"""固定候选上的单正例列表交叉熵。"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from rec_distill.core.errors import ContractError
from rec_distill.core.types import LossResult, ModelOutput, SignalBatch, TrainBatch


class LabelCELoss:
    """对 [B_event,C] logits 计算单正例列表交叉熵。

    candidates.positive_index 指向每行唯一真实正例；不读取 hard_labels，
    也不接收教师信号。返回 FP32 损失之和及有效 event 数，交由 Runner
    在单卡或 DDP 全局范围内归一化。
    """

    name = "label_ce"

    def compute(
        self,
        batch: TrainBatch,
        model_output: ModelOutput,
        signals: SignalBatch | None,
    ) -> LossResult:
        if signals is not None:
            raise ContractError("label_ce 只使用真实标签，不接收教师信号")

        logits = model_output.candidate_logits
        candidates = batch.candidates
        if logits.shape != candidates.item_ids.shape:
            raise ContractError(
                "label_ce candidate_logits 必须与 candidates.item_ids 形状一致："
                f"{tuple(logits.shape)} != {tuple(candidates.item_ids.shape)}"
            )

        positive_index = candidates.positive_index
        if positive_index.dtype != torch.long:
            raise ContractError("label_ce candidates.positive_index 必须是 int64 Tensor")
        candidate_count = logits.size(1)
        if bool(
            ((positive_index < 0) | (positive_index >= candidate_count)).any()
        ):
            raise ContractError("label_ce candidates.positive_index 超出固定候选范围")

        # 在 FP32 中计算 CE，避免 autocast 改变 logsumexp 和损失语义。
        losses = F.cross_entropy(
            logits.float(),
            positive_index,
            reduction="none",
        )
        return LossResult(
            loss_sum=losses.sum(),
            valid_count=logits.size(0),
        )