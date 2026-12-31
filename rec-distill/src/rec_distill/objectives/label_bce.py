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

"""固定候选上的候选级二元交叉熵。"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from rec_distill.core.errors import ContractError
from rec_distill.core.types import LossResult, ModelOutput, SignalBatch, TrainBatch


class LabelBCELoss:
    """使用 [B_event,C] hard_labels 计算 BCEWithLogits。

    hard_labels 是与固定候选逐位对齐的 0/1 标签；不读取 positive_index，
    也不接收教师信号。返回 FP32 损失之和及候选标签数，使 Runner 最终
    得到全局候选标签平均损失。
    """

    name = "label_bce"

    def compute(
        self,
        batch: TrainBatch,
        model_output: ModelOutput,
        signals: SignalBatch | None,
    ) -> LossResult:
        if signals is not None:
            raise ContractError("label_bce 只使用真实标签，不接收教师信号")

        logits = model_output.candidate_logits
        candidates = batch.candidates
        if logits.shape != candidates.item_ids.shape:
            raise ContractError(
                "label_bce candidate_logits 必须与 candidates.item_ids 形状一致："
                f"{tuple(logits.shape)} != {tuple(candidates.item_ids.shape)}"
            )

        hard_labels = batch.hard_labels
        if hard_labels is None:
            raise ContractError("label_bce 要求 TrainBatch.hard_labels 不能为 None")
        if hard_labels.shape != logits.shape:
            raise ContractError(
                "label_bce hard_labels 必须与 candidate_logits 形状一致："
                f"{tuple(hard_labels.shape)} != {tuple(logits.shape)}"
            )

        labels = hard_labels.float()
        if not bool(torch.isfinite(labels).all()):
            raise ContractError("label_bce hard_labels 不能包含 NaN 或无穷大")
        if not bool(((labels == 0) | (labels == 1)).all()):
            raise ContractError("label_bce hard_labels 只能包含 0 或 1")

        # 在 FP32 中计算 BCE，避免 autocast 改变损失语义。
        losses = F.binary_cross_entropy_with_logits(
            logits.float(),
            labels,
            reduction="none",
        )
        return LossResult(
            loss_sum=losses.sum(),
            valid_count=losses.numel(),
        )