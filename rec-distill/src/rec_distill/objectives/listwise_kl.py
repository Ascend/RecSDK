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

"""固定有序候选上的事件级 ListwiseKL 蒸馏。"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from rec_distill.core.validation import require_finite_number
from rec_distill.core.errors import ConfigError, ContractError
from rec_distill.core.types import LossResult, ModelOutput, SignalBatch, TrainBatch


def _validate_temperature(temperature: float) -> float:
    value = float(require_finite_number(
        "listwise_kl.temperature",
        temperature,
        minimum=0,
        include_minimum=False,
        error_type=ConfigError,
    ))
    if not math.isfinite(value * value):
        raise ConfigError("listwise_kl.temperature 的平方必须是有限数")
    return value


def _listwise_kl_distillation(
    student_logits: Tensor,
    teacher_logits: Tensor,
    mask: Tensor,
    *,
    temperature: float,
) -> LossResult:
    """返回候选维 KL 的事件和，以及有效蒸馏事件数。"""
    if not isinstance(student_logits, Tensor) or student_logits.ndim != 2:
        raise ContractError("ListwiseKL student_logits 必须是 [B_event,C] Tensor")
    if not isinstance(teacher_logits, Tensor) or teacher_logits.ndim != 2:
        raise ContractError("ListwiseKL teacher_logits 必须是 [B_event,C] Tensor")
    if student_logits.shape != teacher_logits.shape:
        raise ContractError(
            "ListwiseKL 要求学生和教师 logits 的shape必须相同，实际为 "
            f"{tuple(student_logits.shape)} 与 {tuple(teacher_logits.shape)}"
        )
    if student_logits.size(1) == 0:
        raise ContractError("ListwiseKL 候选数必须大于 0")
    if (
        not isinstance(mask, Tensor)
        or mask.dtype != torch.bool
        or mask.shape != (student_logits.size(0),)
    ):
        raise ContractError("ListwiseKL mask 必须是 [B_event] bool Tensor")
    if student_logits.device != teacher_logits.device or mask.device != student_logits.device:
        raise ContractError("ListwiseKL student_logits、teacher_logits、mask 必须位于同一设备")

    if not mask.any().item():   # mask.any().item(): 全部无效时返回False, 至少有一个有效时返回True
        # 全部样本无效时返回与学生 logits 同设备的零标量，并保留计算图。
        return LossResult(
            loss_sum=student_logits.float().sum() * 0.0,
            valid_count=0,
        )

    # 1. 筛选有效样本
    selected_student = student_logits[mask].float()
    selected_teacher = teacher_logits[mask].float()
    if not torch.isfinite(selected_teacher.detach()).all().item():
        raise ContractError("ListwiseKL teacher_logits 包含 NaN 或 Inf")

    # 2. 温度缩放
    # 直接在 logits 上除以 temperature，比先 softmax 再处理更高效且数值更稳定
    student_logits_scaled = selected_student / temperature
    teacher_logits_scaled = selected_teacher / temperature

    # 3. 计算 log-probabilities
    student_log_probs = F.log_softmax(student_logits_scaled, dim=-1)
    teacher_log_probs = F.log_softmax(teacher_logits_scaled, dim=-1)

    # 4. 计算 KL 散度
    teacher_probs = teacher_log_probs.exp()
    per_event = F.kl_div(
        student_log_probs,
        teacher_probs,
        reduction="none",
    ).sum(dim=-1)
    return LossResult(
        loss_sum=per_event.sum() * (temperature ** 2),
        valid_count=int(selected_student.size(0)),
    )


def listwise_kl_distillation(
    student_logits: Tensor,
    teacher_logits: Tensor,
    mask: Tensor,
    *,
    temperature: float,
) -> LossResult:
    return _listwise_kl_distillation(
        student_logits,
        teacher_logits,
        mask,
        temperature=_validate_temperature(temperature),
    )


class ListwiseKLLoss:
    """SKD 的列表蒸馏项；真实标签损失由另一个 Objective 独立计算。"""

    name = "listwise_kl"

    def __init__(self, *, temperature: float) -> None:
        self.temperature = _validate_temperature(temperature)

    def compute(
        self,
        batch: TrainBatch,
        model_output: ModelOutput,
        signals: SignalBatch | None,
    ) -> LossResult:
        if signals is None:
            raise ContractError("ListwiseKLLoss.compute 要求提供 SignalBatch")
        student_logits = model_output.candidate_logits
        if student_logits.shape != batch.candidates.item_ids.shape:
            raise ContractError(
                "ListwiseKL 学生 logits 形状必须与 candidates.item_ids 一致"
            )
        return _listwise_kl_distillation(
            student_logits,
            signals.teacher_logits,
            signals.mask,
            temperature=self.temperature,
        )
