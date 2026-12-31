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

"""跨目录公共数据类型。

统一约定：
1. padding_mask=True 表示 padding，False 表示有效事件；
2. 学生 TrainBatch 的每一行对应一个 event_id 目标及其历史；
3. 教师 UserSequenceBatch 的每一行对应一个 user_id 序列，行内可有多个目标；
4. allowed_mask=True 表示允许注意力连接，False 表示屏蔽；
5. user_id 和 event_id 是组织、审计及对齐键，不是模型特征。

这些类型只描述结构和纯结构校验，不执行文件 IO、设备迁移或模型计算。
"""

from __future__ import annotations

from typing import TypeAlias
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from torch import Tensor

from rec_distill.core.errors import ContractError
from rec_distill.core.tensor_validation import (
    require_same_shape as require_same_tensor_shape,
    require_tensor,
)


def _require_2d(name: str, value: Tensor) -> None:
    require_tensor(name, value, ndim=2, error_type=ContractError)


def _require_bool(name: str, value: Tensor) -> None:
    require_tensor(name, value, dtype=torch.bool, error_type=ContractError)


def _require_same_shape(
    first_name: str,
    first: Tensor,
    second_name: str,
    second: Tensor,
) -> None:
    require_same_tensor_shape(
        {first_name: first, second_name: second},
        error_type=ContractError,
    )


@dataclass(frozen=True)
class HistoryBatch:
    """event 粒度历史输入：第 b 行是一个目标事件的可见历史。

    item_ids 保留原始物品 ID，0 只表示 padding。有效历史左对齐，右侧 padding。
    history_hashes 的长度必须等于 B，仅用于审计和对齐。
    """

    item_ids: Tensor
    event_times: Tensor
    padding_mask: Tensor
    labels: Tensor
    history_hashes: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_2d("HistoryBatch.item_ids", self.item_ids)

        for name in ("event_times", "labels", "padding_mask"):
            value = getattr(self, name)
            _require_same_shape(
                "HistoryBatch.item_ids",
                self.item_ids,
                f"HistoryBatch.{name}",
                value,
            )

        _require_bool("HistoryBatch.padding_mask", self.padding_mask)
        if self.item_ids.size(0) != len(self.history_hashes):
            raise ContractError(
                "HistoryBatch.history_hashes 长度必须等于 batch size"
            )


@dataclass(frozen=True)
class CandidateBatch:
    """固定候选：第 j 列始终对应 item_ids[:,j]，不得在模型内重排。"""

    item_ids: Tensor
    positive_index: Tensor
    candidate_order_hashes: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_2d("CandidateBatch.item_ids", self.item_ids)
        batch_size, candidate_count = self.item_ids.shape
        if candidate_count <= 0:
            raise ContractError("CandidateBatch 至少需要一个候选")
        positive_index = require_tensor(
            "CandidateBatch.positive_index",
            self.positive_index,
            ndim=1,
            dtype=torch.long,
            error_type=ContractError,
        )
        if positive_index.shape != (batch_size,):
            raise ContractError(
                "CandidateBatch.positive_index 必须为 [B]"
            )
        if ((positive_index < 0) | (positive_index >= candidate_count)).any().item():
            raise ContractError(
                f"CandidateBatch.positive_index 必须位于 [0, {candidate_count})"
            )
        if len(self.candidate_order_hashes) != batch_size:
            raise ContractError(
                "CandidateBatch.candidate_order_hashes 长度必须等于 B"
            )


@dataclass(frozen=True)
class TrainBatch:
    """学生训练 batch：B=B_event，一行只对应一个目标事件。

    hard_labels 供 BCE 等任务使用；列表 CE 使用 candidates.positive_index。
    """

    history: HistoryBatch
    candidates: CandidateBatch
    hard_labels: Tensor | None
    event_ids: tuple[str, ...]
    task_id: str    # 说明样本做什么预测任务
    view_id: str    # 说明batch的粒度

    def __post_init__(self) -> None:
        batch_size = self.history.item_ids.size(0)
        if self.candidates.item_ids.size(0) != batch_size:
            raise ContractError(
                "TrainBatch 的历史与候选 batch size 不一致"
            )
        if len(self.event_ids) != batch_size:
            raise ContractError("TrainBatch.event_ids 长度必须等于 B_event")
        if not self.task_id or not self.view_id:
            raise ContractError("TrainBatch.task_id/view_id 不能为空")
        if (
            self.hard_labels is not None
            and self.hard_labels.size(0) != batch_size
        ):
            raise ContractError(
                "TrainBatch.hard_labels 的第一维必须等于 B_event"
            )


@dataclass(frozen=True)
class UserSequenceBatch:
    """教师官方自回归训练输入：B=B_user，每行一个用户序列。

    item_ids 保留原始物品 ID，0 只表示 padding。
    有效事件左对齐，右侧 padding；padding_mask=True 表示 padding。

    普通因果 mask 和错位自回归目标由官方 HSTU 训练链路处理。
    target_mask[i] 表示 item_ids[i] 是否作为上一位置的有效监督标签；
    首位置和 padding 位置必须为 False，False 不限制历史可见性。
    user_ids 仅用于组织 batch 和审计，不作为模型特征。
    """

    user_ids: tuple[str, ...]
    item_ids: Tensor
    event_times: Tensor
    padding_mask: Tensor
    labels: Tensor
    target_mask: Tensor

    def __post_init__(self) -> None:
        _require_2d("UserSequenceBatch.item_ids", self.item_ids)
        batch_size = self.item_ids.size(0)

        for name in ("event_times", "padding_mask", "labels", "target_mask"):
            value = getattr(self, name)
            _require_same_shape(
                "UserSequenceBatch.item_ids",
                self.item_ids,
                f"UserSequenceBatch.{name}",
                value,
            )

        _require_bool(
            "UserSequenceBatch.padding_mask",
            self.padding_mask,
        )
        _require_bool(
            "UserSequenceBatch.target_mask",
            self.target_mask,
        )
        if len(self.user_ids) != batch_size:
            raise ContractError(
                "UserSequenceBatch.user_ids 长度必须等于 B_user"
            )


@dataclass
class ModelOutput:
    """统一候选打分输出，logits 不预先 softmax 或 sigmoid。"""

    candidate_logits: Tensor
    # 对当前事件的严格历史编码得到 [B,D] 查询／状态向量，用于候选相似度计算。
    history_vector: Tensor | None = None
    extras: dict[str, Tensor] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_2d("ModelOutput.candidate_logits", self.candidate_logits)
        batch_size = self.candidate_logits.size(0)
        if (
            self.history_vector is not None
            and (
                self.history_vector.ndim != 2
                or self.history_vector.size(0) != batch_size
            )
        ):
            raise ContractError("ModelOutput.history_vector 必须为 [B,D]")


@dataclass
class LossResult:
    """损失之和及该损失自己的有效数，由 trainer 分别归一化。"""

    loss_sum: Tensor
    valid_count: Tensor | int

    def __post_init__(self) -> None:
        if not isinstance(self.loss_sum, Tensor):
            raise ContractError("LossResult.loss_sum 必须是 Tensor")
        if self.loss_sum.ndim != 0:
            raise ContractError("LossResult.loss_sum 必须是标量")
        if isinstance(self.valid_count, Tensor):
            if self.valid_count.ndim != 0:
                raise ContractError(
                    "LossResult.valid_count Tensor 必须是标量"
                )
        elif isinstance(self.valid_count, bool) or not isinstance(
            self.valid_count, int
        ):
            raise ContractError(
                "LossResult.valid_count 必须是标量 Tensor 或 int"
            )
        elif self.valid_count < 0:
            raise ContractError("LossResult.valid_count 不能为负数")


@dataclass(frozen=True)
class SignalKey:
    """信号唯一关联键；教师版本是键的一部分。"""

    namespace: str  # 标记生成信号的数据集
    event_id: str
    task_id: str
    view_id: str
    teacher_version: str

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not isinstance(value, str) or not value.strip():
                raise ContractError(f"SignalKey.{name} 不能为空")


@dataclass(frozen=True)
class SignalRecord:
    """一条教师信号；schema、dtype、温度等合法性由 signals/schema 校验。"""

    schema_version: str
    key: SignalKey
    checkpoint_sha256: str
    teacher_train_start: int
    teacher_train_end: int
    teacher_label_cutoff: int
    event_time: int
    feature_cutoff: int
    label_available_time: int
    history_hash: str
    candidate_ids: tuple[int, ...]
    candidate_order_hash: str
    signal_type: str
    dtype: str
    shape: tuple[int, ...]  # 信号shape必须与values.shape一致
    temperature_applied: float
    values: Tensor
    commit_id: str | None = None

    def __post_init__(self) -> None:
        if not self.schema_version:
            raise ContractError("SignalRecord.schema_version 不能为空")
        if not self.candidate_ids:
            raise ContractError("SignalRecord.candidate_ids 不能为空")
        if not isinstance(self.values, Tensor):
            raise ContractError("SignalRecord.values 必须是 Tensor")
        if tuple(self.values.shape) != self.shape:
            raise ContractError(
                "SignalRecord.shape 必须与 values.shape 一致"
            )


@dataclass(frozen=True)
class SignalBatch:
    """与学生 event batch 对齐的信号。

    records、teacher_logits 和 mask 的第一维均为 B_event。
    records[b]=None 表示该样本无可用记录；mask[b]=False 表示关闭蒸馏项。

    reason_counts = {
        "missing": 1,
        "history_hash_mismatch": 1,
        "candidate_order_hash_mismatch": 1,
    }
    """

    records: tuple[SignalRecord | None, ...]
    teacher_logits: Tensor
    mask: Tensor    # True: 该行教师信号有效，参与蒸馏损失计算
    reason_counts: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_2d("SignalBatch.teacher_logits", self.teacher_logits)
        batch_size = self.teacher_logits.size(0)
        if len(self.records) != batch_size:
            raise ContractError("SignalBatch.records 长度必须等于 B_event")
        if self.mask.shape != (batch_size,):
            raise ContractError("SignalBatch.mask 必须为 [B_event]")
        _require_bool("SignalBatch.mask", self.mask)
        if any(count < 0 for count in self.reason_counts.values()):
            raise ContractError("SignalBatch.reason_counts 不能包含负数")


@dataclass(frozen=True)
class CommitInfo:
    """一个已提交信号分区的公共摘要。"""

    commit_id: str  # 本次信号提交的全局唯一标识
    partition: str  # 属于哪个数据集、阶段或教师版本
    record_count: int   # SignalRecord 条数
    manifest_sha256: str

    def __post_init__(self) -> None:
        if not self.commit_id or not self.partition:
            raise ContractError("CommitInfo.commit_id/partition 不能为空")
        if self.record_count < 0:
            raise ContractError("CommitInfo.record_count 不能为负数")
        if not self.manifest_sha256:
            raise ContractError("CommitInfo.manifest_sha256 不能为空")


SignalReader: TypeAlias = Sequence[SignalRecord]
