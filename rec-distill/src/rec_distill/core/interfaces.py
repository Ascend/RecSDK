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

"""跨模块公共接口，只依赖 core/types。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from torch import Tensor

from rec_distill.core.types import (
    CommitInfo,
    HistoryBatch,
    LossResult,
    ModelOutput,
    SignalBatch,
    SignalReader,
    SignalRecord,
    TrainBatch,
)


@runtime_checkable
class RecommendationModel(Protocol):
    """推荐模型契约。"""

    def score_candidates(
        self,
        history: HistoryBatch,
        candidate_ids: Tensor,
    ) -> Tensor:
        """返回 [B_event,N_candidate] 原始 logits，与 candidate_ids 一一对应。"""
        ...

    def encode_history(self, history: HistoryBatch) -> Tensor:
        """返回 [B_event,D] 历史向量。"""
        ...

    def forward(
        self,
        history: HistoryBatch,
        candidate_ids: Tensor,
    ) -> ModelOutput:
        """
        统一训练、信号生产与评测入口。

        ModelOutput(
            candidate_logits=logits,
            user_vector=history_vector,
            extras={},
        )
        """
        ...


@runtime_checkable
class Objective(Protocol):
    name: str

    def compute(
        self,
        batch: TrainBatch,
        model_output: ModelOutput,
        signals: SignalBatch | None,
    ) -> LossResult:
        """
        返回未除以 batch size 的损失之和及自身有效数。

        LossResult(
            loss_sum=...,
            valid_count=...,
        )
        """
        ...


@runtime_checkable
class SignalStore(Protocol):
    """信号分区写入、提交和只读打开契约。"""

    def write_partition(
        self,
        records: Sequence[SignalRecord],
        partition: str,
    ) -> None:
        """写入未提交分区；提交后的分区不可覆盖。"""
        ...

    def commit(
        self,
        partition: str,
        manifest: Mapping[str, Any],
    ) -> CommitInfo:
        """校验并原子提交，最后发布有效 manifest。"""
        ...

    def open_committed(self, commit_id: str) -> SignalReader:
        """只打开完整提交且校验通过的版本。"""
        ...


