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

"""使用冻结推荐模型批量生产固定候选原始 logits。"""

from __future__ import annotations

from typing import Any
from collections.abc import Mapping

import torch
from torch import Tensor

from rec_distill.backends.base import Backend
from rec_distill.core.errors import SignalError
from rec_distill.core.interfaces import RecommendationModel
from rec_distill.signals.schema import SignalSchemaValidator
from rec_distill.core.types import SignalKey, SignalRecord, TrainBatch


class SignalProducer:
    """把一个 TrainBatch 转换为未提交 SignalRecord 序列。

    TrainBatch 已同时包含严格历史、固定候选和事件键，因此不再另设一套
    samples/candidates 数据结构。event_metadata 按 event_id 提供目标事件
    时间、特征截止时间和标签可用时间。
    """

    def __init__(
        self,
        *,
        model: RecommendationModel,
        backend: Backend,
        namespace: str,
        checkpoint_sha256: str,
        teacher_train_start: int,
        teacher_train_end: int,
        teacher_label_cutoff: int,
        temperature_applied: float,
        validator: SignalSchemaValidator | None = None,
    ) -> None:
        if not namespace.strip():
            raise SignalError("信号 namespace 不能为空")
        self.model = model
        self.backend = backend
        self.namespace = namespace
        self.checkpoint_sha256 = checkpoint_sha256
        self.teacher_train_start = teacher_train_start
        self.teacher_train_end = teacher_train_end
        self.teacher_label_cutoff = teacher_label_cutoff
        self.temperature_applied = temperature_applied
        self.validator = validator or SignalSchemaValidator()

    def produce(
        self,
        samples: TrainBatch,
        teacher_version: str,
        *,
        event_metadata: Mapping[str, Mapping[str, Any]],    # 时间审计元数据，不参与模型计算，包括"event_time", "feature_cutoff", "label_available_time"
    ) -> tuple[SignalRecord, ...]:
        if not isinstance(samples, TrainBatch):
            raise SignalError("SignalProducer.samples 必须是 TrainBatch")
        if not teacher_version.strip():
            raise SignalError("teacher_version 不能为空")
        if not isinstance(event_metadata, Mapping):
            raise SignalError("event_metadata 必须是按 event_id 索引的 Mapping")
        if getattr(self.model, "training", False):
            raise SignalError("信号生产要求冻结模型处于 eval 模式")

        history = self.backend.to_device(samples.history)
        candidate_ids = self.backend.to_device(samples.candidates.item_ids)
        with torch.no_grad(), self.backend.autocast():
            logits = self.model.score_candidates(history, candidate_ids)
        if not isinstance(logits, Tensor) or logits.shape != candidate_ids.shape:
            actual = tuple(logits.shape) if isinstance(logits, Tensor) else type(logits)
            raise SignalError(
                f"教师 logits 与候选形状不符, "
                f"期望的教师 logits.shape是{candidate_ids.shape}, "
                f"实际是{actual}"
            )

        logits = logits.detach().float().cpu()
        if not bool(torch.isfinite(logits).all()):
            raise SignalError("教师 logits 包含 NaN 或无穷大")

        cpu_candidate_ids = samples.candidates.item_ids.detach().cpu()
        records: list[SignalRecord] = []
        for row, event_id in enumerate(samples.event_ids):
            metadata = event_metadata.get(event_id)
            if not isinstance(metadata, Mapping):
                raise SignalError(f"event={event_id!r} 缺少信号时间元数据")
            missing = {
                "event_time",
                "feature_cutoff",
                "label_available_time",
            } - set(metadata)
            if missing:
                raise SignalError(
                    f"event={event_id!r} 时间元数据缺少字段：{sorted(missing)}"
                )
            row_candidates = tuple(int(value) for value in cpu_candidate_ids[row].tolist())
            record = SignalRecord(
                schema_version=self.validator.schema_version,
                key=SignalKey(
                    namespace=self.namespace,
                    event_id=event_id,
                    task_id=samples.task_id,
                    view_id=samples.view_id,
                    teacher_version=teacher_version,
                ),
                checkpoint_sha256=self.checkpoint_sha256,
                event_time=metadata["event_time"],
                feature_cutoff=metadata["feature_cutoff"],
                label_available_time=metadata["label_available_time"],
                teacher_train_start=self.teacher_train_start,
                teacher_train_end=self.teacher_train_end,
                teacher_label_cutoff=self.teacher_label_cutoff,
                history_hash=samples.history.history_hashes[row],
                candidate_ids=row_candidates,
                candidate_order_hash=samples.candidates.candidate_order_hashes[row],
                signal_type=self.validator.signal_type,
                dtype=self.validator.dtype,
                shape=(len(row_candidates),),
                temperature_applied=self.temperature_applied,
                values=logits[row].clone(),
            )
            records.append(record)
        result = tuple(records)

        return result

