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

"""冻结教师的只读推理服务与批量候选评分适配。"""

from __future__ import annotations

from typing import Any
from dataclasses import asdict
from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn

from rec_distill.backends.base import Backend
from rec_distill.core.errors import ContractError
from rec_distill.core.hashing import canonical_hash
from rec_distill.data.candidates import TeacherScoreFn
from rec_distill.core.types import HistoryBatch, ModelOutput
from rec_distill.models.adapters.hstu.adapter import HSTUAdapter
from rec_distill.core.validation import require_int, require_same_length
from rec_distill.runtime.training.checkpoints import (
    TeacherCheckpoint,
    TeacherCheckpointStore,
)


class FrozenTeacher(nn.Module):
    """固定 eval、无梯度、只读版本元数据的固定候选教师服务入口。"""

    def __init__(
        self,
        *,
        model: HSTUAdapter,
        backend: Backend,
        checkpoint: TeacherCheckpoint,
    ) -> None:
        super().__init__()
        if checkpoint.kind != "frozen":
            raise ContractError("FrozenTeacher 要求 frozen checkpoint")
        self._model = model
        self._backend = backend
        self.checkpoint = checkpoint
        self.eval()
        for parameter in self._model.parameters():
            parameter.requires_grad_(False)

    # 从 frozen.pt 独立恢复冻结教师
    @classmethod
    def from_store(
        cls,
        *,
        model: HSTUAdapter,
        backend: Backend,
        store: TeacherCheckpointStore,
    ) -> "FrozenTeacher":
        checkpoint = store.read_info("frozen")
        payload = store.load_payload(checkpoint)
        if payload.get("model_config") != asdict(model.config):
            raise ContractError("冻结 checkpoint 模型结构与当前 HSTUConfig 不一致")
        model.load_state_dict(payload["model_state_dict"], strict=True) # 加载模型权重
        return cls(model=model, backend=backend, checkpoint=checkpoint)

    @property
    def is_frozen(self) -> bool:
        return not self._model.training and all(
            not parameter.requires_grad for parameter in self._model.parameters()
        )

    def train(self, mode: bool = True) -> "FrozenTeacher":
        if mode:
            raise ContractError("冻结教师不能切换到训练模式")
        super().train(False)
        return self

    def forward(
        self,
        history: HistoryBatch,
        candidate_ids: Tensor,
    ) -> ModelOutput:
        history = self._backend.to_device(history)
        candidate_ids = self._backend.to_device(candidate_ids)
        with torch.no_grad(), self._backend.autocast():
            output = self._model(history, candidate_ids)
        # 教师信号契约保存原始 FP32 logits；不在模型内 softmax 或排序。
        output.candidate_logits = output.candidate_logits.float()
        return output

    def score_candidates(
        self,
        history: HistoryBatch,
        candidate_ids: Tensor,
    ) -> Tensor:
        return self.forward(history, candidate_ids).candidate_logits

    def encode_history(self, history: HistoryBatch) -> Tensor:
        history = self._backend.to_device(history)
        with torch.no_grad(), self._backend.autocast():
            return self._model.encode_history(history)


def make_teacher_score_fn(
    frozen_teacher: FrozenTeacher,
    *,
    max_history_length: int,
) -> TeacherScoreFn:
    """将批量事件评分回调适配到 FrozenTeacher。"""
    require_int("max_history_length", max_history_length, minimum=1)

    def teacher_score_fn(
        events: Sequence[Mapping[str, Any]],
        histories: Sequence[Mapping[str, Any]],
        candidate_ids_batch: Sequence[Sequence[int]],
    ) -> Sequence[Sequence[float]]:
        batch_size = require_same_length({
            "events": events,
            "histories": histories,
            "candidate_ids_batch": candidate_ids_batch,
        })
        if batch_size == 0:
            return []

        del events

        history_item_rows: list[list[int]] = []
        history_time_rows: list[list[int]] = []
        history_label_rows: list[list[float]] = []
        history_hashes: list[str] = []
        batch_history_length = 0

        for history in histories:
            history_item_ids = [
                int(item_id)
                for item_id in history["history_item_ids"]
            ]
            history_event_times = [
                int(event_time)
                for event_time in history["history_event_times"]
            ]
            history_labels = [
                float(label)
                for label in history["history_labels"]
            ]

            require_same_length({
                "history_item_ids": history_item_ids,
                "history_event_times": history_event_times,
                "history_labels": history_labels,
            })

            history_item_ids = history_item_ids[-max_history_length:]
            history_event_times = history_event_times[-max_history_length:]
            history_labels = history_labels[-max_history_length:]

            history_length = len(history_item_ids)
            if history_length == 0:
                raise ValueError("教师评分要求至少一个严格历史事件")

            history_hashes.append(
                canonical_hash({
                    "item_ids": history_item_ids,
                    "event_times": history_event_times,
                })
            )
            history_item_rows.append(history_item_ids)
            history_time_rows.append(history_event_times)
            history_label_rows.append(history_labels)
            batch_history_length = max(batch_history_length, history_length)

        candidate_rows: list[list[int]] = []
        for candidate_ids in candidate_ids_batch:
            candidate_row = list(candidate_ids)
            if not candidate_row:
                raise ValueError("教师评分候选不能为空")
            if candidate_rows and len(candidate_row) != len(candidate_rows[0]):
                raise ValueError(
                    "教师评分候选数量不一致："
                    f"期望 {len(candidate_rows[0])}，"
                    f"实际 {len(candidate_row)}"
                )
            candidate_rows.append(candidate_row)

        padding_mask_rows: list[list[bool]] = []
        for item_ids, event_times, labels in zip(
            history_item_rows,
            history_time_rows,
            history_label_rows,
            strict=True,
        ):
            history_length = len(item_ids)
            padding_length = batch_history_length - history_length
            item_ids.extend([0] * padding_length)
            event_times.extend([0] * padding_length)
            labels.extend([0.0] * padding_length)
            padding_mask_rows.append(
                [False] * history_length + [True] * padding_length
            )

        history_batch = HistoryBatch(
            item_ids=torch.tensor(history_item_rows, dtype=torch.int64),
            event_times=torch.tensor(history_time_rows, dtype=torch.int64),
            padding_mask=torch.tensor(padding_mask_rows, dtype=torch.bool),
            labels=torch.tensor(history_label_rows, dtype=torch.float32),
            history_hashes=tuple(history_hashes),
        )
        candidates = torch.tensor(candidate_rows, dtype=torch.int64)
        candidate_count = len(candidate_rows[0])

        logits = frozen_teacher.score_candidates(
            history_batch,
            candidates,
        )

        expected_shape = (batch_size, candidate_count)
        if logits.shape != expected_shape:
            raise ValueError(
                f"教师评分形状错误："
                f"期望 {expected_shape}，实际 {tuple(logits.shape)}"
            )

        return logits.detach().float().cpu().tolist()

    return teacher_score_fn
