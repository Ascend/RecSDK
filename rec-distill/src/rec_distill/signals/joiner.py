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

"""已提交教师信号与学生 event batch 的严格语义对齐。"""

from __future__ import annotations

from typing import Any
from collections.abc import Mapping, Sequence

import torch

from rec_distill.core.errors import SignalError
from rec_distill.signals.schema import SignalSchemaValidator
from rec_distill.core.types import (
    SignalBatch,
    SignalReader,
    SignalRecord,
    TrainBatch,
)


class AlignmentValidator:
    """样本级校验返回降级原因；None 表示可以参与蒸馏。"""

    def validate(
        self,
        sample: Mapping[str, Any],  # 学生模型正在对齐的单个事件的身份及历史指纹
        candidate: Mapping[str, Any],
        signal: SignalRecord,
        teacher_version: str,
    ) -> str | None:
        key = signal.key
        if key.teacher_version != teacher_version:
            return "teacher_version_mismatch"
        if (
            key.namespace != sample["namespace"]
            or key.event_id != sample["event_id"]
            or key.task_id != sample["task_id"]
            or key.view_id != sample["view_id"]
        ):
            return "key_mismatch"
        if signal.history_hash != sample["history_hash"]:
            return "history_hash_mismatch"
        if signal.candidate_order_hash != candidate["candidate_order_hash"]:
            return "candidate_order_hash_mismatch"
        if tuple(signal.candidate_ids) != candidate["candidate_ids"]:
            return "candidate_ids_mismatch"
        return None


class SignalJoiner:
    """
    绑定一个已提交 reader（学生batch中的事件是信号事件集的子集），并为多个学生 batch 复用事件索引。

    reader 为空、记录未提交、混合 commit 或 commit 与本次 SKD 配置不一致，
    均在初始化时直接失败。事件缺失或历史、候选语义不一致才按行关闭蒸馏。
    """

    def __init__(
        self,
        *,
        namespace: str,
        reader: SignalReader,
        teacher_version: str,
        commit_id: str,
        alignment_validator: AlignmentValidator | None = None,
        schema_validator: SignalSchemaValidator | None = None,
    ) -> None:
        if not isinstance(namespace, str) or not namespace.strip():
            raise SignalError("SignalJoiner.namespace 不能为空")
        if not isinstance(teacher_version, str) or not teacher_version.strip():
            raise SignalError("SignalJoiner.teacher_version 不能为空")

        if (
            not isinstance(commit_id, str)
            or len(commit_id) != 64
            or any(char not in "0123456789abcdef" for char in commit_id)
        ):
            raise SignalError("SignalJoiner.commit_id 必须是 64 位小写 SHA256")

        self.namespace = namespace
        self.teacher_version = teacher_version
        self.commit_id = commit_id
        self.alignment_validator = alignment_validator or AlignmentValidator()
        self.schema_validator = schema_validator or SignalSchemaValidator()

        records = tuple(reader)
        self.schema_validator.validate_partition(records)
        for record in records:
            if record.commit_id != commit_id:
                raise SignalError(
                    f"event={record.key.event_id!r} 的信号版本与本次 SKD 不一致："
                    f"期望 commit_id={commit_id}，实际 commit_id={record.commit_id}"
                )

       # reader 在训练期间固定，五元键索引只构造一次，不在每个 batch 重扫。
        self._by_key = {
            (
                record.key.namespace,
                record.key.event_id,
                record.key.task_id,
                record.key.view_id,
                record.key.teacher_version,
            ): record
            for record in records
        }

    def join(
        self,
        samples: TrainBatch,
    ) -> SignalBatch:
        if not isinstance(samples, TrainBatch):
            raise SignalError("SignalJoiner.samples 必须是 TrainBatch")


        batch_size, candidate_count = samples.candidates.item_ids.shape
        cpu_candidates = samples.candidates.item_ids.detach().cpu()
        teacher_logits = torch.zeros(
            (batch_size, candidate_count),
            dtype=torch.float32,
        )
        mask = torch.zeros(batch_size, dtype=torch.bool)
        aligned_records: list[SignalRecord | None] = []
        reason_counts: dict[str, int] = {}

        for row, event_id in enumerate(samples.event_ids):
            identity = (
                self.namespace,
                event_id,
                samples.task_id,
                samples.view_id,
                self.teacher_version,
            )
            record = self._by_key.get(identity)
            if record is None:
                reason = "missing"
            else:
                sample = {
                    "namespace": self.namespace,
                    "event_id": event_id,
                    "task_id": samples.task_id,
                    "view_id": samples.view_id,
                    "history_hash": samples.history.history_hashes[row],
                }
                candidate = {
                    "candidate_ids": tuple(
                        int(value) for value in cpu_candidates[row].tolist()
                    ),
                    "candidate_order_hash": (
                        samples.candidates.candidate_order_hashes[row]
                    ),
                }
                reason = self.alignment_validator.validate(
                    sample,
                    candidate,
                    record,
                    self.teacher_version,
                )

            reason_counts[reason or "valid"] = reason_counts.get(reason or "valid", 0) + 1
            if reason is not None:
                aligned_records.append(None)
                continue
            aligned_records.append(record)
            teacher_logits[row] = record.values.detach().float().cpu()
            mask[row] = True

        return SignalBatch(
            records=tuple(aligned_records),
            teacher_logits=teacher_logits,
            mask=mask,
            reason_counts=reason_counts,
        )
