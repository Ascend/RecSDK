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

"""教师信号记录及分区级 schema 校验。"""

from __future__ import annotations

from collections.abc import Sequence, Mapping

import torch

from rec_distill.core.errors import SignalError
from rec_distill.core.types import SignalRecord
from rec_distill.core.hashing import canonical_hash
from rec_distill.core.validation import require_finite_number, require_sha256, require_unique


# 信号合法性检查
class SignalSchemaValidator:
    """校验当前 signal_v1 原始 FP32 logits 契约。

    这里只接受分区级不可降级错误。学生样本缺失或语义不对齐由 Joiner
    转换为 mask=False 和原因计数。
    """

    def __init__(
        self,
        *,
        schema_version: str = "signal_v1",
        signal_type: str = "logits",
        dtype: str = "float32",
        teacher_checkpoints: Mapping[str, str] | None = None,
    ) -> None:
        if not schema_version.strip() or not signal_type.strip():
            raise SignalError("信号 schema_version/signal_type 不能为空")
        if signal_type != "logits" or dtype != "float32":
            raise SignalError("当前仅支持 float32 原始 logits 信号")
        self.schema_version = schema_version
        self.signal_type = signal_type
        self.dtype = dtype
        self.teacher_checkpoints = (
            None
            if teacher_checkpoints is None
            else dict(teacher_checkpoints)
        )

    def validate_record(self, record: SignalRecord) -> None:
        if not isinstance(record, SignalRecord):
            raise SignalError("信号记录必须是 SignalRecord")
        # 将底层异常统一包装成SignalError，并附加描述性信息“信号记录结构非法：{原始异常信息}”。
        # 使用 from exc 保留原始异常的因果链（exception chaining），便于调试时追溯根本原因。
        try:
            self._validate_record(record)
        except SignalError:
            raise
        except (AttributeError, TypeError, ValueError) as exc:
            raise SignalError(f"信号记录结构非法：{exc}") from exc

    def _validate_record(self, record: SignalRecord) -> None:
        event_id = record.key.event_id
        prefix = f"event={event_id!r}"
        if record.schema_version != self.schema_version:
            raise SignalError(
                f"{prefix} schema_version={record.schema_version!r}，"
                f"要求 {self.schema_version!r}"
            )
        if record.signal_type != self.signal_type:
            raise SignalError(f"{prefix} signal_type 不匹配: 期望 '{self.signal_type}', 实际收到 '{record.signal_type}'")
        if record.dtype != self.dtype or record.values.dtype != torch.float32:
            raise SignalError(f"{prefix} 信号必须使用 FP32")

        require_sha256(
            f"{prefix} checkpoint_sha256",
            record.checkpoint_sha256,
            error_type=SignalError,
        )
        require_sha256(
            f"{prefix} history_hash",
            record.history_hash,
            error_type=SignalError,
        )
        require_sha256(
            f"{prefix} candidate_order_hash",
            record.candidate_order_hash,
            error_type=SignalError,
        )

        for name in (
            "event_time",
            "feature_cutoff",
            "label_available_time",
            "teacher_train_start",
            "teacher_train_end",
            "teacher_label_cutoff",
        ):
            value = getattr(record, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise SignalError(f"{prefix} {name} 必须是非负整数")
        if not record.feature_cutoff <= record.event_time <= record.label_available_time:
            raise SignalError(
                f"{prefix} 必须满足 feature_cutoff <= event_time <= label_available_time"
            )
        if not (
            record.teacher_train_start
            <= record.teacher_train_end
            <= record.teacher_label_cutoff
        ):
            raise SignalError(f"{prefix} 教师训练时间边界不合法")

        candidate_ids = record.candidate_ids
        if any(
            isinstance(item_id, bool) or not isinstance(item_id, int) or item_id <= 0
            for item_id in candidate_ids
        ):
            raise SignalError(f"{prefix} candidate_ids 必须是非空正整数序列")
        require_unique(
            f"{prefix} 固定候选",
            candidate_ids,
            error_type=SignalError,
        )
        if canonical_hash(candidate_ids) != record.candidate_order_hash:
            raise SignalError(f"{prefix} 候选顺序与 candidate_order_hash 不一致")

        values_shape = tuple(record.values.shape)
        expected_shape = (len(candidate_ids),)
        if record.shape != values_shape or values_shape != expected_shape:
            raise SignalError(
                f"{prefix} 信号形状必须与候选数一致："
                f"record.shape={record.shape}, "
                f"values.shape={values_shape}, "
                f"期望 {expected_shape}"
            )
        if not bool(torch.isfinite(record.values).all()):
            raise SignalError(f"{prefix} logits 包含 NaN 或无穷大")
        require_finite_number(
            f"{prefix} temperature_applied",
            record.temperature_applied,
            minimum=0,
            include_minimum=False,
            error_type=SignalError,
        )
        if record.commit_id is not None:
            require_sha256(
                f"{prefix} commit_id",
                record.commit_id,
                error_type=SignalError,
            )

    def _validate_teacher_binding(self, record: SignalRecord) -> None:
        if self.teacher_checkpoints is None:
            return

        teacher_version = record.key.teacher_version
        expected_sha256 = self.teacher_checkpoints.get(teacher_version)
        prefix = f"event={record.key.event_id!r}"

        if expected_sha256 is None:
            raise SignalError(
                f"{prefix} 教师版本未注册：{teacher_version!r}"
            )

        if record.checkpoint_sha256 != expected_sha256:
            raise SignalError(
                f"{prefix} 教师 {teacher_version!r} 的 checkpoint_sha256 "
                f"与注册表不一致："
                f"信号记录={record.checkpoint_sha256}，注册表={expected_sha256}"
            )

    def validate_partition(self, records: Sequence[SignalRecord]) -> None:
        if not isinstance(records, Sequence):
            raise SignalError("信号分区必须是 SignalRecord 序列")
        if not records:
            raise SignalError("不能写入或提交空信号分区")
        seen: set[tuple[str, str, str, str, str]] = set()
        for record in records:
            self.validate_record(record)
            self._validate_teacher_binding(record)  # 单条教师绑定检查

            key = record.key
            identity = (
                key.namespace,
                key.event_id,
                key.task_id,
                key.view_id,
                key.teacher_version,
            )
            if identity in seen:
                raise SignalError(f"信号分区存在重复 SignalKey：{identity}")
            seen.add(identity)
