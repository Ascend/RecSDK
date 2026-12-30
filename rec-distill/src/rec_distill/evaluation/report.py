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

"""统一评估摘要及原子 JSON 序列化。"""

from __future__ import annotations

import os
import json
from pathlib import Path
from dataclasses import asdict, dataclass

from rec_distill.core.errors import ContractError
from rec_distill.evaluation.metrics import MetricResult
from rec_distill.evaluation.comparator import ComparisonResult


@dataclass(frozen=True)
class EvaluationSummary:
    metric_results: dict[str, MetricResult]
    effect_comparison: ComparisonResult


class EvaluationSummaryWriter:
    def write(
        self,
        summary: EvaluationSummary,
        output_path: str | Path,
    ) -> None:
        if not isinstance(summary, EvaluationSummary):
            raise ContractError("EvaluationSummaryWriter 只接受 EvaluationSummary")
        path = Path(output_path).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(
                    asdict(summary),
                    handle,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except (TypeError, ValueError, OSError) as exc:
            raise ContractError(f"评估摘要写入失败：{path}，原因={exc}") from exc
        finally:
            temporary.unlink(missing_ok=True)
