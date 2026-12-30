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

"""T、S0、SKD 的同口径效果比较。"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping

from rec_distill.core.errors import ContractError
from rec_distill.evaluation.metrics import MetricResult


@dataclass(frozen=True)
class ComparisonResult:
    # 各角色的原始指标。
    metric_values: dict[str, dict[str, float]]
    # SKD - S0：大于 0 表示蒸馏相对无蒸馏学生有收益。
    distillation_gain: dict[str, float]


class EffectComparator:
    _ROLES = ("T", "S0", "SKD")

    def compare(
        self,
        metric_results: Mapping[str, MetricResult],
    ) -> ComparisonResult:
        if not isinstance(metric_results, Mapping) or set(metric_results) != set(self._ROLES):
            raise ContractError("效果比较要求 metric_results 恰好包含 T、S0、SKD")
        results = dict(metric_results)
        if any(not isinstance(result, MetricResult) for result in results.values()):
            raise ContractError("metric_results 的值必须是 MetricResult")
        event_counts = {result.event_count for result in results.values()}
        if len(event_counts) != 1 or next(iter(event_counts)) <= 0:
            raise ContractError("T、S0、SKD 的指标事件数必须相同且大于 0")
        metric_names = set(results["T"].values)
        if not metric_names or any(
            set(result.values) != metric_names for result in results.values()
        ):
            raise ContractError("T、S0、SKD 必须具有相同且非空的指标集合")

        return ComparisonResult(
            metric_values={
                role: dict(results[role].values) for role in self._ROLES
            },
            distillation_gain={
                name: results["SKD"].values[name] - results["S0"].values[name]
                for name in sorted(metric_names)
            },
        )
