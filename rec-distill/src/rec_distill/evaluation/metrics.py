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

"""固定候选排序的事件级 Recall@K、NDCG@K 与指标注册表。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Iterable, Mapping, Sequence
from typing import Protocol, TypeAlias, runtime_checkable

from rec_distill.core.errors import CapabilityError, ConfigError, ContractError

RankedPredictions: TypeAlias = Mapping[str, Sequence[int]]
PositiveItems: TypeAlias = Mapping[str, int | Iterable[int]]


@runtime_checkable
class RecommendationMetric(Protocol):
    name: str
    k: int

    def compute(
        self,
        predictions: RankedPredictions,
        positives: PositiveItems,
        *,
        validated: bool = False,
    ) -> float:
        """计算宏平均指标；validated=True 只供已完成校验的 Registry 使用。"""
        ...


@dataclass(frozen=True)
class MetricResult:
    model_role: str
    event_count: int
    values: dict[str, float]


def _normalized_events(
    predictions: RankedPredictions,
    positives: PositiveItems,
    *,
    validated: bool = False,
) -> tuple[RankedPredictions, PositiveItems]:
    """分别规范化预测和正例；validated=True 仅用于 Registry 内部免重复校验。"""
    if not isinstance(validated, bool):
        raise ConfigError("validated 必须是 bool")
    if validated:
        return predictions, positives

    if not isinstance(predictions, Mapping) or not isinstance(positives, Mapping):
        raise ContractError("predictions 和 positives 必须是按 event_id 索引的 Mapping")
    if not predictions or set(predictions) != set(positives):
        raise ContractError("预测事件与正例事件必须非空且 event_id 集合完全一致")

    normalized_predictions: dict[str, tuple[int, ...]] = {}
    normalized_positives: dict[str, frozenset[int]] = {}
    for event_id, ranked_values in predictions.items():
        if not isinstance(event_id, str) or not event_id.strip():
            raise ContractError("评测 event_id 必须是非空字符串")
        ranked = tuple(ranked_values)
        if not ranked or len(set(ranked)) != len(ranked):
            raise ContractError(f"event={event_id!r} 的预测列表为空或包含重复物品")
        if any(isinstance(item, bool) or not isinstance(item, int) or item <= 0 for item in ranked):
            raise ContractError(f"event={event_id!r} 的预测物品必须是正整数")
        raw_positives = positives[event_id]
        positive_values = (
            (raw_positives,)
            if isinstance(raw_positives, int)
            else tuple(raw_positives)
        )
        positive_set = frozenset(positive_values)
        if not positive_set:
            raise ContractError(f"event={event_id!r} 至少需要一个正例物品")
        if any(
            isinstance(item, bool) or not isinstance(item, int) or item <= 0
            for item in positive_set
        ):
            raise ContractError(f"event={event_id!r} 的正例物品必须是正整数")
        normalized_predictions[event_id] = ranked
        normalized_positives[event_id] = positive_set
    return normalized_predictions, normalized_positives


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ConfigError("指标 k 必须是正整数")


class RecallAtK:
    name = "recall"

    def __init__(self, k: int) -> None:
        _validate_k(k)
        self.k = k

    def compute(
        self,
        predictions: RankedPredictions,
        positives: PositiveItems,
        *,
        validated: bool = False,
    ) -> float:
        """
        Recall@K 衡量的是在推荐列表的前 K 个物品中，有多少比例是用户真正感兴趣（即“相关”）的物品。
        """

        predictions, positives = _normalized_events(
            predictions,
            positives,
            validated=validated,
        )
        values = []
        for event_id, ranked in predictions.items():
            positive_set = positives[event_id]
            hits = len(set(ranked[: self.k]).intersection(positive_set))
            values.append(hits / len(positive_set))
        return math.fsum(values) / len(values)


class NDCGAtK:
    name = "ndcg"

    def __init__(self, k: int) -> None:
        _validate_k(k)
        self.k = k

    def compute(
        self,
        predictions: RankedPredictions,
        positives: PositiveItems,
        *,
        validated: bool = False,
    ) -> float:
        """
        NDCG@K 不仅考虑了推荐物品是否相关，还考虑了相关物品在列表中的位置。位置越靠前，权重越高。
        NDCG 是 DCG 与理想情况下最大 DCG（IDCG）的比值，用于归一化到 [0, 1] 区间。
        """

        predictions, positives = _normalized_events(
            predictions,
            positives,
            validated=validated,
        )
        values = []
        for event_id, ranked in predictions.items():
            positive_set = positives[event_id]
            dcg = math.fsum(
                1.0 / math.log2(rank + 2)
                for rank, item_id in enumerate(ranked[: self.k])
                if item_id in positive_set
            )
            ideal_count = min(len(positive_set), self.k)
            idcg = math.fsum(
                1.0 / math.log2(rank + 2) for rank in range(ideal_count)
            )
            values.append(dcg / idcg)
        return math.fsum(values) / len(values)


class MetricRegistry:
    """复用指标实例，并将同名同 K 指标聚合到一个角色结果。"""

    def __init__(self, metrics: Iterable[RecommendationMetric] = ()) -> None:
        self._metrics: dict[str, RecommendationMetric] = {}
        for metric in metrics:
            self.register(metric)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._metrics))

    def register(
        self,
        metric: RecommendationMetric,
        *,
        replace: bool = False,
    ) -> None:
        if not isinstance(metric, RecommendationMetric):
            raise ConfigError("注册的指标必须实现 RecommendationMetric")
        _validate_k(metric.k)
        if not isinstance(metric.name, str) or not metric.name.strip():
            raise ConfigError("指标 name 必须是非空字符串")
        key = f"{metric.name}@{metric.k}"
        if key in self._metrics and not replace:
            raise CapabilityError(f"指标已注册：{key}")
        self._metrics[key] = metric

    def compute_all(
        self,
        predictions: RankedPredictions,
        positives: PositiveItems,
        model_role: str,
    ) -> MetricResult:
        if not isinstance(model_role, str) or not model_role.strip():
            raise ConfigError("model_role 必须是非空字符串")
        if not self._metrics:
            raise ConfigError("MetricRegistry 至少需要一个指标")
        # Registry 只做一次规范化；各指标接收规范化输入，不再重复校验。
        normalized_predictions, normalized_positives = _normalized_events(
            predictions,
            positives,
        )
        values = {
            key: float(metric.compute(normalized_predictions, normalized_positives, validated=True))
            for key, metric in sorted(self._metrics.items())
        }
        if any(not math.isfinite(value) for value in values.values()):
            raise ContractError("指标结果包含 NaN 或 Inf")
        return MetricResult(
            model_role=model_role,
            event_count=len(normalized_predictions),
            values=values,
        )
