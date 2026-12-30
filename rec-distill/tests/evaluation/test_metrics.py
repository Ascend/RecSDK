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

"""rec_distill.evaluation.metrics 的最小粒度单元测试。"""

from __future__ import annotations

import math

import pytest

from rec_distill.core.errors import CapabilityError, ConfigError, ContractError
from rec_distill.evaluation.metrics import (
    MetricRegistry,
    MetricResult,
    NDCGAtK,
    RecallAtK,
)


class StubMetric:
    """可配置返回值并记录调用参数的指标替身。"""

    def __init__(self, name="stub", k=2, value=0.25):
        self.name = name
        self.k = k
        self.value = value
        self.calls = []

    def compute(self, predictions, positives, *, validated=False):
        self.calls.append((predictions, positives, validated))
        return self.value


@pytest.mark.parametrize("metric_class", [RecallAtK, NDCGAtK])
@pytest.mark.parametrize("k", [1, 2, 20])
def test_metric_accepts_positive_integer_k(metric_class, k):
    metric = metric_class(k)

    assert metric.k == k


@pytest.mark.parametrize("metric_class", [RecallAtK, NDCGAtK])
@pytest.mark.parametrize("k", [0, -1, 1.5, True, "2", None])
def test_metric_rejects_invalid_k(metric_class, k):
    with pytest.raises(ConfigError) as exc_info:
        metric_class(k)

    assert str(exc_info.value) == "指标 k 必须是正整数"


@pytest.mark.parametrize(
    ("predictions", "positives", "k", "expected"),
    [
        pytest.param(
            {"event": [1, 2, 3]},
            {"event": 1},
            2,
            1.0,
            id="single-positive-hit",
        ),
        pytest.param(
            {"event": [2, 3, 1]},
            {"event": 1},
            2,
            0.0,
            id="single-positive-outside-k",
        ),
        pytest.param(
            {"event": [1, 2, 3]},
            {"event": [1, 3]},
            2,
            0.5,
            id="partial-hit",
        ),
        pytest.param(
            {"first": [1, 2], "second": [3, 4]},
            {"first": 1, "second": 4},
            1,
            0.5,
            id="macro-average",
        ),
        pytest.param(
            {"event": [1, 2, 3]},
            {"event": [1, 1, 3]},
            3,
            1.0,
            id="duplicate-positives-are-a-set",
        ),
    ],
)
def test_recall_at_k_matches_expected_values(predictions, positives, k, expected):
    result = RecallAtK(k).compute(predictions, positives)

    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    ("predictions", "positives", "k", "expected"),
    [
        pytest.param(
            {"event": [1, 2]},
            {"event": 1},
            2,
            1.0,
            id="perfect-ranking",
        ),
        pytest.param(
            {"event": [2, 1]},
            {"event": 1},
            2,
            1.0 / math.log2(3),
            id="hit-at-second-rank",
        ),
        pytest.param(
            {"event": [2, 3]},
            {"event": 1},
            2,
            0.0,
            id="no-hit",
        ),
        pytest.param(
            {"event": [1, 3, 2]},
            {"event": [1, 2]},
            2,
            1.0 / (1.0 + 1.0 / math.log2(3)),
            id="ideal-count-uses-positive-count",
        ),
        pytest.param(
            {"first": [1, 2], "second": [3, 4]},
            {"first": 1, "second": 4},
            1,
            0.5,
            id="macro-average",
        ),
    ],
)
def test_ndcg_at_k_matches_expected_values(predictions, positives, k, expected):
    result = NDCGAtK(k).compute(predictions, positives)

    assert result == pytest.approx(expected)


@pytest.mark.parametrize("metric_class", [RecallAtK, NDCGAtK])
def test_compute_can_reuse_prevalidated_events(metric_class):
    predictions = {"event": (1, 2)}
    positives = {"event": frozenset({1})}

    result = metric_class(2).compute(predictions, positives, validated=True)

    assert result == pytest.approx(1.0)


@pytest.mark.parametrize("validated", [1, 0, "true", None])
def test_compute_rejects_non_boolean_validated_flag(validated):
    with pytest.raises(ConfigError) as exc_info:
        RecallAtK(1).compute({"event": [1]}, {"event": 1}, validated=validated)

    assert str(exc_info.value) == "validated 必须是 bool"


@pytest.mark.parametrize(
    ("predictions", "positives"),
    [
        pytest.param([], {"event": 1}, id="predictions-not-mapping"),
        pytest.param({"event": [1]}, [], id="positives-not-mapping"),
        pytest.param(None, {}, id="predictions-none"),
    ],
)
def test_compute_rejects_non_mapping_events(predictions, positives):
    with pytest.raises(ContractError) as exc_info:
        RecallAtK(1).compute(predictions, positives)

    assert "必须是按 event_id 索引的 Mapping" in str(exc_info.value)


@pytest.mark.parametrize(
    ("predictions", "positives", "expected_message"),
    [
        pytest.param({}, {}, "预测事件与正例事件必须非空", id="empty-events"),
        pytest.param(
            {"event": [1]},
            {"other": 1},
            "event_id 集合完全一致",
            id="event-id-mismatch",
        ),
        pytest.param({"": [1]}, {"": 1}, "event_id 必须是非空字符串", id="blank-id"),
        pytest.param({1: [1]}, {1: 1}, "event_id 必须是非空字符串", id="non-string-id"),
        pytest.param({"event": []}, {"event": 1}, "预测列表为空", id="empty-ranking"),
        pytest.param(
            {"event": [1, 1]},
            {"event": 1},
            "包含重复物品",
            id="duplicate-ranking",
        ),
        pytest.param(
            {"event": [True]},
            {"event": 1},
            "预测物品必须是正整数",
            id="boolean-prediction",
        ),
        pytest.param(
            {"event": [0]},
            {"event": 1},
            "预测物品必须是正整数",
            id="zero-prediction",
        ),
        pytest.param(
            {"event": [1.0]},
            {"event": 1},
            "预测物品必须是正整数",
            id="float-prediction",
        ),
        pytest.param(
            {"event": [1]},
            {"event": []},
            "至少需要一个正例物品",
            id="empty-positives",
        ),
        pytest.param(
            {"event": [1]},
            {"event": True},
            "正例物品必须是正整数",
            id="boolean-positive",
        ),
        pytest.param(
            {"event": [1]},
            {"event": [0]},
            "正例物品必须是正整数",
            id="zero-positive",
        ),
        pytest.param(
            {"event": [1]},
            {"event": [1.0]},
            "正例物品必须是正整数",
            id="float-positive",
        ),
    ],
)
def test_compute_rejects_each_invalid_event_contract(
    predictions,
    positives,
    expected_message,
):
    with pytest.raises(ContractError) as exc_info:
        RecallAtK(2).compute(predictions, positives)

    assert expected_message in str(exc_info.value)


def test_registry_names_are_sorted_after_initialization():
    registry = MetricRegistry([RecallAtK(20), NDCGAtK(10), RecallAtK(5)])

    assert registry.names == ("ndcg@10", "recall@20", "recall@5")


def test_register_rejects_object_not_implementing_metric_protocol():
    registry = MetricRegistry()

    with pytest.raises(ConfigError) as exc_info:
        registry.register(object())

    assert str(exc_info.value) == "注册的指标必须实现 RecommendationMetric"


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_register_rejects_metric_with_invalid_k(k):
    registry = MetricRegistry()

    with pytest.raises(ConfigError) as exc_info:
        registry.register(StubMetric(k=k))

    assert str(exc_info.value) == "指标 k 必须是正整数"


@pytest.mark.parametrize("name", ["", "   ", None, 1])
def test_register_rejects_metric_with_invalid_name(name):
    registry = MetricRegistry()

    with pytest.raises(ConfigError) as exc_info:
        registry.register(StubMetric(name=name))

    assert str(exc_info.value) == "指标 name 必须是非空字符串"


def test_register_rejects_duplicate_and_supports_replacement():
    registry = MetricRegistry([StubMetric(value=0.25)])

    with pytest.raises(CapabilityError) as exc_info:
        registry.register(StubMetric(value=0.5))
    assert str(exc_info.value) == "指标已注册：stub@2"

    registry.register(StubMetric(value=0.5), replace=True)
    result = registry.compute_all({"event": [1]}, {"event": 1}, "T")
    assert result.values == {"stub@2": 0.5}


@pytest.mark.parametrize("model_role", ["", "   ", None, 1])
def test_compute_all_rejects_invalid_model_role(model_role):
    registry = MetricRegistry([RecallAtK(1)])

    with pytest.raises(ConfigError) as exc_info:
        registry.compute_all({"event": [1]}, {"event": 1}, model_role)

    assert str(exc_info.value) == "model_role 必须是非空字符串"


def test_compute_all_requires_at_least_one_metric():
    registry = MetricRegistry()

    with pytest.raises(ConfigError) as exc_info:
        registry.compute_all({"event": [1]}, {"event": 1}, "T")

    assert str(exc_info.value) == "MetricRegistry 至少需要一个指标"


def test_compute_all_normalizes_once_and_returns_role_result():
    metric = StubMetric()
    registry = MetricRegistry([metric])

    result = registry.compute_all({"event": [1, 2]}, {"event": [1]}, "SKD")

    assert isinstance(result, MetricResult)
    assert result.model_role == "SKD"
    assert result.event_count == 1
    assert result.values == {"stub@2": 0.25}
    assert metric.calls == [
        ({"event": (1, 2)}, {"event": frozenset({1})}, True)
    ]


def test_compute_all_validates_events_before_computing():
    metric = StubMetric()
    registry = MetricRegistry([metric])

    with pytest.raises(ContractError):
        registry.compute_all({}, {}, "T")

    assert metric.calls == []


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_compute_all_rejects_non_finite_metric_values(value):
    registry = MetricRegistry([StubMetric(value=value)])

    with pytest.raises(ContractError) as exc_info:
        registry.compute_all({"event": [1]}, {"event": 1}, "T")

    assert str(exc_info.value) == "指标结果包含 NaN 或 Inf"
