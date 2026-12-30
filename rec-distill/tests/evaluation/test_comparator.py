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

"""rec_distill.evaluation.comparator 的最小粒度单元测试。"""

from __future__ import annotations

import pytest

from rec_distill.core.errors import ContractError
from rec_distill.evaluation.metrics import MetricResult
from rec_distill.evaluation.comparator import ComparisonResult, EffectComparator


def make_results(event_counts=(2, 2, 2), values_by_role=None):
    """按 T、S0、SKD 顺序构造比较输入。"""
    if values_by_role is None:
        values_by_role = {
            "T": {"ndcg@20": 0.9, "recall@20": 0.8},
            "S0": {"ndcg@20": 0.5, "recall@20": 0.4},
            "SKD": {"ndcg@20": 0.7, "recall@20": 0.6},
        }
    return {
        role: MetricResult(
            model_role=role,
            event_count=count,
            values=dict(values_by_role[role]),
        )
        for role, count in zip(("T", "S0", "SKD"), event_counts, strict=True)
    }


@pytest.mark.parametrize(
    ("teacher", "student", "distilled", "expected_gain"),
    [
        pytest.param(0.9, 0.4, 0.7, 0.3, id="positive-gain"),
        pytest.param(0.5, 0.7, 0.4, -0.3, id="negative-gain"),
        pytest.param(0.5, 0.5, 0.5, 0.0, id="zero-gain"),
        pytest.param(0.4, 0.2, 0.6, 0.4, id="student-surpasses-teacher"),
    ],
)
def test_compare_computes_distillation_gain(
    teacher,
    student,
    distilled,
    expected_gain,
):
    values = {
        "T": {"recall@20": teacher},
        "S0": {"recall@20": student},
        "SKD": {"recall@20": distilled},
    }

    result = EffectComparator().compare(make_results(values_by_role=values))

    assert isinstance(result, ComparisonResult)
    assert result.metric_values == values
    assert result.distillation_gain["recall@20"] == pytest.approx(expected_gain)


def test_compare_copies_metric_values_and_sorts_metric_names():
    values_by_role = {
        "T": {"recall@20": 0.8, "ndcg@20": 0.9},
        "S0": {"recall@20": 0.4, "ndcg@20": 0.5},
        "SKD": {"recall@20": 0.6, "ndcg@20": 0.7},
    }
    results = make_results(values_by_role=values_by_role)
    original_values = results["T"].values

    comparison = EffectComparator().compare(results)
    original_values["recall@20"] = 0.1

    assert comparison.metric_values["T"]["recall@20"] == 0.8
    assert comparison.metric_values["T"] is not original_values
    assert list(comparison.distillation_gain) == ["ndcg@20", "recall@20"]


@pytest.mark.parametrize("metric_results", [None, [], "results", 1])
def test_compare_rejects_non_mapping_input(metric_results):
    with pytest.raises(ContractError) as exc_info:
        EffectComparator().compare(metric_results)

    assert "恰好包含 T、S0、SKD" in str(exc_info.value)


@pytest.mark.parametrize(
    "roles",
    [
        pytest.param((), id="empty"),
        pytest.param(("T", "S0"), id="missing-role"),
        pytest.param(("T", "S0", "OTHER"), id="wrong-role"),
        pytest.param(("T", "S0", "SKD", "OTHER"), id="extra-role"),
    ],
)
def test_compare_rejects_inexact_role_set(roles):
    metric_results = {
        role: MetricResult(role, 1, {"recall@20": 0.5}) for role in roles
    }

    with pytest.raises(ContractError) as exc_info:
        EffectComparator().compare(metric_results)

    assert "恰好包含 T、S0、SKD" in str(exc_info.value)


@pytest.mark.parametrize("invalid_role", ["T", "S0", "SKD"])
def test_compare_rejects_non_metric_result_value(invalid_role):
    results = make_results()
    results[invalid_role] = object()

    with pytest.raises(ContractError) as exc_info:
        EffectComparator().compare(results)

    assert str(exc_info.value) == "metric_results 的值必须是 MetricResult"


@pytest.mark.parametrize(
    "event_counts",
    [
        pytest.param((1, 1, 2), id="different-counts"),
        pytest.param((0, 0, 0), id="zero-count"),
        pytest.param((-1, -1, -1), id="negative-count"),
    ],
)
def test_compare_rejects_invalid_event_counts(event_counts):
    with pytest.raises(ContractError) as exc_info:
        EffectComparator().compare(make_results(event_counts=event_counts))

    assert str(exc_info.value) == "T、S0、SKD 的指标事件数必须相同且大于 0"


@pytest.mark.parametrize(
    "values_by_role",
    [
        pytest.param(
            {"T": {}, "S0": {}, "SKD": {}},
            id="empty-metric-set",
        ),
        pytest.param(
            {
                "T": {"recall@20": 0.8},
                "S0": {"ndcg@20": 0.4},
                "SKD": {"recall@20": 0.6},
            },
            id="different-metric-names",
        ),
        pytest.param(
            {
                "T": {"recall@20": 0.8},
                "S0": {"recall@20": 0.4, "ndcg@20": 0.3},
                "SKD": {"recall@20": 0.6},
            },
            id="extra-student-metric",
        ),
    ],
)
def test_compare_rejects_empty_or_inconsistent_metric_sets(values_by_role):
    with pytest.raises(ContractError) as exc_info:
        EffectComparator().compare(make_results(values_by_role=values_by_role))

    assert str(exc_info.value) == "T、S0、SKD 必须具有相同且非空的指标集合"
