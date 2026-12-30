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

"""rec_distill.evaluation.report 的最小粒度单元测试。"""

from __future__ import annotations

import json

import pytest

from rec_distill.core.errors import ContractError
from rec_distill.evaluation.metrics import MetricResult
from rec_distill.evaluation.report import EvaluationSummary, EvaluationSummaryWriter
from rec_distill.evaluation.comparator import ComparisonResult


def make_summary(metric_value=0.5):
    return EvaluationSummary(
        metric_results={
            "T": MetricResult(
                model_role="T",
                event_count=1,
                values={"recall@20": metric_value},
            )
        },
        effect_comparison=ComparisonResult(
            metric_values={"T": {"recall@20": metric_value}},
            distillation_gain={"recall@20": 0.1},
        ),
    )


@pytest.mark.parametrize("as_string", [False, True], ids=["path", "string"])
def test_writer_creates_parent_and_serializes_exact_json(tmp_path, as_string):
    output_path = tmp_path / "nested" / "evaluation_summary.json"
    destination = str(output_path) if as_string else output_path

    EvaluationSummaryWriter().write(make_summary(), destination)

    assert json.loads(output_path.read_text(encoding="utf-8")) == {
        "effect_comparison": {
            "distillation_gain": {"recall@20": 0.1},
            "metric_values": {"T": {"recall@20": 0.5}},
        },
        "metric_results": {
            "T": {
                "event_count": 1,
                "model_role": "T",
                "values": {"recall@20": 0.5},
            }
        },
    }
    assert output_path.read_bytes().endswith(b"\n")
    assert list(output_path.parent.iterdir()) == [output_path]


@pytest.mark.parametrize("summary", [None, {}, "summary", 1])
def test_writer_rejects_non_evaluation_summary(summary, tmp_path):
    output_path = tmp_path / "summary.json"

    with pytest.raises(ContractError) as exc_info:
        EvaluationSummaryWriter().write(summary, output_path)

    assert str(exc_info.value) == "EvaluationSummaryWriter 只接受 EvaluationSummary"
    assert not output_path.exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "invalid_value",
    [
        pytest.param(float("nan"), id="nan"),
        pytest.param(float("inf"), id="positive-infinity"),
        pytest.param(float("-inf"), id="negative-infinity"),
        pytest.param(object(), id="not-json-serializable"),
    ],
)
def test_writer_wraps_serialization_errors_and_removes_temporary_file(
    invalid_value,
    tmp_path,
):
    output_path = tmp_path / "summary.json"

    with pytest.raises(ContractError) as exc_info:
        EvaluationSummaryWriter().write(make_summary(invalid_value), output_path)

    assert "评估摘要写入失败" in str(exc_info.value)
    assert str(output_path.resolve()) in str(exc_info.value)
    assert not output_path.exists()
    assert list(tmp_path.iterdir()) == []


def test_writer_wraps_replace_error_and_cleans_temporary_file(
    tmp_path,
    monkeypatch,
):
    output_path = tmp_path / "summary.json"

    def fail_replace(source, destination):
        raise OSError("disk full")

    monkeypatch.setattr("rec_distill.evaluation.report.os.replace", fail_replace)

    with pytest.raises(ContractError) as exc_info:
        EvaluationSummaryWriter().write(make_summary(), output_path)

    assert "评估摘要写入失败" in str(exc_info.value)
    assert "disk full" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, OSError)
    assert not output_path.exists()
    assert list(tmp_path.iterdir()) == []
