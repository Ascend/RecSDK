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

"""rec_distill.evaluation.suite 的最小粒度单元测试。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from rec_distill.core.errors import ConfigError
from rec_distill.runtime.evaluator import Evaluator
from rec_distill.evaluation.suite import EvaluationSuite
from rec_distill.evaluation.metrics import MetricResult
from rec_distill.evaluation.report import EvaluationSummaryWriter
from rec_distill.evaluation.comparator import EffectComparator


def make_evaluator():
    """绕过 Backend 构造，仅获得满足套件类型校验的 Evaluator 实例。"""
    return object.__new__(Evaluator)


class MetricsStub:
    def __init__(self):
        self.calls = []

    def compute_all(self, predictions, positives, model_role):
        self.calls.append((predictions, positives, model_role))
        return MetricResult(
            model_role=model_role,
            event_count=len(predictions),
            values={"recall@20": len(predictions) / 10},
        )


class ComparatorStub:
    def __init__(self):
        self.calls = []
        self.result = SimpleNamespace(kind="comparison")

    def compare(self, metric_results):
        self.calls.append(metric_results)
        return self.result


class WriterStub:
    def __init__(self):
        self.calls = []

    def write(self, summary, output_path):
        self.calls.append((summary, output_path))


@pytest.mark.parametrize("evaluator", [None, object(), "evaluator", 1])
def test_suite_rejects_non_evaluator(evaluator):
    with pytest.raises(ConfigError) as exc_info:
        EvaluationSuite(evaluator=evaluator)

    assert str(exc_info.value) == "EvaluationSuite.evaluator 必须是 Evaluator"


def test_suite_requires_explicit_metric_registry():
    with pytest.raises(ConfigError) as exc_info:
        EvaluationSuite(evaluator=make_evaluator())

    assert str(exc_info.value) == "EvaluationSuite.metric_registry 必须显式提供"


def test_suite_initializes_default_collaborators():
    metrics = MetricsStub()

    suite = EvaluationSuite(evaluator=make_evaluator(), metric_registry=metrics)

    assert suite.metrics is metrics
    assert isinstance(suite.effect_comparator, EffectComparator)
    assert isinstance(suite.summary_writer, EvaluationSummaryWriter)


@pytest.mark.parametrize("use_generator", [False, True], ids=["reusable-list", "generator"])
def test_run_orchestrates_roles_in_order_and_reuses_samples(
    tmp_path,
    monkeypatch,
    use_generator,
):
    evaluator = make_evaluator()
    metrics = MetricsStub()
    comparator = ComparatorStub()
    writer = WriterStub()
    suite = EvaluationSuite(
        evaluator=evaluator,
        metric_registry=metrics,
        effect_comparator=comparator,
        summary_writer=writer,
    )
    models = {role: object() for role in ("T", "S0", "SKD")}
    sample_items = [SimpleNamespace(event="first"), SimpleNamespace(event="second")]
    eval_samples = (item for item in sample_items) if use_generator else sample_items
    positives = {"event": 1}
    predict_calls = []
    read_calls = []

    def fake_predict(model, samples, output_path, model_role):
        predict_calls.append((model, samples, output_path, model_role))
        return SimpleNamespace(path=output_path)

    def fake_read(path, *, expected_model_role):
        read_calls.append((path, expected_model_role))
        return {"event": (1, 2)}

    monkeypatch.setattr(evaluator, "predict", fake_predict)
    monkeypatch.setattr(
        "rec_distill.evaluation.suite.read_prediction_file",
        fake_read,
    )

    output_dir = tmp_path / "evaluation"
    summary = suite.run(models, eval_samples, positives, output_dir)

    resolved_output = output_dir.resolve()
    assert output_dir.is_dir()
    assert [call[3] for call in predict_calls] == ["T", "S0", "SKD"]
    assert [call[0] for call in predict_calls] == [models[role] for role in ("T", "S0", "SKD")]
    assert [call[2] for call in predict_calls] == [
        resolved_output / f"{role}.predictions.parquet" for role in ("T", "S0", "SKD")
    ]
    assert all(call[1] is predict_calls[0][1] for call in predict_calls)
    assert isinstance(predict_calls[0][1], tuple if use_generator else list)
    assert list(predict_calls[0][1]) == sample_items
    assert read_calls == [
        (resolved_output / f"{role}.predictions.parquet", role)
        for role in ("T", "S0", "SKD")
    ]
    assert metrics.calls == [
        ({"event": (1, 2)}, positives, role) for role in ("T", "S0", "SKD")
    ]
    assert comparator.calls == [summary.metric_results]
    assert summary.effect_comparison is comparator.result
    assert writer.calls == [(summary, resolved_output / "evaluation_summary.json")]


@pytest.mark.parametrize(
    "models",
    [
        pytest.param(None, id="none"),
        pytest.param([], id="not-mapping"),
        pytest.param({}, id="empty"),
        pytest.param({"T": object(), "S0": object()}, id="missing-role"),
        pytest.param(
            {"T": object(), "S0": object(), "SKD": object(), "OTHER": object()},
            id="extra-role",
        ),
    ],
)
def test_run_rejects_inexact_model_roles_before_creating_output(models, tmp_path):
    suite = EvaluationSuite(evaluator=make_evaluator(), metric_registry=MetricsStub())
    output_dir = tmp_path / "evaluation"

    with pytest.raises(ConfigError) as exc_info:
        suite.run(models, [], {}, output_dir)

    assert str(exc_info.value) == "EvaluationSuite.models 必须恰好包含 T、S0、SKD"
    assert not output_dir.exists()
