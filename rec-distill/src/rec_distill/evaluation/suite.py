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

"""T、S0、SKD 统一预测、指标和效果汇总。"""

from __future__ import annotations

from pathlib import Path
from collections.abc import Iterable, Mapping

from rec_distill.core.types import TrainBatch
from rec_distill.core.errors import ConfigError
from rec_distill.core.interfaces import RecommendationModel
from rec_distill.runtime.evaluator import Evaluator, read_prediction_file
from rec_distill.evaluation.comparator import ComparisonResult, EffectComparator
from rec_distill.evaluation.report import EvaluationSummary, EvaluationSummaryWriter
from rec_distill.evaluation.metrics import MetricRegistry, PositiveItems


class EvaluationSuite:
    def __init__(
        self,
        *,
        evaluator: Evaluator,
        metric_registry: MetricRegistry | None = None,
        effect_comparator: EffectComparator | None = None,
        summary_writer: EvaluationSummaryWriter | None = None,
    ) -> None:
        if not isinstance(evaluator, Evaluator):
            raise ConfigError("EvaluationSuite.evaluator 必须是 Evaluator")
        self.evaluator = evaluator
        if metric_registry is None:
            raise ConfigError("EvaluationSuite.metric_registry 必须显式提供")
        self.metrics = metric_registry
        self.effect_comparator = effect_comparator or EffectComparator()
        self.summary_writer = summary_writer or EvaluationSummaryWriter()

    def run(
        self,
        models: Mapping[str, RecommendationModel],
        eval_samples: Iterable[TrainBatch],
        positives: PositiveItems,
        output_dir: str | Path,
    ) -> EvaluationSummary:
        roles = ("T", "S0", "SKD")
        if not isinstance(models, Mapping) or set(models) != set(roles):
            raise ConfigError("EvaluationSuite.models 必须恰好包含 T、S0、SKD")
        # DataLoader 可重复迭代；一次性生成器则固化为 tuple 供三个模型复用。
        reusable_samples = (
            tuple(eval_samples)
            if iter(eval_samples) is eval_samples
            else eval_samples
        )
        output = Path(output_dir).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)

        metric_results = {}
        for role in roles:
            prediction_file = self.evaluator.predict(
                models[role],
                reusable_samples,
                output / f"{role}.predictions.parquet",
                role,
            )
            predictions = read_prediction_file(
                prediction_file.path,
                expected_model_role=role,
            )
            metric_results[role] = self.metrics.compute_all(
                predictions,
                positives,
                role,
            )

        effect_comparison: ComparisonResult = self.effect_comparator.compare(
            metric_results
        )
        summary = EvaluationSummary(
            metric_results=metric_results,
            effect_comparison=effect_comparison,
        )
        self.summary_writer.write(
            summary,
            output / "evaluation_summary.json",
        )
        return summary
