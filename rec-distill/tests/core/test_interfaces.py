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

"""rec_distill.core.interfaces 的运行时结构契约测试。"""

import pytest

from rec_distill.core.interfaces import (
    Objective,
    RecommendationModel,
    SignalStore,
)


class CompleteModel:
    def score_candidates(self, history, candidate_ids):
        return None

    def encode_history(self, history):
        return None

    def forward(self, history, candidate_ids):
        return None


class CompleteObjective:
    name = "objective"

    def compute(self, batch, model_output, signals):
        return None


class CompleteSignalStore:
    def write_partition(self, records, partition):
        return None

    def commit(self, partition, manifest):
        return None

    def open_committed(self, commit_id):
        return None


@pytest.mark.parametrize(
    ("implementation", "protocol"),
    [
        pytest.param(CompleteModel(), RecommendationModel, id="model"),
        pytest.param(CompleteObjective(), Objective, id="objective"),
        pytest.param(CompleteSignalStore(), SignalStore, id="signal-store"),
    ],
)
def test_runtime_protocol_accepts_structurally_complete_implementation(
    implementation,
    protocol,
):
    assert isinstance(implementation, protocol)


@pytest.mark.parametrize(
    "protocol",
    [RecommendationModel, Objective, SignalStore],
)
def test_runtime_protocol_rejects_object_without_required_interface(protocol):
    assert not isinstance(object(), protocol)


def test_objective_protocol_requires_name_attribute():
    class ObjectiveWithoutName:
        def compute(self, batch, model_output, signals):
            return None

    assert not isinstance(ObjectiveWithoutName(), Objective)
