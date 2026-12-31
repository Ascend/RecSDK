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

"""rec_distill.runtime.evaluator 的最小粒度参数化单元测试。"""

from typing import Any

import torch
import pytest
import pyarrow as pa
import pyarrow.parquet as pq
from torch import nn

from rec_distill.core import types
from rec_distill.core.hashing import canonical_hash
from rec_distill.runtime import evaluator as evaluator_module
from rec_distill.core.errors import ConfigError, ContractError
from rec_distill.runtime.evaluator import Evaluator, read_prediction_file


class StaticRecommendationModel(nn.Module):
    def __init__(self, scores: Any) -> None:
        super().__init__()
        self.scores = scores
        self.grad_enabled_during_call = None

    def score_candidates(self, history, candidate_ids):
        del history, candidate_ids
        self.grad_enabled_during_call = torch.is_grad_enabled()
        return self.scores

    def encode_history(self, history):
        return history.item_ids.float()

    def forward(self, history, candidate_ids):
        return types.ModelOutput(
            candidate_ids.float(),
            history_vector=self.encode_history(history),
        )


class FailingRecommendationModel(StaticRecommendationModel):
    def __init__(self, exception: Exception) -> None:
        super().__init__(None)
        self.exception = exception

    def score_candidates(self, history, candidate_ids):
        del history, candidate_ids
        raise self.exception


def make_prediction_row(**overrides):
    candidates = overrides.get("candidate_ids", [10, 20, 30])
    row = {
        "schema_version": evaluator_module.PREDICTION_SCHEMA_VERSION,
        "model_role": "student",
        "event_id": "event-0",
        "candidate_ids": candidates,
        "candidate_order_hash": canonical_hash(tuple(candidates)),
        "scores": [0.5, 2.0, 2.0],
        "ranked_item_ids": [20, 30, 10],
    }
    row.update(overrides)
    return row


def write_prediction_rows(path, rows, schema=None):
    table = pa.Table.from_pylist(
        rows,
        schema=schema or evaluator_module._arrow_schema(pa),
    )
    pq.write_table(table, path)


@pytest.mark.parametrize(
    "candidate_rows",
    [((10, 20),), ((1, 2, 3), (4, 5, 6))],
)
def test_candidate_rows_preserves_declared_order(train_batch_factory, candidate_rows):
    batch = train_batch_factory(candidate_rows=candidate_rows)

    rows = evaluator_module._candidate_rows(batch)

    assert rows == tuple(tuple(row) for row in candidate_rows)


@pytest.mark.parametrize(
    "candidate_rows",
    [
        pytest.param(((10, 10),), id="duplicate"),
        pytest.param(((0, 20),), id="zero"),
        pytest.param(((-1, 20),), id="negative"),
    ],
)
def test_candidate_rows_rejects_invalid_candidates(train_batch_factory, candidate_rows):
    batch = train_batch_factory(candidate_rows=candidate_rows)

    with pytest.raises(ContractError, match="非空、不重复正整数"):
        evaluator_module._candidate_rows(batch)


@pytest.mark.parametrize("declared_hash", ["0" * 64, "invalid"])
def test_candidate_rows_rejects_order_hash_mismatch(train_batch_factory, declared_hash):
    batch = train_batch_factory(
        candidate_rows=((10, 20),),
        candidate_order_hashes=(declared_hash,),
    )

    with pytest.raises(ContractError, match="候选顺序哈希不一致"):
        evaluator_module._candidate_rows(batch)


@pytest.mark.parametrize("invalid_backend", [None, object()])
def test_evaluator_rejects_non_backend(invalid_backend):
    with pytest.raises(ConfigError, match="backend 必须是 Backend"):
        Evaluator(backend=invalid_backend)


@pytest.mark.parametrize("world_size", [0, 2, 8])
def test_evaluator_rejects_multi_process_backend(backend, world_size):
    backend._world_size = world_size

    with pytest.raises(ConfigError, match="仅支持单进程评测"):
        Evaluator(backend=backend)


@pytest.mark.parametrize("model", [None, object(), nn.Module()])
def test_evaluator_rejects_model_missing_either_interface(backend, tmp_path, model):
    with pytest.raises(ConfigError, match="必须同时实现"):
        Evaluator(backend=backend).predict(
            model,
            [],
            tmp_path / "predictions.parquet",
            "student",
        )


@pytest.mark.parametrize("model_role", [None, "", " ", 1])
def test_predict_rejects_invalid_model_role(backend, tmp_path, model_role):
    model = StaticRecommendationModel(torch.zeros((1, 2)))

    with pytest.raises(ConfigError, match="model_role 必须是非空字符串"):
        Evaluator(backend=backend).predict(
            model,
            [],
            tmp_path / "predictions.parquet",
            model_role,
        )


@pytest.mark.parametrize("existing_content", [b"existing", b""])
def test_predict_refuses_to_overwrite_existing_file(
    backend,
    train_batch_factory,
    tmp_path,
    existing_content,
):
    output = tmp_path / "predictions.parquet"
    output.write_bytes(existing_content)
    model = StaticRecommendationModel(torch.zeros((1, 2)))

    with pytest.raises(FileExistsError, match="预测文件不可覆盖"):
        Evaluator(backend=backend).predict(
            model,
            [train_batch_factory()],
            output,
            "student",
        )

    assert output.read_bytes() == existing_content


@pytest.mark.parametrize(
    ("scores", "expected_rankings", "initial_training"),
    [
        pytest.param(
            [[0.1, 2.0, 2.0], [3.0, -1.0, 3.0]],
            ((20, 30, 10), (40, 60, 50)),
            True,
            id="ties-and-training",
        ),
        pytest.param(
            [[3.0, 2.0, 1.0], [0.0, 1.0, 2.0]],
            ((10, 20, 30), (60, 50, 40)),
            False,
            id="descending-and-eval",
        ),
    ],
)
def test_predict_writes_stable_rankings_and_restores_model_mode(
    backend,
    train_batch_factory,
    tmp_path,
    scores,
    expected_rankings,
    initial_training,
):
    candidates = ((10, 20, 30), (40, 50, 60))
    batch = train_batch_factory(candidate_rows=candidates)
    model = StaticRecommendationModel(torch.tensor(scores, dtype=torch.float64))
    model.train(initial_training)
    output = tmp_path / "nested" / "student.parquet"

    result = Evaluator(backend=backend).predict(
        model,
        [batch],
        output,
        "student",
    )

    assert result.path == str(output.resolve())
    assert result.row_count == 2
    assert result.model_role == "student"
    assert output.is_file()
    assert model.training is initial_training
    assert model.grad_enabled_during_call is False
    table = pq.read_table(output)
    assert table.schema.equals(evaluator_module._arrow_schema(pa), check_metadata=False)
    rows = table.to_pylist()
    assert [row["candidate_ids"] for row in rows] == [list(row) for row in candidates]
    assert [row["candidate_order_hash"] for row in rows] == list(
        batch.candidates.candidate_order_hashes
    )
    for row, expected_scores in zip(rows, scores, strict=True):
        assert row["scores"] == pytest.approx(expected_scores)
    assert [row["ranked_item_ids"] for row in rows] == [
        list(ranking) for ranking in expected_rankings
    ]
    assert read_prediction_file(output, expected_model_role="student") == {
        "event-0": expected_rankings[0],
        "event-1": expected_rankings[1],
    }


@pytest.mark.parametrize(
    "event_ids",
    [("event-0", "event-0"), ("duplicate", "duplicate")],
)
def test_predict_rejects_duplicate_event_ids_within_batch(
    backend,
    train_batch_factory,
    tmp_path,
    event_ids,
):
    batch = train_batch_factory(
        candidate_rows=((10, 20), (30, 40)),
        event_ids=event_ids,
    )
    model = StaticRecommendationModel(torch.zeros((2, 2)))
    output = tmp_path / "predictions.parquet"

    with pytest.raises(ContractError, match="batch 内 event_id 重复"):
        Evaluator(backend=backend).predict(model, [batch], output, "student")

    assert not output.exists()


@pytest.mark.parametrize("duplicate_event_id", ["event-0", "shared"])
def test_predict_rejects_duplicate_event_ids_across_batches(
    backend,
    train_batch_factory,
    tmp_path,
    duplicate_event_id,
):
    first = train_batch_factory(
        candidate_rows=((10, 20),),
        event_ids=(duplicate_event_id,),
    )
    second = train_batch_factory(
        candidate_rows=((10, 20),),
        event_ids=(duplicate_event_id,),
    )
    model = StaticRecommendationModel(torch.zeros((1, 2)))
    output = tmp_path / "predictions.parquet"

    with pytest.raises(ContractError, match="评测事件重复"):
        Evaluator(backend=backend).predict(model, [first, second], output, "student")

    assert not output.exists()
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("samples", [[None], [object()], iter([[]])])
def test_predict_rejects_non_train_batch_samples(backend, tmp_path, samples):
    model = StaticRecommendationModel(torch.zeros((1, 2)))

    with pytest.raises(ContractError, match="eval_samples 必须产出 TrainBatch"):
        Evaluator(backend=backend).predict(
            model,
            samples,
            tmp_path / "predictions.parquet",
            "student",
        )


@pytest.mark.parametrize(
    "scores",
    [
        pytest.param(None, id="none"),
        pytest.param([[0.1, 0.2]], id="list"),
        pytest.param(torch.zeros(2), id="one-dimensional"),
        pytest.param(torch.zeros((1, 3)), id="wrong-candidate-count"),
        pytest.param(torch.zeros((2, 2)), id="wrong-batch-size"),
    ],
)
def test_predict_rejects_scores_with_wrong_type_or_shape(
    backend,
    train_batch_factory,
    tmp_path,
    scores,
):
    model = StaticRecommendationModel(scores)

    with pytest.raises(ContractError, match="logits 必须与评测候选同形"):
        Evaluator(backend=backend).predict(
            model,
            [train_batch_factory(candidate_rows=((10, 20),))],
            tmp_path / "predictions.parquet",
            "student",
        )


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), float("-inf")])
def test_predict_rejects_non_finite_scores(
    backend,
    train_batch_factory,
    tmp_path,
    invalid_value,
):
    scores = torch.tensor([[0.0, invalid_value]], dtype=torch.float32)
    model = StaticRecommendationModel(scores)

    with pytest.raises(ContractError, match="NaN 或 Inf"):
        Evaluator(backend=backend).predict(
            model,
            [train_batch_factory(candidate_rows=((10, 20),))],
            tmp_path / "predictions.parquet",
            "student",
        )


@pytest.mark.parametrize("samples", [[], iter(())])
def test_predict_rejects_empty_samples_and_cleans_temporary_file(
    backend,
    tmp_path,
    samples,
):
    model = StaticRecommendationModel(torch.zeros((1, 2)))
    output = tmp_path / "predictions.parquet"

    with pytest.raises(ContractError, match="没有产生任何预测事件"):
        Evaluator(backend=backend).predict(model, samples, output, "student")

    assert not output.exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("exception", [RuntimeError("boom"), ValueError("bad scores")])
def test_predict_wraps_model_failure_and_restores_training_mode(
    backend,
    train_batch_factory,
    tmp_path,
    exception,
):
    model = FailingRecommendationModel(exception)
    model.train()
    output = tmp_path / "predictions.parquet"

    with pytest.raises(ContractError, match="模型预测或 Parquet 写入失败") as error:
        Evaluator(backend=backend).predict(
            model,
            [train_batch_factory()],
            output,
            "student",
        )

    assert error.value.__cause__ is exception
    assert model.training is True
    assert not output.exists()


@pytest.mark.parametrize("expected_model_role", [None, "student"])
def test_read_prediction_file_returns_valid_ranked_items(tmp_path, expected_model_role):
    path = tmp_path / "predictions.parquet"
    write_prediction_rows(path, [make_prediction_row()])

    predictions = read_prediction_file(
        path,
        expected_model_role=expected_model_role,
    )

    assert predictions == {"event-0": (20, 30, 10)}


@pytest.mark.parametrize("path_name", ["missing.parquet", "nested/missing.parquet"])
def test_read_prediction_file_wraps_read_errors(tmp_path, path_name):
    with pytest.raises(ContractError, match="无法读取预测文件") as error:
        read_prediction_file(tmp_path / path_name)

    assert error.value.__cause__ is not None


@pytest.mark.parametrize("role", ["teacher", "other"])
def test_read_prediction_file_rejects_unexpected_model_role(tmp_path, role):
    path = tmp_path / "predictions.parquet"
    write_prediction_rows(path, [make_prediction_row()])

    with pytest.raises(ContractError, match="model_role 与预期角色不一致"):
        read_prediction_file(path, expected_model_role=role)


@pytest.mark.parametrize("schema", [None, pa.schema([("event_id", pa.string())])])
def test_read_prediction_file_rejects_wrong_arrow_schema(tmp_path, schema):
    path = tmp_path / "predictions.parquet"
    pq.write_table(pa.Table.from_pylist([{"event_id": "event-0"}], schema=schema), path)

    with pytest.raises(ContractError, match="schema 不符合"):
        read_prediction_file(path)


@pytest.mark.parametrize("schema_version", ["prediction_v2", ""])
def test_read_prediction_file_rejects_schema_version_mismatch(tmp_path, schema_version):
    path = tmp_path / "predictions.parquet"
    write_prediction_rows(
        path,
        [make_prediction_row(schema_version=schema_version)],
    )

    with pytest.raises(ContractError, match="schema_version 不一致"):
        read_prediction_file(path)


@pytest.mark.parametrize("rows", [[make_prediction_row(), make_prediction_row()]])
def test_read_prediction_file_rejects_duplicate_event_ids(tmp_path, rows):
    path = tmp_path / "predictions.parquet"
    write_prediction_rows(path, rows)

    with pytest.raises(ContractError, match="event_id 重复"):
        read_prediction_file(path)


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param(
            {"candidate_ids": [], "scores": [], "ranked_item_ids": []},
            id="empty-candidates",
        ),
        pytest.param({"scores": [1.0]}, id="score-count"),
        pytest.param({"ranked_item_ids": [20, 10]}, id="ranked-count"),
        pytest.param(
            {
                "candidate_ids": [10, 10, 30],
                "scores": [0.5, 2.0, 1.0],
                "ranked_item_ids": [10, 10, 30],
            },
            id="duplicate-candidates",
        ),
        pytest.param({"ranked_item_ids": [20, 30, 99]}, id="set-mismatch"),
        pytest.param({"scores": [0.5, float("nan"), 1.0]}, id="nan-score"),
        pytest.param({"scores": [0.5, float("inf"), 1.0]}, id="infinite-score"),
    ],
)
def test_read_prediction_file_rejects_invalid_candidate_score_or_ranking_contract(
    tmp_path,
    overrides,
):
    path = tmp_path / "predictions.parquet"
    write_prediction_rows(path, [make_prediction_row(**overrides)])

    with pytest.raises(ContractError, match="候选、分数或排序不合法"):
        read_prediction_file(path)


@pytest.mark.parametrize("declared_hash", ["0" * 64, "invalid"])
def test_read_prediction_file_rejects_candidate_hash_mismatch(tmp_path, declared_hash):
    path = tmp_path / "predictions.parquet"
    write_prediction_rows(
        path,
        [make_prediction_row(candidate_order_hash=declared_hash)],
    )

    with pytest.raises(ContractError, match="候选顺序哈希不一致"):
        read_prediction_file(path)


@pytest.mark.parametrize(
    "ranked_item_ids",
    [[10, 20, 30], [20, 10, 30], [30, 20, 10]],
)
def test_read_prediction_file_rejects_non_stable_descending_ranking(
    tmp_path,
    ranked_item_ids,
):
    path = tmp_path / "predictions.parquet"
    write_prediction_rows(
        path,
        [make_prediction_row(ranked_item_ids=ranked_item_ids)],
    )

    with pytest.raises(ContractError, match="稳定降序"):
        read_prediction_file(path)


@pytest.mark.parametrize("rows", [[]])
def test_read_prediction_file_rejects_empty_file(tmp_path, rows):
    path = tmp_path / "predictions.parquet"
    write_prediction_rows(path, rows)

    with pytest.raises(ContractError, match="预测文件为空"):
        read_prediction_file(path)
