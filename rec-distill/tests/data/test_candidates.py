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

"""rec_distill.data.candidates 的最小粒度单元测试。"""

import random
from unittest.mock import Mock

import pytest
import pandas as pd

from rec_distill.core.hashing import canonical_hash, sha256_digest
from rec_distill.data.history import HistoryArtifacts, StrictHistoryBuilder
from rec_distill.data.item_pools import FullItemPool, SlidingCumulativeItemPool
from rec_distill.data.candidates import (
    CandidateGenerator,
    HistoryAccessor,
)


def make_history_artifacts():
    user_sequences = pd.DataFrame(
        [
            {
                "user_id": 1,
                "event_ids": ["e1", "e2", "e3"],
                "item_ids": [10, 20, 30],
                "event_times": [1, 2, 3],
                "labels": [0, 1, 1],
                "event_count": 3,
            }
        ]
    )
    history_index = pd.DataFrame(
        [
            {"event_id": "e1", "user_id": 1, "event_time": 1, "user_seq_index": 0, "history_end": 0, "history_length": 0},
            {"event_id": "e2", "user_id": 1, "event_time": 2, "user_seq_index": 1, "history_end": 1, "history_length": 1},
            {"event_id": "e3", "user_id": 1, "event_time": 3, "user_seq_index": 2, "history_end": 2, "history_length": 2},
        ]
    )
    return HistoryArtifacts(user_sequences, history_index)


def make_generator(**overrides):
    parameters = {
        "seed": 42,
        "candidate_size": 4,
        "hard_negative_count": 1,
        "train_random_negative_count": 2,
        "eval_random_negative_count": 3,
        "teacher_score_batch_size": 2,
    }
    parameters.update(overrides)
    return CandidateGenerator(**parameters)


def make_train_events():
    return pd.DataFrame(
        [
            {"event_id": "e0", "user_id": 1, "item_id": 10, "event_time": 1, "label": 1, "split": "train"},
            {"event_id": "e1", "user_id": 1, "item_id": 11, "event_time": 2, "label": 1, "split": "train"},
            {"event_id": "e2", "user_id": 1, "item_id": 12, "event_time": 3, "label": 0, "split": "train"},
        ]
    )


def make_pools(events):
    full_item_pool = FullItemPool().build(
        pd.DataFrame({"item_id": [10, 11, 12, *range(20, 30)]})
    )
    cumulative_item_pool = SlidingCumulativeItemPool().build(events)
    return full_item_pool, cumulative_item_pool


def test_history_accessor_builds_lookup_and_returns_strict_prefix():
    accessor = HistoryAccessor(make_history_artifacts())

    history = accessor.get("e2")

    assert history == {
        "event_id": "e2",
        "user_id": 1,
        "history_event_ids": ["e1"],
        "history_item_ids": [10],
        "history_event_times": [1],
        "history_labels": [0],
        "history_length": 1,
    }
    assert set(accessor.sequence_by_user) == {1}
    assert set(accessor.index_by_event) == {"e1", "e2", "e3"}


def test_history_accessor_rejects_duplicate_user_sequence():
    artifacts = make_history_artifacts()
    duplicated_sequences = pd.concat(
        [artifacts.user_sequences, artifacts.user_sequences.iloc[[0]]],
        ignore_index=True,
    )
    duplicated_artifacts = HistoryArtifacts(
        duplicated_sequences, artifacts.event_history_index
    )

    with pytest.raises(ValueError, match="用户序列 user_id 重复：1"):
        HistoryAccessor(duplicated_artifacts)


def test_history_accessor_rejects_duplicate_event_index():
    artifacts = make_history_artifacts()
    duplicated_index = pd.concat(
        [artifacts.event_history_index, artifacts.event_history_index.iloc[[0]]],
        ignore_index=True,
    )
    duplicated_artifacts = HistoryArtifacts(
        artifacts.user_sequences, duplicated_index
    )

    with pytest.raises(ValueError, match="历史索引 event_id 重复：e1"):
        HistoryAccessor(duplicated_artifacts)


@pytest.mark.parametrize(
    ("case", "expected_message"),
    [
        pytest.param("missing_user", "找不到用户 999 的序列", id="missing-user"),
        pytest.param("index_out_of_range", "user_seq_index 越界：99", id="index-out-of-range"),
        pytest.param("length_mismatch", "history_end/history_length 非法", id="length-mismatch"),
        pytest.param("wrong_target", "事件索引不一致", id="wrong-target"),
    ],
)
def test_history_accessor_validates_event_indexes(case, expected_message):
    artifacts = make_history_artifacts()
    index = artifacts.event_history_index
    if case == "missing_user":
        index.at[0, "user_id"] = 999
    elif case == "index_out_of_range":
        index.at[0, "user_seq_index"] = 99
    elif case == "length_mismatch":
        index.at[0, "history_length"] = 1
    elif case == "wrong_target":
        index.at[0, "user_seq_index"] = 1

    with pytest.raises(ValueError, match=expected_message):
        HistoryAccessor(artifacts)


def test_history_accessor_get_rejects_unknown_event_with_chained_key_error():
    accessor = HistoryAccessor(make_history_artifacts())

    with pytest.raises(KeyError, match="事件 missing 缺少历史索引") as error_info:
        accessor.get("missing")

    assert isinstance(error_info.value.__cause__, KeyError)


def test_prepare_events_sorts_by_time_and_event_id():
    events = pd.DataFrame(
        [
            {"event_id": "e3", "user_id": 1, "item_id": 3, "event_time": 2},
            {"event_id": "e2", "user_id": 1, "item_id": 2, "event_time": 1},
            {"event_id": "e1", "user_id": 1, "item_id": 1, "event_time": 1},
        ]
    )

    prepared = CandidateGenerator._prepare_events(events)

    assert prepared["event_id"].tolist() == ["e1", "e2", "e3"]
    assert prepared.index.tolist() == [0, 1, 2]


@pytest.mark.parametrize("missing_column", ["event_id", "user_id", "item_id", "event_time"])
def test_prepare_events_rejects_each_missing_column(missing_column):
    events = make_train_events().drop(columns=[missing_column])

    with pytest.raises(ValueError, match="事件表缺少字段"):
        CandidateGenerator._prepare_events(events)


@pytest.mark.parametrize("column", ["event_id", "user_id", "item_id", "event_time"])
def test_prepare_events_rejects_null_key_fields(column):
    events = make_train_events()
    events.loc[0, column] = None

    with pytest.raises(ValueError, match="事件表关键字段不允许为空"):
        CandidateGenerator._prepare_events(events)


def test_prepare_events_rejects_duplicate_event_ids():
    events = make_train_events()
    events.loc[1, "event_id"] = "e0"

    with pytest.raises(ValueError, match="event_id 必须全局唯一"):
        CandidateGenerator._prepare_events(events)


def test_prepare_events_returns_copy_for_empty_input():
    events = make_train_events().iloc[0:0]

    prepared = CandidateGenerator._prepare_events(events)

    assert prepared.empty
    assert prepared is not events


@pytest.mark.parametrize(
    ("seed", "namespace", "event_id"),
    [
        pytest.param(42, "train", "e1", id="base"),
        pytest.param(43, "train", "e1", id="different-seed"),
        pytest.param(42, "eval", "e1", id="different-namespace"),
        pytest.param(42, "train", "e2", id="different-event"),
    ],
)
def test_event_seed_matches_sha256_derivation(seed, namespace, event_id):
    generator = make_generator(seed=seed)

    actual = generator._event_seed(namespace, event_id)
    expected_digest = sha256_digest(f"{seed}|{namespace}|{event_id}".encode("utf-8"))

    assert actual == int.from_bytes(expected_digest[:8], byteorder="big")


@pytest.mark.parametrize("count", [0, 2])
def test_sample_random_items_honors_exclusions_and_rng(count):
    rng = random.Random(7)

    sampled = CandidateGenerator._sample_random_items(
        full_item_ids=[1, 2, 3, 4],
        count=count,
        excluded={1},
        rng=rng,
        event_id="e1",
        purpose="测试负例",
    )

    assert len(sampled) == count
    assert len(set(sampled)) == count
    assert set(sampled).issubset({2, 3, 4})


def test_sample_random_items_rejects_insufficient_catalog():
    with pytest.raises(ValueError, match="事件 e1 的测试负例不足.*禁止使用重复物品"):
        CandidateGenerator._sample_random_items(
            full_item_ids=[1, 2],
            count=2,
            excluded={1},
            rng=random.Random(1),
            event_id="e1",
            purpose="测试负例",
        )


@pytest.mark.parametrize(
    "scores",
    [
        pytest.param([1, "2.5", -3], id="convertible-values"),
        pytest.param([], id="empty-for-zero-candidates"),
    ],
)
def test_validate_teacher_scores_converts_valid_values(scores):
    values = CandidateGenerator._validate_teacher_scores(scores, len(scores), "e1")

    assert values == [float(score) for score in scores]
    assert all(type(value) is float for value in values)


def test_validate_teacher_scores_rejects_non_iterable_scores():
    with pytest.raises(TypeError, match="必须返回可迭代的评分序列"):
        CandidateGenerator._validate_teacher_scores(None, 1, "e1")


def test_validate_teacher_scores_rejects_unconvertible_scores():
    with pytest.raises(TypeError, match="教师评分包含无法转换为数值的元素"):
        CandidateGenerator._validate_teacher_scores([object()], 1, "e1")


def test_validate_teacher_scores_rejects_count_mismatch():
    with pytest.raises(ValueError, match="教师评分数量错误：候选数 2，评分数 1"):
        CandidateGenerator._validate_teacher_scores([1.0], 2, "e1")


@pytest.mark.parametrize("score", [float("nan"), float("inf"), float("-inf")])
def test_validate_teacher_scores_rejects_non_finite_values(score):
    with pytest.raises(ValueError, match="包含 NaN 或 Inf"):
        CandidateGenerator._validate_teacher_scores([score], 1, "e1")


@pytest.mark.parametrize(
    ("candidates", "expected_message"),
    [
        pytest.param([3, 4, 5], "不是 4 个", id="wrong-count"),
        pytest.param([3, 3, 4, 5], "不能包含重复值", id="duplicate"),
        pytest.param([2, 3, 4, 5], "当前正例被用作评分负例", id="positive-leak"),
        pytest.param([1, 3, 4, 5], "严格历史物品被用作评分负例", id="history-leak"),
        pytest.param([99, 3, 4, 5], "目录之外的评分候选", id="outside-catalog"),
    ],
)
def test_validate_score_candidates_enforces_all_set_constraints(candidates, expected_message):
    with pytest.raises(ValueError, match=expected_message):
        CandidateGenerator._validate_score_candidates(
            score_candidates=candidates,
            positive_item_id=2,
            history_item_set=frozenset({1}),
            full_item_set=frozenset(range(1, 9)),
            event_id="e1",
            candidate_size=4,
        )


def test_build_score_candidates_samples_only_history_when_pool_is_sufficient():
    generator = make_generator()

    score, history, random_fill = generator._build_score_candidates(
        eligible_history_items=[3, 4, 5, 6],
        history_item_set=frozenset({1}),
        positive_item_id=2,
        full_item_ids=tuple(range(1, 9)),
        full_item_set=frozenset(range(1, 9)),
        event_id="e1",
    )

    assert len(score) == 4
    assert set(score) == {3, 4, 5, 6}
    assert set(history) == {3, 4, 5, 6}
    assert random_fill == []


def test_build_score_candidates_fills_history_shortfall_without_duplicates():
    generator = make_generator()

    score, history, random_fill = generator._build_score_candidates(
        eligible_history_items=[3],
        history_item_set=frozenset({1}),
        positive_item_id=2,
        full_item_ids=tuple(range(1, 9)),
        full_item_set=frozenset(range(1, 9)),
        event_id="e1",
    )

    assert len(score) == len(set(score)) == 4
    assert history == [3]
    assert len(random_fill) == 3
    assert score == history + random_fill
    assert not {1, 2}.intersection(score)


@pytest.mark.parametrize(
    ("scores", "expected_ids", "expected_history_count"),
    [
        pytest.param([0.1, 0.9, 0.5, 0.7], [4], 1, id="score-descending"),
        pytest.param([0.5, 0.5, 0.1, 0.5], [3], 0, id="equal-score-item-id-ascending"),
    ],
)
def test_select_train_hard_negatives_orders_and_counts_sources(
    scores,
    expected_ids,
    expected_history_count,
):
    generator = make_generator()

    selected, history_count, random_count = generator._select_train_hard_negatives(
        score_candidates=[3, 4, 5, 6],
        history_score_candidates=[4, 5],
        score_values=scores,
    )

    assert selected == expected_ids
    assert history_count == expected_history_count
    assert random_count == generator.hard_negative_count - expected_history_count


def make_candidate_event():
    return pd.Series({"event_id": "e1", "user_id": 7, "item_id": 1, "event_time": 100})


def test_build_candidate_row_returns_labels_roles_and_order_hash():
    generator = make_generator()

    row = generator._build_candidate_row(
        event=make_candidate_event(),
        candidate_ids=[1, 2, 3, 4],
        candidate_roles=["positive", "hard_negative", "random_negative", "random_negative"],
        history_item_set=frozenset({9}),
        full_item_set=frozenset({1, 2, 3, 4, 9}),
    )

    assert row == {
        "event_id": "e1",
        "user_id": 7,
        "item_id": 1,
        "event_time": 100,
        "candidate_ids": [1, 2, 3, 4],
        "positive_index": 0,
        "hard_labels": [1, 0, 0, 0],
        "candidate_roles": ["positive", "hard_negative", "random_negative", "random_negative"],
        "candidate_order_hash": canonical_hash([1, 2, 3, 4]),
    }


@pytest.mark.parametrize(
    ("case", "expected_message"),
    [
        pytest.param("candidate_count", "最终候选数量不是 4", id="candidate-count"),
        pytest.param("role_count", "候选角色数量不一致", id="role-count"),
        pytest.param("duplicate", "最终候选.*不能包含重复值", id="duplicate"),
        pytest.param("positive_not_first", "正例必须位于候选首位", id="positive-not-first"),
        pytest.param("history_negative", "负例包含严格历史物品", id="history-negative"),
        pytest.param("outside_catalog", "全量目录之外的候选", id="outside-catalog"),
        pytest.param("multiple_positive", "必须且只能有一个正例", id="multiple-positive"),
    ],
)
def test_build_candidate_row_rejects_invalid_candidates(case, expected_message):
    generator = make_generator()
    candidate_ids = [1, 2, 3, 4]
    roles = ["positive", "hard_negative", "random_negative", "random_negative"]
    history = frozenset({9})
    catalog = frozenset({1, 2, 3, 4, 9, 99})
    if case == "candidate_count":
        candidate_ids = candidate_ids[:-1]
        roles = roles[:-1]
    elif case == "role_count":
        roles = roles[:-1]
    elif case == "duplicate":
        candidate_ids = [1, 2, 2, 4]
    elif case == "positive_not_first":
        candidate_ids = [2, 1, 3, 4]
    elif case == "history_negative":
        history = frozenset({2})
    elif case == "outside_catalog":
        candidate_ids = [1, 2, 3, 99]
        catalog = frozenset({1, 2, 3, 4})
    elif case == "multiple_positive":
        roles = ["positive", "positive", "random_negative", "random_negative"]

    with pytest.raises(ValueError, match=expected_message):
        generator._build_candidate_row(
            make_candidate_event(), candidate_ids, roles, history, catalog
        )


def test_generate_eval_builds_deterministic_unique_candidates_for_every_event():
    events = make_train_events()
    artifacts = StrictHistoryBuilder().build(events)
    accessor = HistoryAccessor(artifacts)
    full_item_pool, _ = make_pools(events)
    generator = make_generator()

    first = generator.generate_eval(events, accessor, full_item_pool)
    second = generator.generate_eval(events, accessor, full_item_pool)

    pd.testing.assert_frame_equal(first, second)
    assert first["event_id"].tolist() == ["e0", "e1", "e2"]
    for row, event in zip(first.to_dict("records"), events.to_dict("records"), strict=True):
        candidate_ids = row["candidate_ids"]
        assert len(candidate_ids) == len(set(candidate_ids)) == 4
        assert candidate_ids[0] == event["item_id"]
        assert row["positive_index"] == 0
        assert row["hard_labels"] == [1, 0, 0, 0]
        assert row["candidate_roles"] == ["positive", *["random_negative"] * 3]
        assert row["history_length"] == event["event_time"] - 1
        assert row["candidate_order_hash"] == canonical_hash(candidate_ids)


def test_generate_train_skips_empty_history_and_batches_teacher_scoring(capsys):
    events = make_train_events()
    artifacts = StrictHistoryBuilder().build(events)
    accessor = HistoryAccessor(artifacts)
    full_item_pool, cumulative_item_pool = make_pools(events)
    generator = make_generator(teacher_score_batch_size=2)
    teacher_score_fn = Mock(
        side_effect=lambda event_rows, history_rows, candidate_rows: [
            [float(item_id) for item_id in candidate_ids]
            for candidate_ids in candidate_rows
        ]
    )

    result = generator.generate_train(
        events,
        accessor,
        full_item_pool,
        cumulative_item_pool,
        teacher_score_fn,
        teacher_version="teacher-v1",
    )

    assert result["event_id"].tolist() == ["e1", "e2"]
    assert "事件 e0 缺少严格历史事件" in capsys.readouterr().out

    # 三个输入事件按 batch_size=2 分为 [e0, e1]、[e2]；e0 跳过历史校验后，
    # 两个事件批次分别只包含一个待评分事件。
    teacher_calls = teacher_score_fn.call_args_list
    assert teacher_score_fn.call_count == 2
    assert [
        [row["event_id"] for row in current_call.args[0]]
        for current_call in teacher_calls
    ] == [["e1"], ["e2"]]
    assert all(
        len(candidate_ids) == 4
        for current_call in teacher_calls
        for candidate_ids in current_call.args[2]
    )
    assert (result["teacher_version"] == "teacher-v1").all()
    assert (result["history_pool_size"] == 0).all()
    assert (result["score_random_fill_count"] == 4).all()
    assert (result["hard_negative_from_history_count"] == 0).all()
    assert (result["hard_negative_from_random_fill_count"] == 1).all()
    assert (result["final_random_negative_count"] == 2).all()
    for row in result.to_dict("records"):
        assert len(row["candidate_ids"]) == len(set(row["candidate_ids"])) == 4
        assert row["candidate_roles"] == [
            "positive",
            "hard_negative",
            "random_negative",
            "random_negative",
        ]
        assert row["score_candidate_order_hash"] == canonical_hash(row["score_candidates"])


def test_generate_train_rejects_cumulative_items_outside_full_catalog():
    events = make_train_events()
    full_item_pool, _ = make_pools(events)
    cumulative_item_pool = SlidingCumulativeItemPool().build(
        pd.DataFrame([{"event_id": "outside", "item_id": 999, "event_time": 1}])
    )

    with pytest.raises(ValueError, match="累积物品池中存在全量物品目录之外"):
        make_generator().generate_train(
            events,
            HistoryAccessor(StrictHistoryBuilder().build(events)),
            full_item_pool,
            cumulative_item_pool,
            Mock(),
        )


def test_generate_train_rejects_mismatched_history_lengths_before_teacher_call():
    events = make_train_events().iloc[[1]].reset_index(drop=True)
    full_item_pool, cumulative_item_pool = make_pools(make_train_events())
    accessor = Mock()
    accessor.get.return_value = {
        "history_item_ids": [10],
        "history_event_times": [],
        "history_length": 1,
    }
    teacher_score_fn = Mock()

    with pytest.raises(ValueError, match="历史物品与历史时间数量不一致"):
        make_generator().generate_train(
            events,
            accessor,
            full_item_pool,
            cumulative_item_pool,
            teacher_score_fn,
        )

    teacher_score_fn.assert_not_called()


def test_generate_train_rejects_teacher_batch_size_mismatch():
    events = make_train_events().iloc[[1]].reset_index(drop=True)
    full_item_pool, cumulative_item_pool = make_pools(make_train_events())
    accessor = HistoryAccessor(StrictHistoryBuilder().build(make_train_events()))

    with pytest.raises(ValueError, match="序列长度不一致"):
        make_generator().generate_train(
            events,
            accessor,
            full_item_pool,
            cumulative_item_pool,
            teacher_score_fn=lambda events, histories, candidates: [],
        )


def test_generate_train_and_eval_return_empty_schema_for_empty_events():
    events = make_train_events().iloc[0:0]
    artifacts = StrictHistoryBuilder().build(events)
    accessor = HistoryAccessor(artifacts)
    full_item_pool, cumulative_item_pool = make_pools(make_train_events())
    generator = make_generator()

    train = generator.generate_train(
        events, accessor, full_item_pool, cumulative_item_pool, Mock()
    )
    evaluation = generator.generate_eval(events, accessor, full_item_pool)

    assert train.empty
    assert evaluation.empty
    assert train.columns.tolist() == CandidateGenerator.BASE_COLUMNS + [
        "history_length", "teacher_version", "history_pool_size",
        "score_random_fill_count", "hard_negative_from_history_count",
        "hard_negative_from_random_fill_count", "final_random_negative_count",
        "score_candidates", "score_candidate_order_hash", "schema_version", "history_hash",
    ]
    assert evaluation.columns.tolist() == CandidateGenerator.BASE_COLUMNS + [
        "history_length", "schema_version", "history_hash",
    ]


def test_generate_train_skips_whole_batch_when_all_histories_empty(capsys):
    # batch_size=1 时 e0 独占首个批次且缺少严格历史，pending 为空，
    # 该批次必须跳过教师评分，且不影响后续批次。
    events = make_train_events()
    artifacts = StrictHistoryBuilder().build(events)
    accessor = HistoryAccessor(artifacts)
    full_item_pool, cumulative_item_pool = make_pools(events)
    teacher_score_fn = Mock(
        side_effect=lambda event_rows, history_rows, candidate_rows: [
            [float(item_id) for item_id in candidate_ids]
            for candidate_ids in candidate_rows
        ]
    )

    result = make_generator(teacher_score_batch_size=1).generate_train(
        events,
        accessor,
        full_item_pool,
        cumulative_item_pool,
        teacher_score_fn,
    )

    assert result["event_id"].tolist() == ["e1", "e2"]
    assert "事件 e0 缺少严格历史事件" in capsys.readouterr().out
    assert [
        [row["event_id"] for row in current_call.args[0]]
        for current_call in teacher_score_fn.call_args_list
    ] == [["e1"], ["e2"]]


def test_generate_train_returns_empty_schema_when_every_event_lacks_history(capsys):
    events = make_train_events().iloc[[0]].reset_index(drop=True)
    artifacts = StrictHistoryBuilder().build(events)
    accessor = HistoryAccessor(artifacts)
    full_item_pool, cumulative_item_pool = make_pools(make_train_events())
    teacher_score_fn = Mock()

    result = make_generator().generate_train(
        events,
        accessor,
        full_item_pool,
        cumulative_item_pool,
        teacher_score_fn,
    )

    assert result.empty
    assert result.columns.tolist() == CandidateGenerator.BASE_COLUMNS + [
        "history_length", "teacher_version", "history_pool_size",
        "score_random_fill_count", "hard_negative_from_history_count",
        "hard_negative_from_random_fill_count", "final_random_negative_count",
        "score_candidates", "score_candidate_order_hash", "schema_version", "history_hash",
    ]
    teacher_score_fn.assert_not_called()
    assert "事件 e0 缺少严格历史事件" in capsys.readouterr().out
