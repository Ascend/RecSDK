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

"""rec_distill.data.pipeline 的最小粒度单元测试。"""

import json
from pathlib import Path
from unittest.mock import Mock
from dataclasses import replace

import pytest
import pandas as pd

from rec_distill.data.artifacts import DataFiles
from rec_distill.core.hashing import compute_file_sha256
from rec_distill.data.history import StrictHistoryBuilder
from rec_distill.data.builder import ML1MEventTableBuilder
from rec_distill.data.item_pools import FullItemPool, SlidingCumulativeItemPool
from rec_distill.data.pipeline import (
    DataConfig,
    DataPipeline,
    PreparedData,
)


def make_config(**overrides):
    parameters = {
        "dataset_name": "ml-1m",
        "raw_path": "/raw/ml1m",
        "output_dir": "/output/data",
        "dataset_version": "ml1m-test-v1",
        "train_ratio": 0.5,
        "validation_ratio": 0.25,
        "seed": 42,
        "candidate_size": 4,
        "hard_negative_count": 1,
        "train_random_negative_count": 2,
        "eval_random_negative_count": 3,
        "teacher_score_batch_size": 2,
    }
    parameters.update(overrides)
    return DataConfig(**parameters)


def make_split_events():
    return pd.DataFrame(
        [
            {"event_id": "e1", "user_id": 1, "item_id": 10, "event_time": 1, "label": 1, "split": "train"},
            {"event_id": "e2", "user_id": 1, "item_id": 11, "event_time": 2, "label": 0, "split": "train"},
            {"event_id": "e3", "user_id": 1, "item_id": 12, "event_time": 3, "label": 1, "split": "validation"},
            {"event_id": "e4", "user_id": 1, "item_id": 13, "event_time": 4, "label": 1, "split": "test"},
        ]
    )


def make_prepared_data():
    split_events = make_split_events()
    history_artifacts = StrictHistoryBuilder().build(split_events)
    full_item_pool = FullItemPool().build(split_events)
    cumulative_item_pool = SlidingCumulativeItemPool().build(
        split_events.loc[split_events["split"] == "train"]
    )
    validation_candidates = split_events.loc[
        split_events["split"] == "validation", ["event_id"]
    ].reset_index(drop=True)
    test_candidates = split_events.loc[
        split_events["split"] == "test", ["event_id"]
    ].reset_index(drop=True)
    return PreparedData(
        events=split_events.drop(columns=["split"]).copy(),
        split_events=split_events,
        history_artifacts=history_artifacts,
        full_item_pool=full_item_pool,
        cumulative_item_pool=cumulative_item_pool,
        validation_candidates=validation_candidates,
        test_candidates=test_candidates,
    )


def test_data_config_explicit_values_match_training_candidate_contract():
    config = DataConfig(
        dataset_name="ml-1m",
        raw_path="/raw",
        output_dir="/output",
        dataset_version="ml1m_v1",
        train_ratio=0.8,
        validation_ratio=0.1,
        seed=42,
        candidate_size=128,
        hard_negative_count=32,
        train_random_negative_count=95,
        eval_random_negative_count=127,
        teacher_score_batch_size=64,
    )

    assert config.dataset_version == "ml1m_v1"
    assert config.train_ratio == 0.8
    assert config.validation_ratio == 0.1
    assert config.seed == 42
    assert config.candidate_size == 128
    assert config.hard_negative_count == 32
    assert config.train_random_negative_count == 95
    assert config.eval_random_negative_count == 127
    assert config.teacher_score_batch_size == 64


@pytest.mark.parametrize(
    ("overrides", "expected_message"),
    [
        pytest.param({"dataset_name": ""}, "dataset_name 不能为空", id="empty-dataset"),
        pytest.param({"raw_path": ""}, "raw_path 不能为空", id="empty-raw-path"),
        pytest.param({"output_dir": ""}, "output_dir 不能为空", id="empty-output"),
        pytest.param({"dataset_version": ""}, "dataset_version 不能为空", id="empty-version"),
        pytest.param({"train_ratio": 0}, "train_ratio 必须位于", id="zero-train-ratio"),
        pytest.param({"train_ratio": 1}, "train_ratio 必须位于", id="one-train-ratio"),
        pytest.param({"validation_ratio": 0}, "validation_ratio 必须位于", id="zero-validation-ratio"),
        pytest.param({"validation_ratio": 1}, "validation_ratio 必须位于", id="one-validation-ratio"),
        pytest.param({"train_ratio": 0.7, "validation_ratio": 0.3}, "必须小于 1", id="ratio-sum"),
        pytest.param({"candidate_size": 5}, "必须等于 candidate_size", id="train-candidate-equation"),
        pytest.param({"hard_negative_count": 2}, "必须等于 candidate_size", id="hard-negative-equation"),
        pytest.param({"eval_random_negative_count": 2}, "eval_random_negative_count 必须等于", id="eval-candidate-equation"),
    ],
)
def test_data_config_rejects_invalid_strings_ratios_and_count_equations(
    overrides,
    expected_message,
):
    with pytest.raises(ValueError, match=expected_message):
        make_config(**overrides)


@pytest.mark.parametrize(
    "field",
    [
        "candidate_size",
        "hard_negative_count",
        "train_random_negative_count",
        "eval_random_negative_count",
        "teacher_score_batch_size",
    ],
)
@pytest.mark.parametrize("invalid_value", [0, -1, 1.5, True])
def test_data_config_rejects_non_positive_or_non_integer_counts(field, invalid_value):
    with pytest.raises(ValueError, match=f"{field} 必须是正整数"):
        make_config(**{field: invalid_value})


def test_data_config_test_ratio_is_exact_remainder():
    config = make_config(train_ratio=0.6, validation_ratio=0.25)

    assert config.test_ratio == pytest.approx(0.15)


def test_data_config_hash_is_stable_and_excludes_output_location():
    first = make_config(output_dir="/output/a")
    second = make_config(output_dir="/output/b")
    changed_seed = make_config(output_dir="/output/a", seed=43)

    assert first.config_sha256() == second.config_sha256()
    assert first.config_sha256() != changed_seed.config_sha256()
    assert len(first.config_sha256()) == 64


@pytest.mark.parametrize(
    ("split", "property_name"),
    [
        pytest.param("train", "train_events", id="train"),
        pytest.param("validation", "validation_events", id="validation"),
        pytest.param("test", "test_events", id="test"),
    ],
)
def test_prepared_data_split_accessors_return_only_reset_split(split, property_name):
    prepared = make_prepared_data()

    direct = prepared.events_in_split(split)
    via_property = getattr(prepared, property_name)

    expected_ids = prepared.split_events.loc[
        prepared.split_events["split"] == split, "event_id"
    ].tolist()
    assert direct["event_id"].tolist() == expected_ids
    assert via_property["event_id"].tolist() == expected_ids
    assert direct.index.tolist() == list(range(len(expected_ids)))
    pd.testing.assert_frame_equal(direct, via_property)


def test_data_pipeline_initializes_components_and_independent_committers(tmp_path):
    config = make_config(output_dir=str(tmp_path))

    pipeline = DataPipeline(config)

    assert isinstance(pipeline.event_builder, ML1MEventTableBuilder)
    assert pipeline.global_splitter.train_ratio == config.train_ratio
    assert pipeline.global_splitter.validation_ratio == config.validation_ratio
    assert pipeline.candidate_generator.candidate_size == 4
    assert pipeline.candidate_generator.hard_negative_count == 1
    assert pipeline.base_committer.output_dir == tmp_path / "base"
    assert pipeline.train_candidate_committer.output_dir == tmp_path / "train_candidates"
    assert pipeline.base_committer is not pipeline.train_candidate_committer


def test_prepare_base_builds_history_pools_and_complete_eval_candidates(tmp_path):
    pipeline = DataPipeline(make_config(output_dir=str(tmp_path)))
    raw_events = make_split_events().drop(columns=["split"])
    split_events = make_split_events()
    pipeline.event_builder = Mock()
    pipeline.event_builder.build.return_value = raw_events
    pipeline.global_splitter = Mock()
    pipeline.global_splitter.split.return_value = split_events
    pipeline.candidate_generator = Mock()
    pipeline.candidate_generator.generate_eval.side_effect = (
        lambda split_events, **kwargs: split_events[["event_id"]].copy()
    )

    prepared = pipeline.prepare_base()

    pipeline.event_builder.build.assert_called_once_with(pipeline.config.raw_path)
    pipeline.global_splitter.split.assert_called_once_with(raw_events)
    assert prepared.events is raw_events
    assert prepared.split_events is split_events
    assert prepared.full_item_pool.item_ids == (10, 11, 12, 13)
    assert prepared.cumulative_item_pool.item_ids == (10, 11)
    assert prepared.validation_candidates["event_id"].tolist() == ["e3"]
    assert prepared.test_candidates["event_id"].tolist() == ["e4"]
    assert pipeline.candidate_generator.generate_eval.call_count == 2


@pytest.mark.parametrize("missing_split", ["train", "validation", "test"])
def test_validate_splits_rejects_each_missing_partition(missing_split):
    split_events = make_split_events()
    split_events = split_events.loc[split_events["split"] != missing_split]

    with pytest.raises(ValueError, match=f"全局切分缺少数据.*{missing_split}"):
        DataPipeline._validate_splits(split_events)


def test_validate_splits_accepts_all_required_partitions():
    assert DataPipeline._validate_splits(make_split_events()) is None


def test_load_committed_manifest_rejects_missing_file(tmp_path):
    with pytest.raises(RuntimeError, match="基础数据尚未完整提交"):
        DataPipeline._load_committed_manifest(tmp_path / "missing.json")


def test_load_committed_manifest_rejects_non_complete_status(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"status": "partial"}), encoding="utf-8")

    with pytest.raises(RuntimeError, match="不是 complete 状态"):
        DataPipeline._load_committed_manifest(path)


def test_load_committed_manifest_returns_complete_json(tmp_path):
    path = tmp_path / "manifest.json"
    expected = {"status": "complete", "dataset_version": "v1"}
    path.write_text(json.dumps(expected), encoding="utf-8")

    assert DataPipeline._load_committed_manifest(path) == expected


def make_train_coverage_inputs():
    split_events = make_split_events()
    train_events = split_events.loc[split_events["split"] == "train"].reset_index(drop=True)
    history = StrictHistoryBuilder().build(split_events).event_history_index
    history = history.loc[history["event_id"].isin(["e1", "e2"])].reset_index(drop=True)
    candidates = pd.Series(["e2"], name="event_id")
    return train_events, history, candidates


def test_validate_train_candidate_coverage_returns_empty_history_skip_set():
    train_events, history, candidates = make_train_coverage_inputs()

    skipped = DataPipeline.validate_train_candidate_coverage(train_events, history, candidates)

    assert skipped == frozenset({"e1"})
    assert len(train_events) == len(candidates) + len(skipped)


@pytest.mark.parametrize(
    ("case", "expected_message"),
    [
        pytest.param("duplicate_train", "训练事件 event_id 存在重复", id="duplicate-train"),
        pytest.param("duplicate_history", "历史索引 event_id 存在重复", id="duplicate-history"),
        pytest.param("missing_history", "必须各自拥有唯一的历史索引", id="missing-history"),
        pytest.param("inconsistent_empty_flags", "history_end 与 history_length 不一致", id="inconsistent-empty-flags"),
        pytest.param("all_empty", "没有具备严格历史的训练事件", id="all-empty"),
        pytest.param("duplicate_candidates", "固定训练候选 event_id 存在重复", id="duplicate-candidates"),
        pytest.param("missing_candidate", "ID 集必须等于", id="missing-candidate"),
        pytest.param("extra_candidate", "ID 集必须等于", id="extra-candidate"),
    ],
)
def test_validate_train_candidate_coverage_rejects_every_broken_invariant(
    case,
    expected_message,
):
    train_events, history, candidates = make_train_coverage_inputs()
    if case == "duplicate_train":
        train_events = pd.concat([train_events, train_events.iloc[[1]]], ignore_index=True)
    elif case == "duplicate_history":
        history = pd.concat([history, history.iloc[[1]]], ignore_index=True)
    elif case == "missing_history":
        history = history.iloc[[0]].copy()
    elif case == "inconsistent_empty_flags":
        history.loc[history["event_id"] == "e2", "history_length"] = 0
    elif case == "all_empty":
        history["history_end"] = 0
        history["history_length"] = 0
    elif case == "duplicate_candidates":
        candidates = pd.Series(["e2", "e2"])
    elif case == "missing_candidate":
        candidates = pd.Series([], dtype=str)
    elif case == "extra_candidate":
        candidates = pd.Series(["e2", "e3"])

    with pytest.raises(ValueError, match=expected_message):
        DataPipeline.validate_train_candidate_coverage(train_events, history, candidates)


@pytest.mark.parametrize("split", ["validation", "test"])
@pytest.mark.parametrize(
    ("case", "expected_message"),
    [
        pytest.param("duplicate_event", "事件 event_id 存在重复", id="duplicate-event"),
        pytest.param("duplicate_candidate", "固定评测候选 event_id 存在重复", id="duplicate-candidate"),
        pytest.param("coverage_mismatch", "固定评测候选未准确覆盖对应事件", id="coverage-mismatch"),
    ],
)
def test_validate_eval_candidate_coverage_enforces_unique_exact_sets(
    split,
    case,
    expected_message,
):
    prepared = make_prepared_data()
    if case == "duplicate_event":
        extra = prepared.split_events.loc[prepared.split_events["split"] == split]
        prepared = replace(
            prepared,
            split_events=pd.concat([prepared.split_events, extra], ignore_index=True),
        )
    elif case == "duplicate_candidate":
        attribute = f"{split}_candidates"
        candidates = getattr(prepared, attribute)
        prepared = replace(
            prepared,
            **{attribute: pd.concat([candidates, candidates.iloc[[0]]], ignore_index=True)},
        )
    elif case == "coverage_mismatch":
        attribute = f"{split}_candidates"
        candidates = getattr(prepared, attribute).copy()
        candidates["event_id"] = "unexpected"
        prepared = replace(prepared, **{attribute: candidates})

    with pytest.raises(ValueError, match=f"{split}.*{expected_message}"):
        DataPipeline._validate_eval_candidate_coverage(prepared)


def test_validate_eval_candidate_coverage_accepts_exact_candidate_sets():
    assert DataPipeline._validate_eval_candidate_coverage(make_prepared_data()) is None


def test_build_base_summary_has_exact_counts_ratios_and_history_metrics(tmp_path):
    pipeline = DataPipeline(make_config(output_dir=str(tmp_path)))
    prepared = make_prepared_data()

    summary = pipeline._build_base_summary(prepared)

    assert summary["event_count"] == 4
    assert summary["split_event_counts"] == {"train": 2, "validation": 1, "test": 1}
    assert summary["split_ratios"] == {"train": 0.5, "validation": 0.25, "test": 0.25}
    assert summary["seed"] == 42
    assert summary["full_item_count"] == 4
    assert summary["cumulative_train_item_count"] == 2
    assert summary["eval_candidate_event_counts"] == {"validation": 1, "test": 1}
    assert summary["eval_candidate_size"] == 4
    assert summary["eval_random_negative_count"] == 3
    assert summary["history"]["user_count"] == 1
    assert summary["history"]["event_count"] == 4
    assert summary["history"]["stored_sequence_event_count"] == 4
    assert summary["history"]["max_user_event_count"] == 4
    assert summary["history"]["max_history_length"] == 3


def test_commit_base_writes_all_artifacts_and_invalidates_old_train_manifest(tmp_path):
    pipeline = DataPipeline(make_config(output_dir=str(tmp_path)))
    prepared = make_prepared_data()
    old_train_manifest = tmp_path / "old_train_manifest.json"
    old_train_manifest.write_text("old", encoding="utf-8")
    pipeline.base_committer = Mock()
    expected_manifest = {"status": "complete"}
    pipeline.base_committer.commit.return_value = expected_manifest
    pipeline.train_candidate_committer = Mock()
    pipeline.train_candidate_committer.manifest_path = old_train_manifest
    pipeline._build_base_summary = Mock(return_value={"summary": 1})

    result = pipeline.commit_base(prepared)

    assert result is expected_manifest
    assert not old_train_manifest.exists()
    pipeline.base_committer.begin.assert_called_once_with()
    assert pipeline.base_committer.write_dataframe.call_count == 6
    assert pipeline.base_committer.write_json.call_count == 2
    commit_kwargs = pipeline.base_committer.commit.call_args.kwargs
    assert commit_kwargs["dataset_version"] == pipeline.config.dataset_version
    assert commit_kwargs["config_sha256"] == pipeline.config.config_sha256()
    assert commit_kwargs["required_files"] == [
        DataFiles.EVENTS,
        DataFiles.SPLIT_EVENTS,
        DataFiles.USER_SEQUENCES,
        DataFiles.EVENT_HISTORY_INDEX,
        DataFiles.FULL_ITEM_POOL,
        DataFiles.CUMULATIVE_ITEM_POOL,
        DataFiles.VALIDATION_CANDIDATES,
        DataFiles.TEST_CANDIDATES,
    ]
    assert commit_kwargs["summary"] == {"summary": 1}
    pipeline.base_committer.abort.assert_not_called()


def test_commit_base_aborts_when_any_artifact_write_fails(tmp_path):
    pipeline = DataPipeline(make_config(output_dir=str(tmp_path)))
    pipeline.base_committer = Mock()
    pipeline.base_committer.write_dataframe.side_effect = RuntimeError("disk failed")
    pipeline.train_candidate_committer = Mock()
    pipeline.train_candidate_committer.manifest_path = tmp_path / "missing.json"

    with pytest.raises(RuntimeError, match="disk failed"):
        pipeline.commit_base(make_prepared_data())

    pipeline.base_committer.abort.assert_called_once_with()
    pipeline.base_committer.commit.assert_not_called()


def test_generate_train_candidates_delegates_and_validates_exact_coverage(tmp_path):
    pipeline = DataPipeline(make_config(output_dir=str(tmp_path)))
    prepared = make_prepared_data()
    expected = pd.DataFrame({"event_id": ["e2"]})
    pipeline.candidate_generator = Mock()
    pipeline.candidate_generator.generate_train.return_value = expected
    pipeline.validate_train_candidate_coverage = Mock(return_value=frozenset({"e1"}))
    teacher_score_fn = Mock()

    actual = pipeline.generate_train_candidates(
        prepared, teacher_score_fn, teacher_version="teacher-v2"
    )

    assert actual is expected
    call_kwargs = pipeline.candidate_generator.generate_train.call_args.kwargs
    assert call_kwargs["train_events"]["event_id"].tolist() == ["e1", "e2"]
    assert call_kwargs["full_item_pool"] is prepared.full_item_pool
    assert call_kwargs["cumulative_item_pool"] is prepared.cumulative_item_pool
    assert call_kwargs["teacher_score_fn"] is teacher_score_fn
    assert call_kwargs["teacher_version"] == "teacher-v2"
    pipeline.validate_train_candidate_coverage.assert_called_once()


@pytest.mark.parametrize(
    ("teacher_version", "checkpoint_hash", "expected_message"),
    [
        pytest.param("", "checkpoint", "teacher_version 不能为空", id="empty-teacher-version"),
        pytest.param("teacher", "", "teacher_checkpoint_sha256 不能为空", id="empty-checkpoint"),
    ],
)
def test_commit_train_candidates_rejects_missing_teacher_binding(
    tmp_path,
    teacher_version,
    checkpoint_hash,
    expected_message,
):
    pipeline = DataPipeline(make_config(output_dir=str(tmp_path)))

    with pytest.raises(ValueError, match=expected_message):
        pipeline.commit_train_candidates(
            pd.DataFrame({"event_id": ["e2"]}), teacher_version, checkpoint_hash
        )


def test_commit_train_candidates_binds_base_and_teacher_and_reports_skips(
    tmp_path,
    monkeypatch,
):
    pipeline = DataPipeline(make_config(output_dir=str(tmp_path)))
    candidates = pd.DataFrame({"event_id": ["e2"], "candidate_ids": [[11, 20, 21, 22]]})
    split_events = make_split_events()
    history = StrictHistoryBuilder().build(split_events).event_history_index
    base_manifest_path = pipeline.base_committer.manifest_path
    base_manifest_path.write_text("base-manifest", encoding="utf-8")
    pipeline._load_committed_manifest = Mock(
        return_value={"dataset_version": "base-v1", "config_sha256": "base-config"}
    )
    pipeline.train_candidate_committer = Mock()
    expected_manifest = {"status": "complete"}
    pipeline.train_candidate_committer.commit.return_value = expected_manifest

    def fake_read_parquet(path, columns, engine):
        assert engine == "pyarrow"
        if Path(path).name == DataFiles.SPLIT_EVENTS:
            assert columns == ["event_id", "split"]
            return split_events[columns]
        assert Path(path).name == DataFiles.EVENT_HISTORY_INDEX
        assert columns == ["event_id", "history_end", "history_length"]
        return history[columns]

    monkeypatch.setattr(pd, "read_parquet", fake_read_parquet)

    result = pipeline.commit_train_candidates(candidates, "teacher-v1", "checkpoint-hash")

    assert result is expected_manifest
    pipeline.train_candidate_committer.begin.assert_called_once_with()
    pipeline.train_candidate_committer.write_dataframe.assert_called_once_with(
        DataFiles.TRAIN_CANDIDATES, candidates, schema_version="train_candidates_v1"
    )
    commit_kwargs = pipeline.train_candidate_committer.commit.call_args.kwargs
    assert commit_kwargs["required_files"] == [DataFiles.TRAIN_CANDIDATES]
    assert len(commit_kwargs["config_sha256"]) == 64
    summary = commit_kwargs["summary"]
    assert summary["train_candidate_event_count"] == 1
    assert summary["train_source_event_count"] == 2
    assert summary["train_skipped_empty_strict_history_event_count"] == 1
    assert summary["train_candidate_coverage_policy"] == "skip_empty_strict_history_v1"
    assert summary["bindings"] == {
        "base_dataset_version": "base-v1",
        "base_config_sha256": "base-config",
        "base_manifest_sha256": compute_file_sha256(base_manifest_path),
        "teacher_version": "teacher-v1",
        "teacher_checkpoint_sha256": "checkpoint-hash",
    }


def test_commit_train_candidates_aborts_on_commit_write_failure(tmp_path, monkeypatch):
    pipeline = DataPipeline(make_config(output_dir=str(tmp_path)))
    candidates = pd.DataFrame({"event_id": ["e2"]})
    split_events = make_split_events()
    history = StrictHistoryBuilder().build(split_events).event_history_index
    pipeline.base_committer.manifest_path.write_text("base", encoding="utf-8")
    pipeline._load_committed_manifest = Mock(
        return_value={"dataset_version": "v1", "config_sha256": "config"}
    )
    pipeline.train_candidate_committer = Mock()
    pipeline.train_candidate_committer.write_dataframe.side_effect = RuntimeError("write failed")
    monkeypatch.setattr(
        pd,
        "read_parquet",
        Mock(side_effect=[split_events[["event_id", "split"]], history]),
    )

    with pytest.raises(RuntimeError, match="write failed"):
        pipeline.commit_train_candidates(candidates, "teacher", "checkpoint")

    pipeline.train_candidate_committer.abort.assert_called_once_with()
