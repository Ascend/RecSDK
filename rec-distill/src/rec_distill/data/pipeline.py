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

from __future__ import annotations

import json
from typing import Any
from pathlib import Path
from dataclasses import dataclass

import pandas as pd

from rec_distill.data.split import GlobalTimeSplitter
from rec_distill.data.builder import EventBuilderFactory
from rec_distill.core.hashing import canonical_hash, compute_file_sha256
from rec_distill.data.artifacts import (
    ArtifactCommitter,
    DataFiles,
)
from rec_distill.data.history import (
    HistoryArtifacts,
    StrictHistoryBuilder,
)
from rec_distill.data.item_pools import (
    FullItemPool,
    SlidingCumulativeItemPool,
)
from rec_distill.data.candidates import (
    CandidateGenerator,
    TeacherScoreFn,
    HistoryAccessor,
)


@dataclass(frozen=True)
class DataConfig:
    dataset_name: str
    raw_path: str
    output_dir: str
    dataset_version: str
    train_ratio: float
    validation_ratio: float
    seed: int
    candidate_size: int
    hard_negative_count: int
    train_random_negative_count: int
    eval_random_negative_count: int
    teacher_score_batch_size: int

    def __post_init__(self) -> None:
        if not self.dataset_name:
            raise ValueError(
                "dataset_name 不能为空"
            )

        if not self.raw_path:
            raise ValueError(
                "raw_path 不能为空"
            )

        if not self.output_dir:
            raise ValueError(
                "output_dir 不能为空"
            )

        if not self.dataset_version:
            raise ValueError(
                "dataset_version 不能为空"
            )

        if not 0 < self.train_ratio < 1:
            raise ValueError(
                "train_ratio 必须位于 (0, 1) 区间"
            )

        if not 0 < self.validation_ratio < 1:
            raise ValueError(
                "validation_ratio 必须位于 (0, 1) 区间"
            )

        if (
            self.train_ratio
            + self.validation_ratio
            >= 1
        ):
            raise ValueError(
                "train_ratio + validation_ratio "
                "必须小于 1"
            )

        for name in (
            "candidate_size",
            "hard_negative_count",
            "train_random_negative_count",
            "eval_random_negative_count",
            "teacher_score_batch_size",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(
                    f"{name} 必须是正整数，实际为 {value!r}"
                )

        if (
            1
            + self.hard_negative_count
            + self.train_random_negative_count
            != self.candidate_size
        ):
            raise ValueError(
                "1 + hard_negative_count + "
                "train_random_negative_count 必须等于 candidate_size"
            )

        if 1 + self.eval_random_negative_count != self.candidate_size:
            raise ValueError(
                "1 + eval_random_negative_count 必须等于 candidate_size"
            )

    @property
    def test_ratio(self) -> float:
        return (
            1.0
            - self.train_ratio
            - self.validation_ratio
        )

    def config_sha256(self) -> str:
        """计算影响基础数据内容的配置摘要。"""
        return canonical_hash(
            {
                "dataset_name": self.dataset_name,
                "dataset_version": self.dataset_version,
                "raw_path": self.raw_path,
                "train_ratio": self.train_ratio,
                "validation_ratio": (
                    self.validation_ratio
                ),
                "test_ratio": self.test_ratio,
                "seed": self.seed,
                "candidate_size": self.candidate_size,
                "hard_negative_count": self.hard_negative_count,
                "train_random_negative_count": (
                    self.train_random_negative_count
                ),
                "eval_random_negative_count": (
                    self.eval_random_negative_count
                ),
                "teacher_score_batch_size": (
                    self.teacher_score_batch_size
                ),
            }
        )


@dataclass(frozen=True)
class PreparedData:
    """教师训练前已经生产完成的数据。

    固定评测候选不依赖教师，因此也在该阶段生成。
    """

    events: pd.DataFrame
    split_events: pd.DataFrame
    history_artifacts: HistoryArtifacts
    full_item_pool: FullItemPool
    cumulative_item_pool: SlidingCumulativeItemPool
    validation_candidates: pd.DataFrame
    test_candidates: pd.DataFrame

    def events_in_split(
        self,
        split: str,
    ) -> pd.DataFrame:
        return self.split_events.loc[
            self.split_events["split"] == split
        ].reset_index(drop=True)

    @property
    def train_events(self) -> pd.DataFrame:
        return self.events_in_split("train")

    @property
    def validation_events(self) -> pd.DataFrame:
        return self.events_in_split("validation")

    @property
    def test_events(self) -> pd.DataFrame:
        return self.events_in_split("test")


class DataPipeline:
    """数据生产、固定候选生成和分阶段落盘编排器。

    提交阶段：
    1. 基础数据与固定评测候选先提交；
    2. 外部 TeacherRunner 可反复读取基础数据进行训练调试；
    3. 教师冻结后，生成并提交固定训练候选。

    本类不负责教师训练。
    """
    DEFAULT_TEACHER_VERSION = "hstu_fulltrain_v1"

    def __init__(
        self,
        config: DataConfig,
    ) -> None:
        self.config = config
        self.output_dir = Path(self.config.output_dir)

        self.base_dir = self.output_dir / "base"
        self.train_candidates_dir = (
            self.output_dir / "train_candidates"
        )

        self.init_instances()

    def init_instances(self) -> None:
        """创建数据阶段全部组件实例。"""
        # 只有原始事件表构建器与数据集类型有关。
        self.event_builder = (
            EventBuilderFactory.create(
                self.config.dataset_name
            )
        )

        self.global_splitter = GlobalTimeSplitter(
            train_ratio=self.config.train_ratio,
            validation_ratio=(
                self.config.validation_ratio
            ),
        )

        self.history_builder = StrictHistoryBuilder()

        self.candidate_generator = CandidateGenerator(
            seed=self.config.seed,
            candidate_size=self.config.candidate_size,
            hard_negative_count=self.config.hard_negative_count,
            train_random_negative_count=(
                self.config.train_random_negative_count
            ),
            eval_random_negative_count=(
                self.config.eval_random_negative_count
            ),
            teacher_score_batch_size=(
                self.config.teacher_score_batch_size
            ),
        )

        # 两个阶段使用独立目录和独立提交器。
        self.base_committer = ArtifactCommitter(
            output_dir=self.base_dir,
        )

        self.train_candidate_committer = (
            ArtifactCommitter(
                output_dir=self.train_candidates_dir,
            )
        )

    # ------------------------------------------------------------------
    # 第一阶段：生产基础数据与固定评测候选
    # ------------------------------------------------------------------

    def prepare_base(self) -> PreparedData:
        """生产教师训练之前需要的数据，不落盘。"""
        events = self.event_builder.build(
            self.config.raw_path
        )

        split_events = self.global_splitter.split(
            events
        )

        self._validate_splits(split_events)

        # 全量物品池
        full_item_pool = FullItemPool().build(
            split_events
        )

        # 累积物品池只使用训练集。
        train_events = split_events.loc[
            split_events["split"] == "train"
        ].reset_index(drop=True)

        cumulative_item_pool = (
            SlidingCumulativeItemPool().build(
                train_events
            )
        )

        history_artifacts = self.history_builder.build(
            split_events
        )

        history_accessor = HistoryAccessor(
            history_artifacts
        )

        validation_events = split_events.loc[
            split_events["split"] == "validation"
        ].reset_index(drop=True)

        test_events = split_events.loc[
            split_events["split"] == "test"
        ].reset_index(drop=True)

        # 固定评测候选不依赖教师，可以提前生成。
        validation_candidates = (
            self.candidate_generator.generate_eval(
                split_events=validation_events,
                history_accessor=history_accessor,
                full_item_pool=full_item_pool,
            )
        )

        test_candidates = (
            self.candidate_generator.generate_eval(
                split_events=test_events,
                history_accessor=history_accessor,
                full_item_pool=full_item_pool,
            )
        )

        prepared = PreparedData(
            events=events,
            split_events=split_events,
            history_artifacts=history_artifacts,
            full_item_pool=full_item_pool,
            cumulative_item_pool=(
                cumulative_item_pool
            ),
            validation_candidates=(
                validation_candidates
            ),
            test_candidates=test_candidates,
        )

        self._validate_eval_candidate_coverage(
            prepared
        )

        return prepared

    def commit_base(
            self,
            prepared: PreparedData,
    ) -> dict[str, Any]:
        """提交基础数据与固定评测候选。"""
        self.base_committer.begin()

        try:
            self.base_committer.write_dataframe(
                DataFiles.EVENTS,
                prepared.events,
                schema_version="events_v1",
            )

            self.base_committer.write_dataframe(
                DataFiles.SPLIT_EVENTS,
                prepared.split_events,
                schema_version="split_events_v1",
            )

            self.base_committer.write_dataframe(
                DataFiles.USER_SEQUENCES,
                prepared.history_artifacts
                .user_sequences,
                schema_version="user_sequences_v1",
            )

            self.base_committer.write_dataframe(
                DataFiles.EVENT_HISTORY_INDEX,
                prepared.history_artifacts
                .event_history_index,
                schema_version=(
                    "event_history_index_v1"
                ),
            )

            self.base_committer.write_json(
                DataFiles.FULL_ITEM_POOL,
                prepared.full_item_pool.to_dict(self.config.dataset_name),
                schema_version="full_item_v1",
            )

            self.base_committer.write_json(
                DataFiles.CUMULATIVE_ITEM_POOL,
                prepared.cumulative_item_pool.to_dict(self.config.dataset_name),
                schema_version=(
                    "cumulative_item_pool_v1"
                ),
            )

            self.base_committer.write_dataframe(
                DataFiles.VALIDATION_CANDIDATES,
                prepared.validation_candidates,
                schema_version="eval_candidates_v1",
            )

            self.base_committer.write_dataframe(
                DataFiles.TEST_CANDIDATES,
                prepared.test_candidates,
                schema_version="eval_candidates_v1",
            )

            manifest = self.base_committer.commit(
                dataset_version=(
                    self.config.dataset_version
                ),
                config_sha256=(
                    self.config.config_sha256()
                ),
                required_files=[
                    DataFiles.EVENTS,
                    DataFiles.SPLIT_EVENTS,
                    DataFiles.USER_SEQUENCES,
                    DataFiles.EVENT_HISTORY_INDEX,
                    DataFiles.FULL_ITEM_POOL,
                    DataFiles.CUMULATIVE_ITEM_POOL,
                    DataFiles.VALIDATION_CANDIDATES,
                    DataFiles.TEST_CANDIDATES,
                ],
                summary=self._build_base_summary(
                    prepared
                ),
            )

            # 基础数据重新提交后，删除旧训练候选 manifest，使旧候选提交失效。
            self.train_candidate_committer.manifest_path.unlink(
                missing_ok=True
            )
            return manifest
        except BaseException:
            self.base_committer.abort()
            raise

    # ------------------------------------------------------------------
    # 第二阶段：固定训练候选生产
    # ------------------------------------------------------------------
    def generate_train_candidates(
        self,
        prepared: PreparedData,
        teacher_score_fn: TeacherScoreFn,
        teacher_version: str = DEFAULT_TEACHER_VERSION,
    ) -> pd.DataFrame:
        """使用冻结服务教师生成全部固定候选。"""
        history_accessor = HistoryAccessor(
            prepared.history_artifacts
        )

        train_candidates = (
            self.candidate_generator.generate_train(
                train_events=prepared.train_events,
                history_accessor=history_accessor,
                full_item_pool=(
                    prepared.full_item_pool
                ),
                cumulative_item_pool=(
                    prepared.cumulative_item_pool
                ),
                teacher_score_fn=teacher_score_fn,
                teacher_version=teacher_version,
            )
        )

        self.validate_train_candidate_coverage(
            train_events=prepared.train_events,
            event_history_index=(
                prepared.history_artifacts.event_history_index
            ),
            candidate_event_ids=train_candidates["event_id"],
        )

        return train_candidates


    def commit_train_candidates(
        self,
        train_candidates: pd.DataFrame,
        teacher_version: str,
        teacher_checkpoint_sha256: str,
    ) -> dict[str, Any]:
        """提交训练候选及其基础数据、教师绑定信息。"""
        if not teacher_version:
            raise ValueError(
                "teacher_version 不能为空"
            )

        if not teacher_checkpoint_sha256:
            raise ValueError(
                "teacher_checkpoint_sha256 不能为空"
            )

        # 必须先存在完整提交的基础数据。
        base_manifest = self._load_committed_manifest(
            self.base_committer.manifest_path
        )

        base_manifest_sha256 = compute_file_sha256(
            self.base_committer.manifest_path
        )

        split_events = pd.read_parquet(
            self.base_dir / DataFiles.SPLIT_EVENTS,
            columns=["event_id", "split"],
            engine="pyarrow",
        )
        event_history_index = pd.read_parquet(
            self.base_dir / DataFiles.EVENT_HISTORY_INDEX,
            columns=["event_id", "history_end", "history_length"],
            engine="pyarrow",
        )
        train_events = split_events.loc[split_events["split"] == "train"]
        skipped_event_ids = self.validate_train_candidate_coverage(
            train_events=train_events,
            event_history_index=event_history_index,
            candidate_event_ids=train_candidates["event_id"],
        )

        self.train_candidate_committer.begin()

        candidate_config_sha256 = canonical_hash(
            {
                "schema_version": (
                    "train_candidate_config_v1"
                ),
                "seed": self.config.seed,
                "candidate_size": (
                    self.candidate_generator
                    .candidate_size
                ),
                "score_candidate_size": (
                    self.candidate_generator
                    .candidate_size
                ),
                "hard_negative_count": (
                    self.candidate_generator
                    .hard_negative_count
                ),
                "final_random_negative_count": (
                    self.candidate_generator
                    .train_random_negative_count
                ),
                "candidate_order": (
                    "positive,"
                    "hard_negative_score_desc,"
                    "random_negative"
                ),
            }
        )

        summary = {
            "train_candidate_event_count": len(
                train_candidates
            ),
            "train_source_event_count": len(train_events),
            "train_skipped_empty_strict_history_event_count": len(
                skipped_event_ids
            ),
            "train_candidate_coverage_policy": (
                "skip_empty_strict_history_v1"
            ),
            "candidate_size": (
                self.candidate_generator
                .candidate_size
            ),
            "hard_negative_count": (
                self.candidate_generator
                .hard_negative_count
            ),
            "final_random_negative_count": (
                self.candidate_generator
                .train_random_negative_count
            ),
            "bindings": {
                "base_dataset_version": (
                    base_manifest["dataset_version"]
                ),
                "base_config_sha256": (
                    base_manifest["config_sha256"]
                ),
                "base_manifest_sha256": (
                    base_manifest_sha256
                ),
                "teacher_version": teacher_version,
                "teacher_checkpoint_sha256": (
                    teacher_checkpoint_sha256
                ),
            },
        }

        try:
            self.train_candidate_committer.write_dataframe(
                DataFiles.TRAIN_CANDIDATES,
                train_candidates,
                schema_version="train_candidates_v1",
            )

            return self.train_candidate_committer.commit(
                dataset_version=(
                    self.config.dataset_version
                ),
                config_sha256=candidate_config_sha256,
                required_files=[
                    DataFiles.TRAIN_CANDIDATES,
                ],
                summary=summary,
            )
        except BaseException:
            self.train_candidate_committer.abort()
            raise

    # ------------------------------------------------------------------
    # 校验与摘要
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_splits(
        split_events: pd.DataFrame,
    ) -> None:
        split_counts = (
            split_events["split"]
            .value_counts()
            .to_dict()
        )

        required_splits = {
            "train",
            "validation",
            "test",
        }

        missing_splits = (
            required_splits - set(split_counts)
        )

        if missing_splits:
            raise ValueError(
                "全局切分缺少数据："
                f"{sorted(missing_splits)}"
            )

    @staticmethod
    def _load_committed_manifest(
        manifest_path: Path,
    ) -> dict[str, Any]:
        if not manifest_path.is_file():
            raise RuntimeError(
                "基础数据尚未完整提交，"
                f"找不到 manifest：{manifest_path}"
            )

        manifest = json.loads(
            manifest_path.read_text(
                encoding="utf-8"
            )
        )

        if manifest.get("status") != "complete":
            raise RuntimeError(
                "基础数据 manifest 不是 complete 状态"
            )

        return manifest

    @staticmethod
    def _validate_eval_candidate_coverage(
        prepared: PreparedData,
    ) -> None:
        event_frames = {
            "validation": prepared.validation_events,
            "test": prepared.test_events,
        }
        candidate_frames = {
            "validation": prepared.validation_candidates,
            "test": prepared.test_candidates,
        }
        for split in ("validation", "test"):
            if event_frames[split]["event_id"].duplicated().any():
                raise ValueError(f"{split} 事件 event_id 存在重复")
            if candidate_frames[split]["event_id"].duplicated().any():
                raise ValueError(f"{split} 固定评测候选 event_id 存在重复")
            expected = set(event_frames[split]["event_id"].astype(str))
            actual = set(candidate_frames[split]["event_id"].astype(str))
            if actual != expected:
                raise ValueError(
                    f"{split} 固定评测候选未准确覆盖对应事件"
                )

    @staticmethod
    def validate_train_candidate_coverage(
        train_events: pd.DataFrame,
        event_history_index: pd.DataFrame,
        candidate_event_ids: pd.Series,
    ) -> frozenset[str]:
        train_event_ids = train_events["event_id"].astype(str)
        if train_event_ids.duplicated().any():
            raise ValueError("训练事件 event_id 存在重复")
        train_event_id_set = frozenset(train_event_ids)

        history_index = event_history_index.loc[
            event_history_index["event_id"].astype(str).isin(
                train_event_id_set
            )
        ].copy()
        history_index["event_id"] = history_index["event_id"].astype(str)
        if history_index["event_id"].duplicated().any():
            raise ValueError("训练事件的历史索引 event_id 存在重复")
        if frozenset(history_index["event_id"]) != train_event_id_set:
            raise ValueError("训练事件必须各自拥有唯一的历史索引")

        empty_history_end = history_index["history_end"] == 0
        empty_history_length = history_index["history_length"] == 0
        if (empty_history_end != empty_history_length).any():
            raise ValueError("历史索引的 history_end 与 history_length 不一致")
        skipped_event_ids = frozenset(
            history_index.loc[empty_history_end, "event_id"]
        )
        expected_event_ids = train_event_id_set - skipped_event_ids
        if not expected_event_ids:
            raise ValueError("没有具备严格历史的训练事件可生成固定候选")

        normalized_candidate_ids = candidate_event_ids.astype(str)
        if normalized_candidate_ids.duplicated().any():
            raise ValueError("固定训练候选 event_id 存在重复")
        actual_event_ids = frozenset(normalized_candidate_ids)
        if actual_event_ids != expected_event_ids:
            raise ValueError(
                "固定训练候选 ID 集必须等于训练事件 ID 集减去空严格历史事件 ID 集"
            )
        if (
            len(train_event_ids)
            != len(normalized_candidate_ids) + len(skipped_event_ids)
        ):
            raise ValueError(
                "训练事件数必须等于固定训练候选事件数与空严格历史跳过事件数之和"
            )
        return skipped_event_ids

    def _build_base_summary(
        self,
        prepared: PreparedData,
    ) -> dict[str, Any]:
        split_counts = (
            prepared.split_events["split"]
            .value_counts()
            .to_dict()
        )

        sequences = (
            prepared.history_artifacts.user_sequences
        )
        history_index = (
            prepared.history_artifacts
            .event_history_index
        )

        return {
            # 事件表信息统计
            "event_count": len(prepared.events),
            "split_event_counts": {
                str(split): int(count)
                for split, count
                in split_counts.items()
            },
            "split_ratios": {
                "train": self.config.train_ratio,
                "validation": (
                    self.config.validation_ratio
                ),
                "test": self.config.test_ratio,
            },
            "seed": self.config.seed,

            # 物品池统计
            "full_item_count": len(
                prepared.full_item_pool
            ),
            "cumulative_train_item_count": len(
                prepared.cumulative_item_pool
            ),

            # 评测候选集统计
            "eval_candidate_event_counts": {
                "validation": len(
                    prepared.validation_candidates
                ),
                "test": len(prepared.test_candidates),
            },
            "eval_candidate_size": (
                self.candidate_generator
                .candidate_size
            ),
            "eval_random_negative_count": (
                self.candidate_generator
                .eval_random_negative_count
            ),

            # 历史信息统计
            "history": {
                "schema_version": (
                    StrictHistoryBuilder.SCHEMA_VERSION
                ),
                "storage_layout": (
                    "user_sequence_plus_event_offset"
                ),
                "history_scope": "same_user",
                "membership_rule": (
                    "history_event_time < event_time"
                ),
                "history_representation": (
                    "user_sequence[:history_end]"
                ),
                "same_timestamp_policy": (
                    "events_at_the_same_timestamp_"
                    "are_mutually_invisible"
                ),
                "user_sequence_order": (
                    "event_time_asc,event_id_asc"
                ),
                "history_index_order": (
                    "event_time_asc,event_id_asc"
                ),

                "user_count": len(sequences),
                "event_count": len(history_index),

                # 用户完整序列中实际保存的事件总数。
                # 每个事件只保存一次。
                "stored_sequence_event_count": int(
                    sequences["event_count"].sum()
                ),

                "max_user_event_count": (
                    int(sequences["event_count"].max())
                    if not sequences.empty
                    else 0
                ),
                "max_history_length": (
                    int(
                        history_index[
                            "history_length"
                        ].max()
                    )
                    if not history_index.empty
                    else 0
                ),
            },

        }
