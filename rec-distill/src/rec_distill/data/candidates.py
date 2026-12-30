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

import math
import random
from typing import Any
from collections.abc import Callable, Mapping, Sequence

import pandas as pd

from rec_distill.data.history import HistoryArtifacts
from rec_distill.core.hashing import canonical_hash, sha256_digest
from rec_distill.core.validation import (
    require_int,
    require_same_length,
    require_unique,
)
from rec_distill.data.item_pools import FullItemPool, SlidingCumulativeItemPool


TeacherScoreFn = Callable[
    [
        Sequence[Mapping[str, Any]],
        Sequence[Mapping[str, Any]],
        Sequence[Sequence[int]],
    ],
    Sequence[Sequence[float]],
]


class HistoryAccessor:
    """从用户完整序列和事件偏移中恢复单个事件的历史。"""

    def __init__(
        self,
        artifacts: HistoryArtifacts,
    ) -> None:
        self.sequence_by_user = {}
        for row in artifacts.user_sequences.to_dict("records"):
            user_id = int(row["user_id"])
            if user_id in self.sequence_by_user:
                raise ValueError(f"用户序列 user_id 重复：{user_id}")
            self.sequence_by_user[user_id] = row
        self.index_by_event = {}
        for row in artifacts.event_history_index.to_dict("records"):
            event_id = str(row["event_id"])
            if event_id in self.index_by_event:
                raise ValueError(f"历史索引 event_id 重复：{event_id}")
            self.index_by_event[event_id] = row
        self._validate_event_indexes()

    def _validate_event_indexes(self) -> None:
        """加载基础数据时一次性校验，get() 不再重复检查。"""
        for event_id, index_row in self.index_by_event.items():
            user_id = int(index_row["user_id"])
            user_seq_index = int(index_row["user_seq_index"])
            history_end = int(index_row["history_end"])
            history_length = int(index_row["history_length"])
            sequence = self.sequence_by_user.get(user_id)

            if sequence is None:
                raise ValueError(
                    f"事件 {event_id} 找不到用户 {user_id} 的序列"
                )
            if not 0 <= user_seq_index < len(sequence["event_ids"]):
                raise ValueError(
                    f"事件 {event_id} 的 user_seq_index 越界：{user_seq_index}"
                )
            if history_length != history_end or not 0 <= history_end <= user_seq_index:
                raise ValueError(
                    f"事件 {event_id} 的 history_end/history_length 非法"
                )

            indexed_event_id = sequence["event_ids"][user_seq_index]

            if indexed_event_id != event_id:
                raise ValueError(
                    f"事件索引不一致：期望 {event_id}，"
                    f"实际指向 {indexed_event_id}"
                )

    def get(self, event_id: str) -> dict:
        try:
            index_row = self.index_by_event[event_id]
        except KeyError as exc:
            raise KeyError(f"事件 {event_id} 缺少历史索引") from exc

        user_id = int(index_row["user_id"])

        sequence_row = self.sequence_by_user[user_id]
        history_end = int(index_row["history_end"])

        return {
            "event_id": event_id,
            "user_id": user_id,
            "history_event_ids": sequence_row["event_ids"][:history_end],
            "history_item_ids": sequence_row["item_ids"][:history_end],
            "history_event_times": sequence_row["event_times"][:history_end],
            "history_labels": sequence_row["labels"][:history_end],
            "history_length": history_end,
        }


class CandidateGenerator:
    """生成并冻结训练候选和评测候选。

    训练候选：
        1 个正例
        + hard_negative_count 个教师高分负例
        + train_random_negative_count 个最终随机负例
        = candidate_size 个候选。

    教师高分负例生成：
        1. 构造 candidate_size 个教师评分候选；
        2. 冻结教师统一评分；
        3. 按分数降序选择 hard_negative_count 个困难负例。

    评测候选：
        1 个正例 + eval_random_negative_count 个随机负例。

    所有候选均满足：
        1. 不包含当前正例之外的重复物品；
        2. 不包含当前事件的严格历史物品；
        3. 当前正例固定位于 candidate_ids[0]；
        4. 候选数量不足时直接失败，不重复补齐。
    """
    BASE_COLUMNS = [
        "event_id",
        "user_id",
        "item_id",
        "event_time",
        "candidate_ids",
        "positive_index",
        "hard_labels",
        "candidate_roles",
        "candidate_order_hash",
    ]

    def __init__(self, *,
                 seed: int,
                 candidate_size: int,
                 hard_negative_count: int,
                 train_random_negative_count: int,
                 eval_random_negative_count: int,
                 teacher_score_batch_size: int,
                 ) -> None:
        self.seed = seed
        self.candidate_size = require_int(
            "candidate_size", candidate_size, minimum=1
        )
        self.hard_negative_count = require_int(
            "hard_negative_count", hard_negative_count, minimum=0
        )
        self.train_random_negative_count = require_int(
            "train_random_negative_count", train_random_negative_count, minimum=0
        )
        self.eval_random_negative_count = require_int(
            "eval_random_negative_count", eval_random_negative_count, minimum=0
        )
        self.teacher_score_batch_size = require_int(
            "teacher_score_batch_size", teacher_score_batch_size, minimum=1
        )

    def generate_train(
            self,
            train_events: pd.DataFrame,
            history_accessor: HistoryAccessor,
            full_item_pool: FullItemPool,
            cumulative_item_pool: SlidingCumulativeItemPool,
            teacher_score_fn: TeacherScoreFn,
            teacher_version: str = "hstu_fulltrain_v1",
    ) -> pd.DataFrame:
        """为每个具有非空严格历史的训练事件生成固定训练候选。"""
        ordered_events = self._prepare_events(train_events)

        full_item_ids = full_item_pool.item_ids
        full_item_set = frozenset(full_item_ids)

        if not set(cumulative_item_pool.item_ids).issubset(
            full_item_set
        ):
            raise ValueError(
                "训练累积物品池中存在全量物品目录之外的 item_id"
            )

        output_rows: list[dict[str, Any]] = []
        batch_size = self.teacher_score_batch_size

        for batch_start in range(0,len(ordered_events), batch_size,):
            event_batch = ordered_events.iloc[batch_start:batch_start + batch_size]
            pending: list[dict[str, Any]] = []

            for _, event in event_batch.iterrows():
                event_id = str(event["event_id"])
                positive_item_id = int(event["item_id"])
                event_time = int(event["event_time"])

                history_row = history_accessor.get(event_id)
                history_item_ids = history_row["history_item_ids"]
                history_event_times = history_row["history_event_times"]

                if len(history_item_ids) == 0:
                    print(f"事件 {event_id} 缺少严格历史事件")
                    continue

                if len(history_item_ids) != len(history_event_times):
                    raise ValueError(
                        f"事件 {event_id} 的历史物品与历史时间数量不一致"
                    )

                history_item_set = frozenset(history_item_ids)

                # 累积物品池只提供 first_seen_time < event_time 的物品。
                # 这里进一步排除当前正例和严格历史物品。
                eligible_history_items = [
                    int(item_id)
                    for item_id in cumulative_item_pool.iter_before(
                        event_time
                    )
                    if int(item_id) != positive_item_id
                    and int(item_id) not in history_item_set
                ]
                history_pool_size = len(eligible_history_items)

                (
                    score_candidates,
                    history_score_candidates,
                    random_fill_candidates,
                ) = self._build_score_candidates(
                    eligible_history_items=eligible_history_items,
                    history_item_set=history_item_set,
                    positive_item_id=positive_item_id,
                    full_item_ids=full_item_ids,
                    full_item_set=full_item_set,
                    event_id=event_id,
                )

                pending.append({
                    "event": event,
                    "event_id": event_id,
                    "positive_item_id": positive_item_id,
                    "history_row": history_row,
                    "history_item_ids": history_item_ids,
                    "history_event_times": history_event_times,
                    "history_item_set": history_item_set,
                    "history_pool_size": history_pool_size,
                    "score_candidates": score_candidates,
                    "history_score_candidates": (
                        history_score_candidates
                    ),
                    "random_fill_candidates": random_fill_candidates,
                })

            if not pending:
                continue

            # 第二步：一次完成当前 batch 的冻结教师评分。
            batch_scores = teacher_score_fn(
                [
                    item["event"].to_dict()
                    for item in pending
                ],
                [
                    dict(item["history_row"])
                    for item in pending
                ],
                [
                    list(item["score_candidates"])
                    for item in pending
                ],
            )
            require_same_length({
                "pending": pending,
                "batch_scores": batch_scores,
            })

            for item, scores in zip(pending, batch_scores):
                event = item["event"]
                event_id = item["event_id"]
                positive_item_id = item["positive_item_id"]
                history_item_set = item["history_item_set"]
                score_candidates = item["score_candidates"]

                # 第三阶段：逐事件后处理，候选生成规则保持不变。
                score_values = self._validate_teacher_scores(
                    scores=scores,
                    candidate_count=len(score_candidates),
                    event_id=event_id,
                )

                (
                    hard_negative_ids,
                    hard_from_history_count,
                    hard_from_random_fill_count,
                ) = self._select_train_hard_negatives(
                    score_candidates=score_candidates,
                    history_score_candidates=(
                        item["history_score_candidates"]
                    ),
                    score_values=score_values,
                )


                # 第四步：按 train_random_negative_count 抽取最终随机负例。
                final_random_rng = random.Random(
                    self._event_seed(
                        namespace="train-final-random-negatives",
                        event_id=event_id,
                    )
                )

                final_random_negative_ids = self._sample_random_items(
                    full_item_ids=full_item_ids,
                    count=self.train_random_negative_count,
                    excluded=(
                        history_item_set
                        | {positive_item_id}
                        | set(hard_negative_ids)
                    ),
                    rng=final_random_rng,
                    event_id=event_id,
                    purpose="最终训练随机负例",
                )

                candidate_ids = (
                    [positive_item_id]
                    + hard_negative_ids
                    + final_random_negative_ids
                )
                candidate_roles = (
                    ["positive"]
                    + ["hard_negative"] * self.hard_negative_count
                    + ["random_negative"]
                    * self.train_random_negative_count
                )

                row = self._build_candidate_row(
                    event=event,
                    candidate_ids=candidate_ids,
                    candidate_roles=candidate_roles,
                    history_item_set=history_item_set,
                    full_item_set=full_item_set,
                )

                row.update({
                    "history_length": item["history_row"]["history_length"],
                    "teacher_version": teacher_version,
                    "history_pool_size": item["history_pool_size"],
                    "score_random_fill_count": len(item["random_fill_candidates"]),
                    "hard_negative_from_history_count": (
                        hard_from_history_count
                    ),
                    "hard_negative_from_random_fill_count": (
                        hard_from_random_fill_count
                    ),
                    "final_random_negative_count": len(
                        final_random_negative_ids
                    ),
                    "score_candidates": score_candidates,
                    "score_candidate_order_hash": canonical_hash(
                        score_candidates
                    ),
                    "schema_version": "student_train_event_v1",
                    "history_hash": canonical_hash({
                        "item_ids": item["history_item_ids"],
                        "event_times": item["history_event_times"],
                    }),
                })

                output_rows.append(row)

        output_columns = self.BASE_COLUMNS + [
            "history_length",
            "teacher_version",
            "history_pool_size",
            "score_random_fill_count",
            "hard_negative_from_history_count",
            "hard_negative_from_random_fill_count",
            "final_random_negative_count",
            "score_candidates",
            "score_candidate_order_hash",
            "schema_version",
            "history_hash",
        ]

        return pd.DataFrame(
            output_rows,
            columns=output_columns,
        )

    def generate_eval(
        self,
        split_events: pd.DataFrame,
        history_accessor: HistoryAccessor,
        full_item_pool: FullItemPool,
    ) -> pd.DataFrame:
        """为 validation 或 test 事件生成固定评测候选。

        每个事件生成 1 个正例和 eval_random_negative_count 个随机负例。

        该方法不读取教师评分，也不使用训练高分负例。
        """
        ordered_events = self._prepare_events(split_events)

        full_item_ids = full_item_pool.item_ids
        full_item_set = frozenset(full_item_ids)

        output_rows: list[dict[str, Any]] = []

        for _, event in ordered_events.iterrows():
            event_id = str(event["event_id"])
            positive_item_id = int(event["item_id"])

            history_row = history_accessor.get(event_id)
            history_item_ids = history_row["history_item_ids"]
            history_event_times = history_row["history_event_times"]

            history_item_set = frozenset(history_item_ids)

            eval_rng = random.Random(
                self._event_seed(
                    namespace="eval-random-negatives",
                    event_id=event_id,
                )
            )

            random_negative_ids = self._sample_random_items(
                full_item_ids=full_item_ids,
                count=self.eval_random_negative_count,
                excluded=(
                    history_item_set | {positive_item_id}
                ),
                rng=eval_rng,
                event_id=event_id,
                purpose="固定评测随机负例",
            )

            candidate_ids = (
                [positive_item_id] + random_negative_ids
            )
            candidate_roles = (
                ["positive"]
                + ["random_negative"]
                * self.eval_random_negative_count
            )

            row = self._build_candidate_row(
                event=event,
                candidate_ids=candidate_ids,
                candidate_roles=candidate_roles,
                history_item_set=history_item_set,
                full_item_set=full_item_set,
            )

            row.update({
                "history_length": history_row["history_length"],
                "schema_version": "student_train_event_v1",
                "history_hash": canonical_hash({
                    "item_ids": history_item_ids,
                    "event_times": history_event_times,
                }),
            })

            output_rows.append(row)

        output_columns = self.BASE_COLUMNS + [
            "history_length",
            "schema_version",
            "history_hash",
        ]

        return pd.DataFrame(
            output_rows,
            columns=output_columns,
        )

    def _build_score_candidates(
            self,
            *,
            eligible_history_items: list[int],
            history_item_set: frozenset[int],
            positive_item_id: int,
            full_item_ids: Sequence[int],
            full_item_set: frozenset[int],
            event_id: str,
    ) -> tuple[list[int], list[int], list[int]]:
        """第一步：构造 candidate_size 个教师评分候选。"""

        history_pool_size = len(eligible_history_items)
        score_rng = random.Random(
            self._event_seed(
                namespace="train-score-candidates",
                event_id=event_id,
            )
        )
        if history_pool_size >= self.candidate_size:
            history_score_candidates = score_rng.sample(
                eligible_history_items,
                self.candidate_size,
            )
            random_fill_candidates: list[int] = []
        else:
            # 历史物品不足时全部保留，缺口由随机负例补足。
            history_score_candidates = list(
                eligible_history_items
            )

            fill_count = (
                    self.candidate_size - history_pool_size
            )

            random_fill_candidates = self._sample_random_items(
                full_item_ids=full_item_ids,
                count=fill_count,
                excluded=(
                        history_item_set
                        | {positive_item_id}
                        | set(history_score_candidates)
                ),
                rng=score_rng,
                event_id=event_id,
                purpose="教师评分候选随机补充",
            )

        score_candidates = (
                history_score_candidates
                + random_fill_candidates
        )

        self._validate_score_candidates(
            score_candidates=score_candidates,
            positive_item_id=positive_item_id,
            history_item_set=history_item_set,
            full_item_set=full_item_set,
            event_id=event_id,
            candidate_size=self.candidate_size,
        )

        return (
            score_candidates,
            history_score_candidates,
            random_fill_candidates,
        )

    def _select_train_hard_negatives(
            self,
            *,
            score_candidates: Sequence[int],
            history_score_candidates: Sequence[int],
            score_values: Sequence[float],
    ) -> tuple[list[int], int, int]:
        """第三步：按分数降序选择 hard_negative_count 个困难负例，同分按 item_id 升序。"""

        # 根据评分候选物品集的评分对物品索引进行排序；候选物品没排序
        ranked_positions = sorted(
            range(len(score_candidates)),
            key=lambda position: (
                -score_values[position],  # 降序
                score_candidates[position],  # score_candidates升序
            ),
        )

        hard_negative_ids = [
            score_candidates[position]
            for position in ranked_positions[:self.hard_negative_count]
        ]  # hard_negative_count 个困难负例

        history_score_candidate_set = frozenset(
            history_score_candidates
        )

        hard_from_history_count = sum(
            item_id in history_score_candidate_set
            for item_id in hard_negative_ids
        )  # 困难负例中来自评分历史的数量

        hard_from_random_fill_count = (
                self.hard_negative_count
                - hard_from_history_count
        )  # 来自随机补充的负例数量

        return (
            hard_negative_ids,
            hard_from_history_count,
            hard_from_random_fill_count,
        )



    def _event_seed(
        self,
        namespace: str,
        event_id: str,
    ) -> int:
        """为每个事件、每种用途派生独立随机种子。"""
        value = (
            f"{self.seed}|{namespace}|{event_id}"
        ).encode("utf-8")

        digest = sha256_digest(value)
        return int.from_bytes(digest[:8], byteorder="big")

    @staticmethod
    def _prepare_events(
        events: pd.DataFrame,
    ) -> pd.DataFrame:
        required = {
            "event_id",
            "user_id",
            "item_id",
            "event_time",
        }

        missing = required - set(events.columns)
        if missing:
            raise ValueError(
                f"事件表缺少字段：{sorted(missing)}"
            )

        if events.empty:
            return events.copy()

        if events[list(required)].isna().any().any():
            raise ValueError("事件表关键字段不允许为空")

        if events["event_id"].duplicated().any():
            raise ValueError("event_id 必须全局唯一")

        return events.sort_values(
            by=["event_time", "event_id"],
            ascending=[True, True],
            kind="stable",
        ).reset_index(drop=True)


    @staticmethod
    def _sample_random_items(
        full_item_ids: Sequence[int],
        count: int,
        excluded: set[int] | frozenset[int],
        rng: random.Random,
        event_id: str,
        purpose: str,
    ) -> list[int]:
        """从全量目录不放回抽样，不足时明确失败。"""
        if count == 0:
            return []

        available = [
            int(item_id)
            for item_id in full_item_ids
            if int(item_id) not in excluded
        ]

        if count > len(available):
            raise ValueError(
                f"事件 {event_id} 的{purpose}不足："
                f"需要 {count} 个，实际只有 "
                f"{len(available)} 个；"
                "禁止使用重复物品或减少候选数量补齐"
            )

        return rng.sample(available, count)

    @staticmethod
    def _validate_teacher_scores(
        scores: Sequence[float],
        candidate_count: int,
        event_id: str,
    ) -> list[float]:
        try:
            values = [float(score) for score in scores]
        except TypeError as exc:
            raise TypeError(
                "teacher_score_fn 必须返回可迭代的评分序列"
            ) from exc

        if len(values) != candidate_count:
            raise ValueError(
                f"事件 {event_id} 的教师评分数量错误："
                f"候选数 {candidate_count}，"
                f"评分数 {len(values)}"
            )

        if not all(math.isfinite(value) for value in values):
            raise ValueError(
                f"事件 {event_id} 的教师评分包含 NaN 或 Inf"
            )

        return values

    @staticmethod
    def _validate_score_candidates(
        score_candidates: list[int],
        positive_item_id: int,
        history_item_set: frozenset[int],
        full_item_set: frozenset[int],
        event_id: str,
        candidate_size: int,
    ) -> None:
        if len(score_candidates) != candidate_size:
            raise ValueError(
                f"事件 {event_id} 的教师评分候选不是 {candidate_size} 个"
            )

        require_unique(
            f"事件 {event_id} 的教师评分候选",
            score_candidates,
        )
        score_candidate_set = set(score_candidates)

        if positive_item_id in score_candidate_set:
            raise ValueError(
                f"事件 {event_id} 的当前正例被用作评分负例"
            )

        if history_item_set.intersection(score_candidate_set): # 历史物品集合与评分候选集合的交集不为空
            raise ValueError(
                f"事件 {event_id} 的严格历史物品被用作评分负例"
            )

        if not score_candidate_set.issubset(full_item_set):
            raise ValueError(
                f"事件 {event_id} 存在目录之外的评分候选"
            )

    def _build_candidate_row(
        self,
        event: pd.Series,
        candidate_ids: list[int],
        candidate_roles: list[str],
        history_item_set: frozenset[int],
        full_item_set: frozenset[int],
    ) -> dict[str, Any]:
        event_id = str(event["event_id"])
        positive_item_id = int(event["item_id"])

        if len(candidate_ids) != self.candidate_size:
            raise ValueError(
                f"事件 {event_id} 最终候选数量不是 {self.candidate_size}"
            )

        if len(candidate_roles) != self.candidate_size:
            raise ValueError(
                f"事件 {event_id} 的候选角色数量不一致"
            )

        require_unique(f"事件 {event_id} 的最终候选", candidate_ids)
        candidate_set = set(candidate_ids)

        if candidate_ids[0] != positive_item_id:
            raise ValueError(
                f"事件 {event_id} 的正例必须位于候选首位"
            )

        if history_item_set.intersection(candidate_ids[1:]):
            raise ValueError(
                f"事件 {event_id} 的负例包含严格历史物品"
            )

        if not candidate_set.issubset(full_item_set):
            raise ValueError(
                f"事件 {event_id} 存在全量目录之外的候选"
            )

        hard_labels = [
            1 if role == "positive" else 0
            for role in candidate_roles
        ]

        if sum(hard_labels) != 1:
            raise ValueError(
                f"事件 {event_id} 必须且只能有一个正例"
            )

        return {
            "event_id": event_id,
            "user_id": int(event["user_id"]),
            "item_id": positive_item_id,
            "event_time": int(event["event_time"]),
            "candidate_ids": list(candidate_ids),
            "positive_index": 0,
            "hard_labels": hard_labels,
            "candidate_roles": list(candidate_roles),
            "candidate_order_hash": (
                canonical_hash(candidate_ids)
            ),
        }
