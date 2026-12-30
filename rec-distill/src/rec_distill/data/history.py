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

from enum import IntEnum
from bisect import bisect_left
from dataclasses import dataclass

import pandas as pd


class EventSplitCode(IntEnum):
    TRAIN = 0
    VALIDATION = 1
    TEST = 2


EVENT_SPLIT_CODE_BY_NAME = {
    "train": EventSplitCode.TRAIN.value,
    "validation": EventSplitCode.VALIDATION.value,
    "test": EventSplitCode.TEST.value,
}


@dataclass(frozen=True)
class HistoryArtifacts:
    """严格历史的规范存储产物。"""

    user_sequences: pd.DataFrame
    event_history_index: pd.DataFrame


class StrictHistoryBuilder:
    """构建用户完整序列和事件严格历史偏移。

    对任意当前事件，严格历史定义为：
        同一用户中，event_time < 当前 event_time 的全部事件。
    """

    SCHEMA_VERSION = "strict_history_v1"

    REQUIRED_COLUMNS = {
        "event_id",
        "user_id",
        "item_id",
        "event_time",
        "label",
        "split",
    }

    USER_SEQUENCE_COLUMNS = [
        "user_id",
        "event_ids",
        "item_ids",
        "event_times",
        "labels",
        "event_split_codes",
        "split_counts",
        "event_count",
    ]

    EVENT_HISTORY_INDEX_COLUMNS = [
        "event_id",
        "user_id",
        "event_time",
        "user_seq_index",
        "history_end",
        "history_length",
    ]

    def build(
        self,
        events: pd.DataFrame,
    ) -> HistoryArtifacts:
        """根据规范化事件表构建严格历史产物。"""
        self._validate_events(events)

        if events.empty:
            artifacts = HistoryArtifacts(
                user_sequences=pd.DataFrame(
                    columns=self.USER_SEQUENCE_COLUMNS
                ),
                event_history_index=pd.DataFrame(
                    columns=self.EVENT_HISTORY_INDEX_COLUMNS
                ),
            )
            return artifacts

        ordered = events.loc[
            :,
            [
                "event_id",
                "user_id",
                "item_id",
                "event_time",
                "label",
                "split",
            ],
        ].copy()

        # 用户内先按时间，同时间戳再按 event_id。
        ordered = ordered.sort_values(
            by=["user_id", "event_time", "event_id"],
            ascending=[True, True, True],
            kind="stable",
        ).reset_index(drop=True)

        sequence_rows: list[dict] = []
        history_index_rows: list[dict] = []

        for user_id, user_events in ordered.groupby(
            "user_id",
            sort=False,
        ):
            user_rows = list(
                user_events.itertuples(
                    index=False,
                    name=None,
                )
            )

            split_codes = [
                EVENT_SPLIT_CODE_BY_NAME[row[5]]
                for row in user_rows
            ]
            split_counts = [
                split_codes.count(EventSplitCode.TRAIN.value),
                split_codes.count(EventSplitCode.VALIDATION.value),
                split_codes.count(EventSplitCode.TEST.value),
            ]

            # 每个用户的完整序列只保存一次。
            sequence_rows.append(
                {
                    "user_id": int(user_id),
                    "event_ids": [
                        row[0] for row in user_rows
                    ],
                    "item_ids": [
                        int(row[2]) for row in user_rows
                    ],
                    "event_times": [
                        int(row[3]) for row in user_rows
                    ],
                    "labels": [
                        row[4] for row in user_rows
                    ],
                    "event_split_codes": split_codes,
                    "split_counts": split_counts,
                    "event_count": len(user_rows),
                }
            )

            # user_seq_index 表示事件在用户完整序列中的位置。
            user_seq_index = 0

            # 按时间戳分批处理，保证同时间戳事件互不可见。
            # history_end 在一个时间戳分组内保持不变，而 user_seq_index 每处理一个事件就加 1。
            for _, time_events in user_events.groupby(
                "event_time",
                sort=False,
            ):
                current_events = list(
                    time_events.itertuples(
                        index=False,
                        name=None,
                    )
                )

                # 当前时间戳之前的事件数量就是严格历史边界。
                history_end = user_seq_index

                for row in current_events:
                    (
                        event_id,
                        _,
                        _,
                        event_time,
                        _,
                        _,
                    ) = row

                    history_index_rows.append(
                        {
                            "event_id": event_id,
                            "user_id": int(user_id),
                            "event_time": int(event_time),
                            "user_seq_index": user_seq_index,
                            "history_end": history_end,
                            "history_length": history_end,
                        }
                    )

                    user_seq_index += 1

        user_sequences = pd.DataFrame(
            sequence_rows,
            columns=self.USER_SEQUENCE_COLUMNS,
        )

        event_history_index = pd.DataFrame(
            history_index_rows,
            columns=self.EVENT_HISTORY_INDEX_COLUMNS,
        )

        # 索引文件采用全局时间顺序，便于检查和按时间读取。
        event_history_index = (
            event_history_index.sort_values(
                by=["event_time", "event_id"],
                ascending=[True, True],
                kind="stable",
            )
            .reset_index(drop=True)
        )

        # 明确索引列的数据类型。
        event_history_index = event_history_index.astype(
            {
                "user_id": "int64",
                "event_time": "int64",
                "user_seq_index": "int64",
                "history_end": "int64",
                "history_length": "int64",
            }
        )

        user_sequences = user_sequences.astype(
            {
                "user_id": "int64",
                "event_count": "int64",
            }
        )

        artifacts = HistoryArtifacts(
            user_sequences=user_sequences,
            event_history_index=event_history_index,
        )

        self._validate_output(artifacts)
        return artifacts

    def _validate_events(
        self,
        events: pd.DataFrame,
    ) -> None:
        missing_columns = (
            self.REQUIRED_COLUMNS - set(events.columns)
        )

        if missing_columns:
            raise ValueError(
                f"事件表缺少字段：{sorted(missing_columns)}"
            )

        if events.empty:
            return

        required = [
            "event_id",
            "user_id",
            "item_id",
            "event_time",
            "label",
            "split",
        ]

        if events[required].isna().any().any():
            raise ValueError(
                "event_id、user_id、item_id、event_time、label、split "
                "不允许存在缺失值"
            )

        if events["event_id"].duplicated().any():
            duplicated_ids = events.loc[
                events["event_id"].duplicated(),
                "event_id",
            ].tolist()

            raise ValueError(
                "event_id 必须全局唯一，"
                f"重复示例：{duplicated_ids[:5]}"
            )

        if not events["event_id"].map(
            lambda value: (
                isinstance(value, str) and bool(value)
            )
        ).all():
            raise ValueError(
                "event_id 必须全部为非空字符串"
            )

        if not events["split"].isin(EVENT_SPLIT_CODE_BY_NAME).all():
            raise ValueError(
                "split 必须全部为 train、validation 或 test"
            )

        for column in (
            "user_id",
            "item_id",
            "event_time",
        ):
            if not pd.api.types.is_integer_dtype(
                events[column]
            ):
                raise TypeError(
                    f"{column} 必须使用整数类型，"
                    f"实际为 {events[column].dtype}"
                )

        if not pd.api.types.is_numeric_dtype(
            events["label"]
        ):
            raise TypeError(
                f"label 必须为数值类型，"
                f"实际为 {events['label'].dtype}"
            )

    def _validate_output(
        self,
        artifacts: HistoryArtifacts,
    ) -> None:
        """校验用户序列、事件位置及严格历史边界。"""
        sequences = artifacts.user_sequences
        history_index = artifacts.event_history_index

        if sequences["user_id"].duplicated().any():
            raise ValueError(
                "user_sequences 中每个 user_id 只能出现一次"
            )

        if history_index["event_id"].duplicated().any():
            raise ValueError(
                "event_history_index 中 event_id 不允许重复"
            )

        sequence_by_user = sequences.set_index(
            "user_id",
            drop=False,
        )

        event_times_by_user = {}
        for sequence in sequences.itertuples(index=False):
            event_split_codes = list(sequence.event_split_codes)
            split_counts = list(sequence.split_counts)
            array_lengths = {
                len(sequence.event_ids),
                len(sequence.item_ids),
                len(sequence.event_times),
                len(sequence.labels),
                len(event_split_codes),
                int(sequence.event_count),
            }

            if len(array_lengths) != 1:
                raise ValueError(
                    f"用户 {sequence.user_id} 的序列数组长度不一致"
                )

            if len(split_counts) != 3:
                raise ValueError(
                    f"用户 {sequence.user_id} 的 split_counts 必须包含三个元素"
                )

            expected_codes = (
                [EventSplitCode.TRAIN.value] * split_counts[0]
                + [EventSplitCode.VALIDATION.value] * split_counts[1]
                + [EventSplitCode.TEST.value] * split_counts[2]
            )
            if event_split_codes != expected_codes:
                raise ValueError(
                    f"用户 {sequence.user_id} 的 split_counts 与 "
                    "event_split_codes 的数量或分段顺序不一致"
                )

            event_times = list(sequence.event_times)
            event_times_by_user[sequence.user_id] = event_times
            if event_times != sorted(event_times):
                raise ValueError(
                    f"用户 {sequence.user_id} 的事件时间未按升序排列"
                )

            if len(set(sequence.event_ids)) != len(
                sequence.event_ids
            ):
                raise ValueError(
                    f"用户 {sequence.user_id} 的序列存在重复 event_id"
                )

        # 事件偏移序列
        for index_row in history_index.itertuples(index=False):
            if index_row.user_id not in sequence_by_user.index:
                raise ValueError(
                    f"事件 {index_row.event_id} 找不到用户序列"
                )

            sequence = sequence_by_user.loc[index_row.user_id]

            user_seq_index = int(index_row.user_seq_index)
            history_end = int(index_row.history_end)
            history_length = int(index_row.history_length)

            if not (
                0 <= user_seq_index < int(sequence["event_count"])
            ):
                raise ValueError(
                    f"事件 {index_row.event_id} 的 "
                    "user_seq_index 越界"
                )

            if sequence["event_ids"][user_seq_index] != (
                index_row.event_id
            ):
                raise ValueError(
                    f"事件 {index_row.event_id} 的 "
                    "user_seq_index 指向了其他事件"
                )

            if history_length != history_end:
                raise ValueError(
                    f"事件 {index_row.event_id} 的 "
                    "history_length 必须等于 history_end"
                )

            if not 0 <= history_end <= user_seq_index:
                raise ValueError(
                    f"事件 {index_row.event_id} 的 history_end 非法"
                )

            # 独立重算严格历史边界，防止构建逻辑出现时间泄漏。
            expected_history_end = bisect_left(
                event_times_by_user[index_row.user_id],
                int(index_row.event_time),
            )

            if history_end != expected_history_end:
                raise ValueError(
                    f"事件 {index_row.event_id} 的 history_end 错误："
                    f"保存值 {history_end}，"
                    f"正确值 {expected_history_end}"
                )
