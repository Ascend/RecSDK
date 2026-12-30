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

"""rec_distill.data.history 的最小粒度单元测试。"""

import copy
from dataclasses import FrozenInstanceError

import pytest
import pandas as pd

from rec_distill.data.history import (
    EVENT_SPLIT_CODE_BY_NAME,
    EventSplitCode,
    HistoryArtifacts,
    StrictHistoryBuilder,
)


REQUIRED_COLUMNS = ["event_id", "user_id", "item_id", "event_time", "label", "split"]


def make_valid_events():
    # 每个用户按 (event_time, event_id) 排序后，split 必须按
    # train -> validation -> test 分段，否则 build 的输出校验会拒绝。
    # 用户 1：e1(train, 10)、e2(validation, 10)、e3(test, 20)
    # 用户 2：e4(train, 20)、e5(test, 30)
    return pd.DataFrame(
        [
            {"event_id": "e4", "user_id": 2, "item_id": 40, "event_time": 20, "label": 1, "split": "train"},
            {"event_id": "e3", "user_id": 1, "item_id": 30, "event_time": 20, "label": 0, "split": "test"},
            {"event_id": "e2", "user_id": 1, "item_id": 20, "event_time": 10, "label": 1, "split": "validation"},
            {"event_id": "e1", "user_id": 1, "item_id": 10, "event_time": 10, "label": 0, "split": "train"},
            {"event_id": "e5", "user_id": 2, "item_id": 50, "event_time": 30, "label": 1, "split": "test"},
        ]
    )


def make_valid_artifacts():
    return StrictHistoryBuilder().build(make_valid_events())


def test_strict_history_builder_returns_empty_schemas_for_empty_events():
    events = pd.DataFrame(columns=REQUIRED_COLUMNS)

    artifacts = StrictHistoryBuilder().build(events)

    assert artifacts.user_sequences.empty
    assert artifacts.event_history_index.empty
    assert artifacts.user_sequences.columns.tolist() == StrictHistoryBuilder.USER_SEQUENCE_COLUMNS
    assert artifacts.event_history_index.columns.tolist() == StrictHistoryBuilder.EVENT_HISTORY_INDEX_COLUMNS


def test_strict_history_builder_builds_sorted_sequences_and_strict_offsets():
    artifacts = make_valid_artifacts()
    sequences = artifacts.user_sequences
    history_index = artifacts.event_history_index

    assert sequences["user_id"].tolist() == [1, 2]
    first_user = sequences.iloc[0]
    assert first_user["event_ids"] == ["e1", "e2", "e3"]
    assert first_user["item_ids"] == [10, 20, 30]
    assert first_user["event_times"] == [10, 10, 20]
    assert first_user["labels"] == [0, 1, 0]
    assert first_user["event_split_codes"] == [
        EventSplitCode.TRAIN.value,
        EventSplitCode.VALIDATION.value,
        EventSplitCode.TEST.value,
    ]
    assert first_user["split_counts"] == [1, 1, 1]
    assert first_user["event_count"] == 3
    second_user = sequences.iloc[1]
    assert second_user["event_ids"] == ["e4", "e5"]
    assert second_user["event_split_codes"] == [
        EventSplitCode.TRAIN.value,
        EventSplitCode.TEST.value,
    ]
    assert second_user["split_counts"] == [1, 0, 1]
    assert history_index["event_id"].tolist() == ["e1", "e2", "e3", "e4", "e5"]
    assert history_index.set_index("event_id")["user_seq_index"].to_dict() == {
        "e1": 0,
        "e2": 1,
        "e3": 2,
        "e4": 0,
        "e5": 1,
    }
    assert history_index.set_index("event_id")["history_end"].to_dict() == {
        "e1": 0,
        "e2": 0,
        "e3": 2,
        "e4": 0,
        "e5": 1,
    }
    assert (history_index["history_length"] == history_index["history_end"]).all()
    assert int(sequences["event_count"].sum()) == len(history_index) == 5


@pytest.mark.parametrize("missing_column", REQUIRED_COLUMNS)
def test_strict_history_builder_rejects_each_missing_required_column(missing_column):
    events = make_valid_events().drop(columns=[missing_column])

    with pytest.raises(ValueError, match="事件表缺少字段"):
        StrictHistoryBuilder().build(events)


@pytest.mark.parametrize("column", REQUIRED_COLUMNS)
def test_strict_history_builder_rejects_null_in_each_required_column(column):
    events = make_valid_events()
    events.loc[0, column] = None

    with pytest.raises(ValueError, match="不允许存在缺失值"):
        StrictHistoryBuilder().build(events)


def test_strict_history_builder_rejects_duplicate_event_ids_with_examples():
    events = make_valid_events()
    events.loc[1, "event_id"] = "e4"

    with pytest.raises(ValueError, match="event_id 必须全局唯一.*e4"):
        StrictHistoryBuilder().build(events)


@pytest.mark.parametrize("invalid_event_id", ["", 123, False])
def test_strict_history_builder_rejects_non_empty_string_event_id(invalid_event_id):
    events = make_valid_events()
    events["event_id"] = events["event_id"].astype(object)
    events.loc[0, "event_id"] = invalid_event_id

    with pytest.raises(ValueError, match="event_id 必须全部为非空字符串"):
        StrictHistoryBuilder().build(events)


@pytest.mark.parametrize("column", ["user_id", "item_id", "event_time"])
def test_strict_history_builder_rejects_non_integer_identifier_or_time(column):
    events = make_valid_events()
    events[column] = events[column].astype("float64")

    with pytest.raises(TypeError, match=f"{column} 必须使用整数类型"):
        StrictHistoryBuilder().build(events)


def test_strict_history_builder_rejects_non_numeric_label():
    events = make_valid_events()
    events["label"] = "positive"

    with pytest.raises(TypeError, match="label 必须为数值类型"):
        StrictHistoryBuilder().build(events)


@pytest.mark.parametrize("invalid_split", ["trainning", "TRAIN", "", 0])
def test_strict_history_builder_rejects_invalid_split(invalid_split):
    events = make_valid_events()
    events["split"] = events["split"].astype(object)
    events.loc[0, "split"] = invalid_split

    with pytest.raises(ValueError, match="split 必须全部为 train、validation 或 test"):
        StrictHistoryBuilder().build(events)


def test_strict_history_builder_rejects_interleaved_split_order():
    events = make_valid_events()
    # 用户 1 排序后为 e1/e2/e3，交换 e2/e3 的 split 后
    # event_split_codes 变成 train/test/validation，与分段顺序约束冲突。
    events.loc[events["event_id"] == "e2", "split"] = "test"
    events.loc[events["event_id"] == "e3", "split"] = "validation"

    with pytest.raises(
        ValueError,
        match="split_counts 与 event_split_codes 的数量或分段顺序不一致",
    ):
        StrictHistoryBuilder().build(events)


@pytest.mark.parametrize(
    ("case", "expected_message"),
    [
        pytest.param("duplicate_user", "每个 user_id 只能出现一次", id="duplicate-user"),
        pytest.param("duplicate_index_event", "event_id 不允许重复", id="duplicate-index-event"),
        pytest.param("array_length", "序列数组长度不一致", id="array-length"),
        pytest.param("split_counts_length", "split_counts 必须包含三个元素", id="split-counts-length"),
        pytest.param(
            "split_order_mismatch",
            "split_counts 与 event_split_codes 的数量或分段顺序不一致",
            id="split-order-mismatch",
        ),
        pytest.param("unsorted_times", "事件时间未按升序排列", id="unsorted-times"),
        pytest.param("sequence_duplicate_event", "序列存在重复 event_id", id="sequence-duplicate-event"),
        pytest.param("missing_user", "找不到用户序列", id="missing-user"),
        pytest.param("index_out_of_range", "user_seq_index 越界", id="index-out-of-range"),
        pytest.param("wrong_index_target", "user_seq_index 指向了其他事件", id="wrong-index-target"),
        pytest.param("length_mismatch", "history_length 必须等于 history_end", id="length-mismatch"),
        pytest.param("negative_history_end", "history_end 非法", id="negative-history-end"),
        pytest.param("wrong_history_end", "history_end 错误", id="wrong-history-end"),
    ],
)
def test_validate_output_rejects_each_broken_invariant(case, expected_message):
    artifacts = make_valid_artifacts()
    sequences = copy.deepcopy(artifacts.user_sequences)
    history_index = copy.deepcopy(artifacts.event_history_index)

    if case == "duplicate_user":
        sequences = pd.concat([sequences, sequences.iloc[[0]]], ignore_index=True)
    elif case == "duplicate_index_event":
        history_index = pd.concat([history_index, history_index.iloc[[0]]], ignore_index=True)
    elif case == "array_length":
        sequences.at[0, "item_ids"] = sequences.at[0, "item_ids"][:-1]
    elif case == "split_counts_length":
        # split_counts 长度不参与数组长度一致性校验，可独立命中三元素校验。
        sequences.at[0, "split_counts"] = [1, 1]
    elif case == "split_order_mismatch":
        # 数组长度不变，仅打乱分段顺序：期望 [0, 1, 2]，实际 [0, 2, 1]。
        sequences.at[0, "event_split_codes"] = [0, 2, 1]
    elif case == "unsorted_times":
        # 使用真正递减的序列，确保先命中时间排序校验。
        sequences.at[0, "event_times"] = [20, 10, 20]
    elif case == "sequence_duplicate_event":
        sequences.at[0, "event_ids"] = ["e1", "e1", "e3"]
    elif case == "missing_user":
        history_index.at[0, "user_id"] = 999
    elif case == "index_out_of_range":
        history_index.at[0, "user_seq_index"] = 99
        history_index.at[0, "history_end"] = 0
        history_index.at[0, "history_length"] = 0
    elif case == "wrong_index_target":
        history_index.at[0, "user_seq_index"] = 1
        history_index.at[0, "history_end"] = 0
        history_index.at[0, "history_length"] = 0
    elif case == "length_mismatch":
        history_index.at[0, "history_length"] = 1
    elif case == "negative_history_end":
        history_index.at[0, "history_end"] = -1
        history_index.at[0, "history_length"] = -1
    elif case == "wrong_history_end":
        history_index.at[4, "history_end"] = 0
        history_index.at[4, "history_length"] = 0

    broken = HistoryArtifacts(sequences, history_index)
    with pytest.raises(ValueError, match=expected_message):
        StrictHistoryBuilder()._validate_output(broken)


def test_history_artifacts_is_immutable():
    artifacts = make_valid_artifacts()

    with pytest.raises(FrozenInstanceError):
        artifacts.user_sequences = pd.DataFrame()


def test_event_split_code_mapping_matches_enum_values():
    assert EVENT_SPLIT_CODE_BY_NAME == {
        "train": EventSplitCode.TRAIN.value,
        "validation": EventSplitCode.VALIDATION.value,
        "test": EventSplitCode.TEST.value,
    }
    assert (
        EventSplitCode.TRAIN.value,
        EventSplitCode.VALIDATION.value,
        EventSplitCode.TEST.value,
    ) == (0, 1, 2)
