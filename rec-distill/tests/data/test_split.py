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

"""rec_distill.data.split 的最小粒度单元测试。"""

import pytest
import pandas as pd

from rec_distill.data.split import GlobalTimeSplitter


def make_events(group_sizes):
    rows = []
    event_number = 0
    for event_time, group_size in enumerate(group_sizes, start=1):
        for _ in range(group_size):
            event_number += 1
            rows.append(
                {
                    "event_id": f"e{event_number:02d}",
                    "event_time": event_time,
                    "value": event_number,
                }
            )
    return pd.DataFrame(rows).sample(frac=1, random_state=7).reset_index(drop=True)


def test_global_time_splitter_assigns_every_event_once_in_sorted_order(capsys):
    events = make_events([1] * 10)

    result = GlobalTimeSplitter(0.8, 0.1).split(events)

    assert result["event_time"].is_monotonic_increasing
    assert result.groupby("event_time")["event_id"].apply(
        lambda values: values.is_monotonic_increasing
    ).all()
    assert result["split"].value_counts().to_dict() == {
        "train": 8,
        "validation": 1,
        "test": 1,
    }
    assert set(result["event_id"]) == set(events["event_id"])
    assert len(result) == len(events)
    assert "split" not in events.columns
    assert "切分摘要" in capsys.readouterr().out


def test_global_time_splitter_keeps_same_timestamp_in_one_partition():
    events = make_events([2, 1, 1, 1, 1])

    result = GlobalTimeSplitter(0.8, 0.1).split(events)

    split_by_time = result.groupby("event_time")["split"].nunique()
    assert (split_by_time == 1).all()
    assert result.loc[result["event_time"] == 1, "split"].eq("train").all()
    assert result["split"].value_counts().to_dict() == {
        "train": 4,
        "validation": 1,
        "test": 1,
    }


def test_global_time_splitter_resolves_threshold_tie_to_earlier_group():
    # 累计事件数为 7 和 9 时与训练阈值 8 等距，应选择较早的 7。
    events = make_events([2, 5, 2, 1])

    result = GlobalTimeSplitter(0.8, 0.1).split(events)

    assert result["split"].value_counts().to_dict() == {
        "train": 7,
        "validation": 2,
        "test": 1,
    }
    assert result.loc[result["split"] == "train", "event_time"].max() == 2


def test_global_time_splitter_moves_train_boundary_to_reserve_two_groups(capsys):
    events = make_events([1, 1, 1, 7])

    result = GlobalTimeSplitter(0.8, 0.1).split(events)

    assert result["split"].value_counts().to_dict() == {
        "train": 2,
        "validation": 1,
        "test": 7,
    }
    assert result.loc[result["split"] == "train", "event_time"].max() == 2
    assert "训练集结束时间已调整" in capsys.readouterr().out


def test_global_time_splitter_moves_validation_boundary_after_train(capsys):
    # 两个阈值都落在第三个时间组，验证边界必须后移一个时间组。
    events = make_events([1, 1, 1, 1, 1])

    result = GlobalTimeSplitter(0.6, 0.1).split(events)

    assert result["split"].value_counts().to_dict() == {
        "train": 3,
        "validation": 1,
        "test": 1,
    }
    assert result.loc[result["split"] == "validation", "event_time"].tolist() == [4]
    assert "验证集结束时间已调整至训练集之后" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("train_ratio", "validation_ratio", "expected_counts"),
    [
        pytest.param(0.6, 0.2, {"train": 6, "validation": 2, "test": 2}, id="60-20-20"),
        pytest.param(0.5, 0.3, {"train": 5, "validation": 3, "test": 2}, id="50-30-20"),
    ],
)
def test_global_time_splitter_supports_custom_ratios(
    train_ratio,
    validation_ratio,
    expected_counts,
):
    result = GlobalTimeSplitter(train_ratio, validation_ratio).split(
        make_events([1] * 10)
    )

    assert result["split"].value_counts().to_dict() == expected_counts
    assert (result["split"] != "unknown").all()
