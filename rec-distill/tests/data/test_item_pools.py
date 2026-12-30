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

"""rec_distill.data.item_pools 的最小粒度单元测试。"""

import pytest
import numpy as np
import pandas as pd

from rec_distill.core.hashing import canonical_hash
from rec_distill.data.item_pools import (
    FullItemPool,
    ItemPoolBase,
    SlidingCumulativeItemPool,
    _validate_event_time,
    _validate_item_id,
)


@pytest.mark.parametrize("item_id", [1, 999, np.int64(7)])
def test_validate_item_id_accepts_positive_integral_values(item_id):
    assert _validate_item_id(item_id) is None


@pytest.mark.parametrize("item_id", [True, False, 1.0, "1", None])
def test_validate_item_id_rejects_non_integral_values(item_id):
    with pytest.raises(TypeError, match="item_id 必须为 int"):
        _validate_item_id(item_id)


@pytest.mark.parametrize("item_id", [0, -1, np.int64(-9)])
def test_validate_item_id_rejects_non_positive_values(item_id):
    with pytest.raises(ValueError, match="item_id 必须为正整数"):
        _validate_item_id(item_id)


@pytest.mark.parametrize("event_time", [0, 1, np.int64(100)])
def test_validate_event_time_accepts_non_negative_integral_values(event_time):
    assert _validate_event_time(event_time) is None


@pytest.mark.parametrize("event_time", [True, 1.5, "10", None])
def test_validate_event_time_rejects_non_integral_values(event_time):
    with pytest.raises(TypeError, match="event_time 必须为整数时间戳"):
        _validate_event_time(event_time)


def test_validate_event_time_rejects_negative_timestamp():
    with pytest.raises(ValueError, match="event_time 不能为负数"):
        _validate_event_time(-1)


def test_full_item_pool_build_sorts_deduplicates_and_supports_membership():
    events = pd.DataFrame({"item_id": [30, 10, 20, 10]})

    pool = FullItemPool().build(events)

    assert pool.item_ids == (10, 20, 30)
    assert len(pool) == 3
    assert 20 in pool
    assert 99 not in pool


def test_full_item_pool_supports_custom_item_id_column():
    events = pd.DataFrame({"movie_id": [2, 1, 2]})

    pool = FullItemPool().build(events, item_id_col="movie_id")

    assert pool.item_ids == (1, 2)


@pytest.mark.parametrize("item_id", [0, -1, True, 1.5])
def test_full_item_pool_build_rejects_invalid_item_id(item_id):
    with pytest.raises((TypeError, ValueError)):
        FullItemPool().build(pd.DataFrame({"item_id": [item_id]}))


@pytest.mark.parametrize(
    ("item_ids", "expected_max"),
    [
        pytest.param([3, 1, 2], 3, id="non-empty"),
        pytest.param([], None, id="empty"),
    ],
)
def test_full_item_pool_to_dict_has_consistent_counts_and_hash(item_ids, expected_max):
    pool = FullItemPool().build(pd.DataFrame({"item_id": item_ids}, dtype="int64"))

    result = pool.to_dict("movies")

    assert result == {
        "namespace": "movies",
        "schema_version": "full_item_v1",
        "item_id_type": "raw_movie_id",
        "item_ids": sorted(item_ids),
        "item_count": len(item_ids),
        "max_item_id": expected_max,
        "content_sha256": canonical_hash(tuple(sorted(item_ids))),
    }


def make_sliding_events():
    return pd.DataFrame(
        [
            {"event_id": "e4", "item_id": 20, "event_time": 20},
            {"event_id": "e2", "item_id": 30, "event_time": 10},
            {"event_id": "e1", "item_id": 10, "event_time": 10},
            {"event_id": "e3", "item_id": 10, "event_time": 20},
            {"event_id": "e5", "item_id": 40, "event_time": 30},
        ]
    )


def test_sliding_pool_build_uses_first_seen_order_and_source_count():
    pool = SlidingCumulativeItemPool().build(make_sliding_events())

    assert pool.item_ids == (10, 30, 20, 40)
    assert pool.first_seen_times == (10, 10, 20, 30)
    assert len(pool) == 4
    assert 30 in pool
    assert 99 not in pool


def test_sliding_pool_constructor_can_build_immediately():
    pool = SlidingCumulativeItemPool(make_sliding_events())

    assert pool.item_ids == (10, 30, 20, 40)


def test_sliding_pool_build_empty_resets_all_state():
    pool = SlidingCumulativeItemPool(make_sliding_events())
    empty = pd.DataFrame(columns=["event_id", "item_id", "event_time"])

    returned = pool.build(empty)

    assert returned is pool
    assert pool.item_ids == ()
    assert pool.first_seen_times == ()
    assert len(pool) == 0


@pytest.mark.parametrize("missing_column", ["event_id", "item_id", "event_time"])
def test_sliding_pool_build_rejects_missing_columns(missing_column):
    events = make_sliding_events().drop(columns=[missing_column])

    with pytest.raises(ValueError, match="事件表缺少字段"):
        SlidingCumulativeItemPool().build(events)


@pytest.mark.parametrize("column", ["event_id", "item_id", "event_time"])
def test_sliding_pool_build_rejects_null_values(column):
    events = make_sliding_events()
    events.loc[0, column] = None

    with pytest.raises(ValueError, match="不允许为空"):
        SlidingCumulativeItemPool().build(events)


def test_sliding_pool_build_rejects_duplicate_event_ids():
    events = make_sliding_events()
    events.loc[1, "event_id"] = "e4"

    with pytest.raises(ValueError, match="event_id 不允许重复"):
        SlidingCumulativeItemPool().build(events)


@pytest.mark.parametrize("invalid_event_id", ["", 1, False])
def test_sliding_pool_build_rejects_invalid_event_id(invalid_event_id):
    events = make_sliding_events()
    events["event_id"] = events["event_id"].astype(object)
    events.loc[0, "event_id"] = invalid_event_id

    with pytest.raises(ValueError, match="event_id 必须为非空字符串"):
        SlidingCumulativeItemPool().build(events)


@pytest.mark.parametrize(
    ("column", "invalid_value", "expected_error"),
    [
        pytest.param("item_id", 0, ValueError, id="zero-item"),
        pytest.param("item_id", 1.5, TypeError, id="float-item"),
        pytest.param("event_time", -1, ValueError, id="negative-time"),
        pytest.param("event_time", 1.5, TypeError, id="float-time"),
    ],
)
def test_sliding_pool_build_rejects_invalid_item_or_time(
    column,
    invalid_value,
    expected_error,
):
    events = make_sliding_events()
    # 避免 pandas 在为 int64 列写入 float 时提前抛错，确保异常来自被测校验。
    events[column] = events[column].astype(object)
    events.loc[0, column] = invalid_value

    with pytest.raises(expected_error):
        SlidingCumulativeItemPool().build(events)


@pytest.mark.parametrize(
    ("event_time", "expected_end", "expected_items"),
    [
        pytest.param(0, 0, [], id="before-first"),
        pytest.param(10, 0, [], id="same-time-is-invisible"),
        pytest.param(11, 2, [10, 30], id="after-first-time"),
        pytest.param(20, 2, [10, 30], id="same-second-time-is-invisible"),
        pytest.param(31, 4, [10, 30, 20, 40], id="after-last"),
    ],
)
def test_sliding_pool_time_queries_use_strict_prefix(
    event_time,
    expected_end,
    expected_items,
):
    pool = SlidingCumulativeItemPool(make_sliding_events())

    assert pool.pool_end_before(event_time) == expected_end
    assert list(pool.iter_before(event_time)) == expected_items


def test_sliding_pool_to_dict_has_consistent_counts_order_and_hashes():
    pool = SlidingCumulativeItemPool(make_sliding_events())

    result = pool.to_dict("movies")

    assert result == {
        "namespace": "movies",
        "schema_version": "cumulative_item_pool_v1",
        "item_id_type": "raw_movie_id",
        "sort_keys": "event_time_asc,event_id_asc",
        "membership_rule": "first_seen_time < event_time",
        "unique_item_count": 4,
        "source_event_count": 5,
        "item_ids": [10, 30, 20, 40],
        "first_seen_times": [10, 10, 20, 30],
        "item_ids_sha256": canonical_hash((10, 30, 20, 40)),
        "first_seen_times_sha256": canonical_hash((10, 10, 20, 30)),
    }


@pytest.mark.parametrize(
    ("state_updates", "expected_message"),
    [
        pytest.param({"_item_set": frozenset({10})}, "不允许存在重复", id="base-duplicate-check"),
        pytest.param({"_first_seen_times": (10,)}, "长度必须一致", id="length-mismatch"),
        pytest.param({"_item_set": frozenset({10, 30, 20, 999})}, "内容不一致", id="set-mismatch"),
        pytest.param({"_first_seen_times": (20, 10, 20, 30)}, "非递减顺序", id="unsorted-times"),
        pytest.param({"_source_event_count": 1}, "源事件数量不能小于", id="source-count"),
    ],
)
def test_sliding_pool_validate_rejects_inconsistent_state(state_updates, expected_message):
    pool = SlidingCumulativeItemPool(make_sliding_events())
    for name, value in state_updates.items():
        setattr(pool, name, value)

    with pytest.raises(ValueError, match=expected_message):
        pool.validate()


def test_item_pool_base_is_abstract():
    with pytest.raises(TypeError):
        ItemPoolBase()


class _MinimalItemPool(ItemPoolBase):
    """仅实现抽象契约、不覆写 __contains__ 的最小物品池。"""

    def build(self, events: pd.DataFrame):
        self._item_ids = tuple(events["item_id"])
        self._item_set = frozenset(self._item_ids)
        return self

    @property
    def item_ids(self) -> tuple[int, ...]:
        return self._item_ids


def test_item_pool_base_abstract_build_body_raises_not_implemented():
    pool = _MinimalItemPool()

    with pytest.raises(NotImplementedError):
        ItemPoolBase.build(pool, pd.DataFrame({"item_id": [1]}))


def test_item_pool_base_abstract_item_ids_body_raises_not_implemented():
    pool = _MinimalItemPool()

    with pytest.raises(NotImplementedError):
        ItemPoolBase.item_ids.fget(pool)


def test_item_pool_base_contains_uses_item_ids_membership():
    pool = _MinimalItemPool().build(pd.DataFrame({"item_id": [2, 1]}))

    # 基类默认实现基于 item_ids 元组逐一比较，而非子类的 _item_set 查询。
    assert 1 in pool
    assert 2 in pool
    assert 3 not in pool
    assert "1" not in pool
    assert len(pool) == 2
