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

from itertools import islice
from numbers import Integral
from bisect import bisect_left
from abc import ABC, abstractmethod
from collections.abc import Iterator

import pandas as pd

from rec_distill.core.hashing import canonical_hash


def _validate_item_id(item_id: int) -> None:
    """物品 ID 使用原始 movie_id，必须为正整数。"""
    if isinstance(item_id, bool) or not isinstance(item_id, Integral):
        raise TypeError(
            f"item_id 必须为 int，实际为 {type(item_id).__name__}"
        )

    if item_id <= 0:
        raise ValueError(f"item_id 必须为正整数，实际为 {item_id}")


def _validate_event_time(event_time: int) -> None:
    if isinstance(event_time, bool) or not isinstance(event_time, Integral):
        raise TypeError(
            f"event_time 必须为整数时间戳，实际类型为 {type(event_time).__name__}"
        )

    if event_time < 0:
        raise ValueError(
            f"event_time 不能为负数，实际为 {event_time}"
        )


class ItemPoolBase(ABC):
    """物品池公共契约。"""
    def __init__(self) -> None:
        self._item_ids = tuple()
        self._item_set = frozenset()    # 不可变的集合

    @abstractmethod
    def build(self, events: pd.DataFrame):
        raise NotImplementedError

    @property
    @abstractmethod
    def item_ids(self) -> tuple[int, ...]:
        """返回当前物品池保存的全部去重原始 item_id。"""
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self.item_ids)

    def __contains__(self, item_id: int) -> bool:
        return item_id in self.item_ids

    def validate(self) -> None:
        """校验公共物品池契约。"""

        if len(self._item_ids) != len(self._item_set):
            raise ValueError("物品池中不允许存在重复 item_id")


class FullItemPool(ItemPoolBase):
    """全量静态物品目录。

    数据来源：
    train＋validation＋test 对应的完整物品目录。

    用途：
    随机负例抽样、物品 ID 校验、模型目录与导出摘要。

    顺序：
    按原始 item_id 升序，与时间无关。
    """
    SCHEMA_VERSION = "full_item_v1"

    def build(self, events: pd.DataFrame, item_id_col: str = "item_id") -> None:
        if item_id_col not in events.columns:
            raise ValueError(f"事件表缺少字段：{[item_id_col]}")

        item_ids = tuple(events[item_id_col])
        for item_id in item_ids:
            _validate_item_id(item_id)

        new_item_ids = tuple(sorted({int(item_id) for item_id in item_ids}))
        new_item_set = frozenset(new_item_ids)
        self._item_ids = new_item_ids
        self._item_set = new_item_set
        self.validate()
        return self


    @property
    def item_ids(self) -> tuple[int, ...]:
        return self._item_ids

    def __contains__(self, item_id: int) -> bool:
        return item_id in self._item_set

    def to_dict(self, dataset_name: str) -> dict:
        """转换为可 JSON 序列化的物品目录结构。"""
        return {
            "namespace": dataset_name,
            "schema_version": self.SCHEMA_VERSION,
            "item_id_type": "raw_movie_id",
            "item_ids": list(self._item_ids),
            "item_count": len(self._item_ids),
            "max_item_id": max(self._item_ids) if self._item_ids else None,
            "content_sha256": canonical_hash(self._item_ids),
        }


class SlidingCumulativeItemPool(ItemPoolBase):
    """仅基于训练集构建的滑动累积物品池。

    保存内容：
    1. _item_ids：按首次出现顺序排列的去重原始 item_id；
    2. _first_seen_times：与 item_id 一一对应的首次出现时间。

    任意 event_time 对应的历史可见物品池，
    均通过 item_ids 的一个前缀表示。
    """

    SCHEMA_VERSION = "cumulative_item_pool_v1"

    def __init__(
        self,
        events: pd.DataFrame | None = None,
    ) -> None:
        super().__init__()

        self._first_seen_times: tuple[int, ...] = tuple()
        self._source_event_count = 0

        if events is not None:
            self.build(events)

    @property
    def item_ids(self) -> tuple[int, ...]:
        """返回按首次出现顺序排列的去重原始 item_id。"""
        return self._item_ids

    @property
    def first_seen_times(self) -> tuple[int, ...]:
        """返回每个物品在训练集中的首次出现时间。"""
        return self._first_seen_times

    def __contains__(self, item_id: int) -> bool:
        """利用集合实现 O(1) 成员查询。"""
        return item_id in self._item_set

    def build(self, events: pd.DataFrame):
        """根据训练事件表构建累积物品池。"""
        required_columns = {
            "event_id",
            "item_id",
            "event_time",
        }

        missing_columns = required_columns - set(events.columns)    # 集合的差集

        if missing_columns:
            raise ValueError(f"事件表缺少字段：{sorted(missing_columns)}")

        # 空事件表的特殊处理
        if events.empty:
            self._item_ids = tuple()
            self._item_set = frozenset()
            self._first_seen_times = tuple()
            self._source_event_count = 0
            self.validate()
            return self

        work = events.loc[:, ["event_id", "item_id", "event_time"],].copy()

        if work.isna().any().any():
            raise ValueError("event_id、item_id、event_time 不允许为空")

        if work["event_id"].duplicated().any():
            raise ValueError(f"event_id 不允许重复")

        # 先检查类型，避免 int(1.5) 之类的静默截断。
        for event_id, item_id, event_time in work.itertuples(index=False, name=None,):
            if not isinstance(event_id, str) or not event_id:
                raise ValueError(f"event_id 必须为非空字符串，实际为 {event_id!r}")

            _validate_item_id(item_id)
            _validate_event_time(event_time)

        # 统一转换为 Python int，避免后续 JSON 序列化 numpy 标量。
        work["item_id"] = work["item_id"].map(int)
        work["event_time"] = work["event_time"].map(int)

        # 同时间戳使用 event_id 确定顺序。
        ordered = work.sort_values(
            by=["event_time", "event_id"],
            ascending=[True, True],
            kind="stable",  #
        )

        item_ids: list[int] = []
        first_seen_times: list[int] = []
        seen_item_ids: set[int] = set()

        for event_id, item_id, event_time in ordered.itertuples(index=False, name=None,):
            # 物品重复出现时，不重复写入物品池。
            if item_id in seen_item_ids:
                continue

            seen_item_ids.add(item_id)
            item_ids.append(item_id)
            first_seen_times.append(event_time)

        # 构建与校验全部完成后，再一次性更新对象状态。
        new_item_ids = tuple(item_ids)
        new_first_seen_times = tuple(first_seen_times)

        self._item_ids = new_item_ids
        self._item_set = frozenset(new_item_ids)
        self._first_seen_times = new_first_seen_times
        self._source_event_count = len(work)

        self.validate()
        return self

    def validate(self) -> None:
        """执行基类校验及累积物品池专属校验。"""
        super().validate()

        if len(self._item_ids) != len(self._first_seen_times):
            raise ValueError("item_ids 与 first_seen_times 长度必须一致")

        if self._item_set != frozenset(self._item_ids):
            raise ValueError("_item_set 与 _item_ids 内容不一致")

        for event_time in self._first_seen_times:
            _validate_event_time(event_time)

        if list(self._first_seen_times) != sorted(
            self._first_seen_times
        ):
            raise ValueError("first_seen_times 必须为非递减顺序")

        if self._source_event_count < len(self._item_ids):
            raise ValueError("源事件数量不能小于去重物品数量")

    def pool_end_before(self, event_time: int) -> int:
        """返回满足 first_seen_time < event_time 的前缀长度。"""
        _validate_event_time(event_time)

        # 使用 bisect_left，排除当前时间戳才首次出现的物品。
        return bisect_left(self._first_seen_times, event_time,)

    def iter_before(
        self,
        event_time: int,
    ) -> Iterator[int]:
        pool_end = self.pool_end_before(event_time)

        return islice(self._item_ids, pool_end,)    # 从迭代器 self._item_ids 中截取前 pool_end 个元素

    def to_dict(self, dataset_name: str) -> dict:
        """转换为 cumulative_item_pools.json 的逻辑结构。"""
        return {
            "namespace": dataset_name,
            "schema_version": self.SCHEMA_VERSION,
            "item_id_type": "raw_movie_id",
            "sort_keys": "event_time_asc,event_id_asc",
            "membership_rule": "first_seen_time < event_time",
            "unique_item_count": len(self),
            "source_event_count": self._source_event_count,
            "item_ids": list(self._item_ids),
            "first_seen_times": list(self._first_seen_times),
            "item_ids_sha256": canonical_hash(self._item_ids),
            "first_seen_times_sha256": canonical_hash(self._first_seen_times),
        }
