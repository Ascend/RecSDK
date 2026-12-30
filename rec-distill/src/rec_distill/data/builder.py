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

from pathlib import Path
from abc import ABC, abstractmethod

import pandas as pd


class EventTableBuilder(ABC):
    """事件表构建接口，负责统一不同数据集的输出格式。"""

    def build(self, raw_path: str) -> pd.DataFrame:
        raw_data = self._parse(raw_path)
        return self._to_event_table(raw_data, raw_path)

    @abstractmethod
    def _parse(self, raw_path: str) -> pd.DataFrame:
        """读取特定数据集的原始文件。"""
        raise NotImplementedError

    @abstractmethod
    def _to_event_table(self, raw_data: pd.DataFrame, raw_path: str) -> pd.DataFrame:
        """将原始数据转换为统一事件表。"""
        raise NotImplementedError


class ML1MEventTableBuilder(EventTableBuilder):
    """ML-1M 事件表构建器。"""

    def _parse(self, raw_path: str) -> pd.DataFrame:
        source = Path(raw_path).expanduser()
        if source.is_dir():
            source = source / "ratings.dat"
        ratings = pd.read_csv(
            source,
            sep="::",
            names=["user_id", "movie_id", "rating", "unix_timestamp"],
            engine='python'
        )
        return ratings

    def _to_event_table(self, raw_data: pd.DataFrame, raw_path: str) -> pd.DataFrame:
        raw_data = raw_data.sort_values(
            by=["user_id", "unix_timestamp", "movie_id"],
            ascending=[True, True, True]
        ).reset_index(drop=True)

        raw_data['seq_num'] = raw_data.groupby(['user_id', 'unix_timestamp']).cumcount() + 1
        raw_data['time_str'] = pd.to_datetime(raw_data['unix_timestamp'], unit='s').dt.strftime(
            '%Y-%m-%d %H:%M:%S')  # unix_timestamp 转换为可读时间格式
        raw_data['unix_timestamp_ms'] = raw_data['unix_timestamp'] * 1000
        event_id = (
                "ml_1m" +
                "-" + raw_data['user_id'].astype(str) +
                "-" + raw_data['time_str'].str.replace(' ', '_') +
                "-" + raw_data['seq_num'].astype(str)
        )
        raw_data.insert(0, 'event_id', event_id)

        del raw_data['seq_num']
        del raw_data['time_str']
        del raw_data['unix_timestamp']
        raw_data = raw_data.rename(columns={
            "event_id": "event_id",
            "user_id": "user_id",
            "movie_id": "item_id",
            "rating": "label",
            "unix_timestamp_ms": "event_time",
        })

        return raw_data


class ML20MEventTableBuilder(EventTableBuilder):
    """ML-20M 事件表构建器。"""

    def _parse(self, raw_path: str) -> pd.DataFrame:
        raise NotImplementedError

    def _to_event_table(self, raw_data: pd.DataFrame, raw_path: str) -> pd.DataFrame:
        raise NotImplementedError


class EventBuilderFactory:
    """根据数据集名称创建对应的事件表构建器。"""

    @staticmethod
    def create(dataset_name: str) -> EventTableBuilder:
        builders: dict[str, type[EventTableBuilder]] = {
            "ml-1m": ML1MEventTableBuilder,
            "ml-20m": ML20MEventTableBuilder,
        }

        if dataset_name not in builders:
            raise ValueError(f"不支持的数据集：{dataset_name}")

        return builders[dataset_name]()
