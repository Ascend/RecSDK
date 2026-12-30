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

from datetime import datetime

import numpy as np
import pandas as pd

from rec_distill.core.validation import require_finite_number

class GlobalTimeSplitter:
    """
    按全局时间划分 train、validation、test。

    切分规则：
    1.	对事件表按 event_time 分组，每个分组内按event_id从小到大排序，统计每个分组的事件数
    2.	按时间从早到晚计算累计事件数。
    3.	选择最接近总事件数 train_ratio 的时间组边界作为 train_end。
    4.	选择最接近总事件数 (train_ratio + validation_ratio) 的时间组边界作为 validation_end。
    5.	同一 event_time 的全部事件必须进入同一分区。
    6.	边界存在并列时选择较早时间组。
    7.	为 train 后至少保留两个时间组，为 validation 后至少保留一个时间组。
    8.	记录实际分区比例，不强求数学上精确等于目标比例。
    """
    def __init__(
        self,
        train_ratio: float,
        validation_ratio: float,
    ) -> None:
        self.train_ratio = require_finite_number(
            "train_ratio",
            train_ratio,
            minimum=0,
            maximum=1,
            include_minimum=False,
            include_maximum=False,
        )
        self.validation_ratio = require_finite_number(
            "validation_ratio",
            validation_ratio,
            minimum=0,
            maximum=1,
            include_minimum=False,
            include_maximum=False,
        )
        ratio_sum = self.train_ratio + self.validation_ratio
        if ratio_sum >= 1:
            raise ValueError(
                "train_ratio + validation_ratio 必须 < 1，"
                f"实际为 {ratio_sum}"
            )

    def split(self, events: pd.DataFrame) -> pd.DataFrame:
        if events.empty:
            raise ValueError("事件表不能为空，无法划分 train、validation、test")

        # 1. 对事件表按 event_time 分组，统计每个分组的事件数
        group_counts = events.groupby('event_time').size().reset_index(name='count')

        # 2. 按时间从早到晚排序（确保时间顺序正确）
        group_counts = group_counts.sort_values(by='event_time', ascending=True).reset_index(drop=True)

        # 3. 计算累计事件数
        group_counts['cumsum_count'] = group_counts['count'].cumsum()
        total_events = group_counts['cumsum_count'].iloc[-1]
        # 计算目标切分点的事件数阈值
        train_threshold = int(total_events * self.train_ratio)
        val_threshold = int(total_events * (self.train_ratio + self.validation_ratio))

        # 4. 寻找最接近阈值的时间组边界
        group_counts['diff_train'] = (group_counts['cumsum_count'] - train_threshold).abs()
        group_counts['diff_val'] = (group_counts['cumsum_count'] - val_threshold).abs()
        train_idx = group_counts['diff_train'].idxmin()
        train_end_time = group_counts.loc[train_idx, 'event_time']
        val_idx = group_counts['diff_val'].idxmin()
        val_end_time = group_counts.loc[val_idx, 'event_time']

        # 5. 切分规则7检查：为 train 后至少保留两个时间组，为 validation 后至少保留一个时间组
        n_groups = len(group_counts)    # 全局时间组数量
        if n_groups < 3:
            raise ValueError(
                "数据量不足，无法划分出三个非空集合："
                f"不同 event_time 数量为 {n_groups}"
            )

        # 修正 train 边界
        if (n_groups - 1 - train_idx) < 2:
            # 如果不足，强制将 train_end 向前移动，直到满足条件
            # 即 train_idx 最大只能是 n_groups - 3
            max_train_idx = n_groups - 3
            if train_idx > max_train_idx:
                train_idx = max_train_idx
                train_end_time = group_counts.loc[train_idx, 'event_time']
                print(f"警告：为满足切分规则7，训练集结束时间已调整至: {train_end_time}")

        # 修正 val 边界
        if (n_groups - 1 - val_idx) < 1:
            max_val_idx = n_groups - 2
            if val_idx > max_val_idx:
                val_idx = max_val_idx
                val_end_time = group_counts.loc[val_idx, 'event_time']
                print(f"警告：为满足切分规则7，验证集结束时间已调整至: {val_end_time}")

        if val_end_time <= train_end_time:
            next_time_idx = group_counts[group_counts['event_time'] > train_end_time].index.min()
            if pd.notna(next_time_idx):
                val_end_time = group_counts.loc[next_time_idx, 'event_time']
                print(f"警告：验证集结束时间已调整至训练集之后: {val_end_time}")
            else:
                raise ValueError("数据量不足，无法划分出三个非空集合")

        # 6. 根据确定的时间边界将原数据划分为train、val、test
        sort_keys = ['event_time', 'event_id']
        events_sorted = events.sort_values(
            by=sort_keys, ascending=[True] * len(sort_keys)
        ).reset_index(drop=True)

        events_sorted['split'] = 'unknown'
        conditions = [
            events_sorted['event_time'] <= train_end_time,
            (events_sorted['event_time'] > train_end_time) & (events_sorted['event_time'] <= val_end_time),
            events_sorted['event_time'] > val_end_time
        ]
        choices = ['train', 'validation', 'test']
        events_sorted['split'] = np.select(conditions, choices, default='unknown')

        # 7. 记录实际分区比例
        train_count = sum(events_sorted['split'] == 'train')
        val_count = sum(events_sorted['split'] == 'validation')
        test_count = sum(events_sorted['split'] == 'test')

        actual_train_ratio = train_count / total_events
        actual_val_ratio = val_count / total_events
        actual_test_ratio = test_count / total_events

        deviation_train = abs(actual_train_ratio - self.train_ratio)
        deviation_val = abs(actual_val_ratio - self.validation_ratio)
        deviation_test = abs(actual_test_ratio - (1 - self.train_ratio - self.validation_ratio))
        max_deviation = max(deviation_train, deviation_val, deviation_test)

        # 配置摘要
        config_summary = {
                "target_ratios": [self.train_ratio, self.validation_ratio],
                "sort_keys": sort_keys,
                "engine": "pandas_pyarrow"
            }

        # 构建最终摘要字典
        audit_summary = {
            "timestamp": datetime.now().isoformat(),
            "total_events": total_events,
            "partition_counts": {
                "train": train_count,
                "validation": val_count,
                "test": test_count
            },
            "actual_ratios": {
                "train": round(actual_train_ratio, 6),
                "validation": round(actual_val_ratio, 6),
                "test": round(actual_test_ratio, 6)
            },
            "boundaries": {
                "train_end_time": str(train_end_time),
                "validation_end_time": str(val_end_time)
            },
            "global_time_groups": n_groups,
            "max_ratio_deviation": round(max_deviation, 6),
            "config": config_summary
        }
        print("切分摘要:", audit_summary)

        return events_sorted
