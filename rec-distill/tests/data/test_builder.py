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

"""rec_distill.data.builder 的最小粒度单元测试。"""

from unittest.mock import Mock

import pytest
import pandas as pd

from rec_distill.data.builder import (
    EventBuilderFactory,
    EventTableBuilder,
    ML1MEventTableBuilder,
    ML20MEventTableBuilder,
)


@pytest.mark.parametrize(
    ("dataset_name", "expected_type"),
    [
        pytest.param("ml-1m", ML1MEventTableBuilder, id="ml-1m"),
        pytest.param("ml-20m", ML20MEventTableBuilder, id="ml-20m"),
    ],
)
def test_event_builder_factory_creates_expected_builder(dataset_name, expected_type):
    builder = EventBuilderFactory.create(dataset_name)

    assert type(builder) is expected_type


@pytest.mark.parametrize("dataset_name", ["", "ML-1M", "unknown", None])
def test_event_builder_factory_rejects_unknown_dataset(dataset_name):
    with pytest.raises(ValueError, match="不支持的数据集"):
        EventBuilderFactory.create(dataset_name)


def test_event_table_builder_build_delegates_parse_and_conversion():
    raw_data = pd.DataFrame({"raw": [1]})
    expected = pd.DataFrame({"event_id": ["e1"]})
    builder = ML1MEventTableBuilder()
    builder._parse = Mock(return_value=raw_data)
    builder._to_event_table = Mock(return_value=expected)

    actual = builder.build("/data/ml1m")

    assert actual is expected
    builder._parse.assert_called_once_with("/data/ml1m")
    builder._to_event_table.assert_called_once_with(raw_data, "/data/ml1m")


@pytest.mark.parametrize("source_is_directory", [True, False], ids=["directory", "file"])
def test_ml1m_parse_selects_ratings_source_and_schema(
    tmp_path,
    monkeypatch,
    source_is_directory,
):
    expected = pd.DataFrame({"user_id": [1]})
    read_csv = Mock(return_value=expected)
    monkeypatch.setattr(pd, "read_csv", read_csv)
    source = tmp_path if source_is_directory else tmp_path / "custom.dat"

    actual = ML1MEventTableBuilder()._parse(str(source))

    assert actual is expected
    expected_source = source / "ratings.dat" if source_is_directory else source
    read_csv.assert_called_once_with(
        expected_source,
        sep="::",
        names=["user_id", "movie_id", "rating", "unix_timestamp"],
        engine="python",
    )


def test_ml1m_to_event_table_sorts_and_generates_unique_event_ids():
    raw_data = pd.DataFrame(
        [
            {"user_id": 2, "movie_id": 20, "rating": 4, "unix_timestamp": 1},
            {"user_id": 1, "movie_id": 11, "rating": 5, "unix_timestamp": 0},
            {"user_id": 1, "movie_id": 10, "rating": 3, "unix_timestamp": 0},
        ]
    )

    events = ML1MEventTableBuilder()._to_event_table(raw_data, "/unused")

    assert events.columns.tolist() == [
        "event_id",
        "user_id",
        "item_id",
        "label",
        "event_time",
    ]
    assert events["event_id"].tolist() == [
        "ml_1m-1-1970-01-01_00:00:00-1",
        "ml_1m-1-1970-01-01_00:00:00-2",
        "ml_1m-2-1970-01-01_00:00:01-1",
    ]
    assert events["user_id"].tolist() == [1, 1, 2]
    assert events["item_id"].tolist() == [10, 11, 20]
    assert events["label"].tolist() == [3, 5, 4]
    assert events["event_time"].tolist() == [0, 0, 1000]
    assert events["event_id"].is_unique


@pytest.mark.parametrize(
    "method_name",
    ["_parse", "_to_event_table"],
)
def test_ml20m_builder_methods_are_explicitly_unimplemented(method_name):
    builder = ML20MEventTableBuilder()
    args = ("/raw",) if method_name == "_parse" else (pd.DataFrame(), "/raw")

    with pytest.raises(NotImplementedError):
        getattr(builder, method_name)(*args)


def test_event_table_builder_cannot_be_instantiated_without_contract():
    with pytest.raises(TypeError):
        EventTableBuilder()


@pytest.mark.parametrize(
    "method_name",
    ["_parse", "_to_event_table"],
)
def test_event_table_builder_abstract_method_bodies_raise_not_implemented(method_name):
    # 抽象方法只声明契约，以未绑定方式调用基类函数体必须显式拒绝执行。
    builder = ML1MEventTableBuilder()
    args = (builder, "/raw") if method_name == "_parse" else (builder, pd.DataFrame(), "/raw")

    with pytest.raises(NotImplementedError):
        getattr(EventTableBuilder, method_name)(*args)
