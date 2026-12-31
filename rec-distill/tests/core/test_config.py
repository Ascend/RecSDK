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

"""rec_distill.core.config 的最小粒度单元测试。"""

import pytest

from rec_distill.core import config
from rec_distill.core.errors import CapabilityError, ConfigError


def make_data():
    return {
        "dataset": {"name": "ml-1m"},
        "models": {
            "teacher": {"model_type": "hstu"},
            "students": {"student": {"model_type": "hstu"}},
        },
        "training": {
            "objectives": [{"name": "label_ce", "weight": 1.0}],
        },
        "signals": {"store": "memory"},
        "backend": {"name": "cpu"},
    }


def make_resolved(data=None, source_path=None):
    return config.ResolvedConfig(
        data=make_data() if data is None else data,
        config_sha256="0" * 64,
        source_path=source_path,
    )


def test_resolved_config_to_dict_returns_independent_deep_copy():
    resolved = make_resolved()

    copied = resolved.to_dict()
    copied["models"]["teacher"]["model_type"] = "changed"

    assert copied != resolved.data
    assert resolved.data["models"]["teacher"]["model_type"] == "hstu"


def test_config_loader_reads_yaml_mapping(tmp_path):
    path = tmp_path / "recipe.yaml"
    path.write_text("backend:\n  name: cpu\nseed: 42\n", encoding="utf-8")

    assert config.ConfigLoader.load(path) == {
        "backend": {"name": "cpu"},
        "seed": 42,
    }


def test_config_loader_wraps_file_read_error(tmp_path):
    path = tmp_path / "missing.yaml"

    with pytest.raises(ConfigError) as exc_info:
        config.ConfigLoader.load(path)

    assert str(exc_info.value) == f"无法读取配置文件：{path}"
    assert isinstance(exc_info.value.__cause__, OSError)


def test_config_loader_wraps_yaml_parse_error(tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text("key: [", encoding="utf-8")

    with pytest.raises(ConfigError) as exc_info:
        config.ConfigLoader.load(path)

    assert str(exc_info.value) == f"YAML 解析失败：{path}"


@pytest.mark.parametrize("content", ["", "- item\n", "plain text\n"])
def test_config_loader_rejects_non_mapping_yaml(tmp_path, content):
    path = tmp_path / "recipe.yaml"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ConfigError, match="recipe 顶层必须是 Mapping"):
        config.ConfigLoader.load(path)


@pytest.mark.parametrize("raw", [None, [], "config", 1])
def test_resolver_rejects_non_mapping_raw_config(raw):
    with pytest.raises(ConfigError, match="raw 必须是 Mapping"):
        config.ConfigResolver().resolve(raw)


def test_resolver_expands_common_model_parameters_with_nested_override():
    raw = {
        "models": {
            "common": {"model_type": "hstu", "nested": {"shared": 1, "value": 2}},
            "teacher": {"nested": {"value": 3}},
            "students": {
                "first": {"dropout": 0.1},
                "second": {"nested": {"shared": 9}},
            },
            "metadata": {"owner": "recommendation"},
        }
    }

    resolved = config.ConfigResolver().resolve(raw)

    models = resolved.data["models"]
    assert "common" not in models
    assert models["teacher"] == {
        "model_type": "hstu",
        "nested": {"shared": 1, "value": 3},
    }
    assert models["students"]["first"] == {
        "model_type": "hstu",
        "nested": {"shared": 1, "value": 2},
        "dropout": 0.1,
    }
    assert models["students"]["second"]["nested"] == {"shared": 9, "value": 2}
    assert models["metadata"] == {"owner": "recommendation"}
    assert raw["models"]["common"]["nested"] == {"shared": 1, "value": 2}


@pytest.mark.parametrize("raw", [{}, {"models": None}])
def test_resolver_leaves_missing_or_null_models_for_validator(raw):
    resolved = config.ConfigResolver().resolve(raw)

    assert resolved.data == raw


@pytest.mark.parametrize(
    ("models", "expected_message"),
    [
        pytest.param([], "models 必须是 Mapping", id="models-not-mapping"),
        pytest.param({"common": []}, "models.common 必须是 Mapping", id="common-not-mapping"),
        pytest.param({"teacher": []}, "models.teacher 必须是 Mapping", id="teacher-not-mapping"),
        pytest.param({"students": []}, "models.students 必须是 Mapping", id="students-not-mapping"),
        pytest.param(
            {"students": {"bad": []}},
            "models.students.bad 必须是 Mapping",
            id="student-not-mapping",
        ),
    ],
)
def test_resolver_rejects_invalid_model_containers(models, expected_message):
    with pytest.raises(ConfigError) as exc_info:
        config.ConfigResolver().resolve({"models": models})

    assert str(exc_info.value) == expected_message


def test_deep_merge_replaces_non_mapping_override_with_deep_copy():
    base = {"nested": {"old": 1}}
    override = {"nested": [1, 2]}

    merged = config._deep_merge(base, override)
    merged["nested"].append(3)

    assert merged == {"nested": [1, 2, 3]}
    assert base == {"nested": {"old": 1}}
    assert override == {"nested": [1, 2]}


def test_deep_merge_replaces_non_mapping_base():
    assert config._deep_merge([1], {"new": 2}) == {"new": 2}


def test_resolver_expands_environment_in_all_supported_containers(monkeypatch):
    monkeypatch.setenv("REC_DISTILL_ROOT", "/data")
    monkeypatch.setenv("REC_DISTILL_NAME", "demo")
    raw = {
        "root": "${REC_DISTILL_ROOT}/input",
        "items": ["${REC_DISTILL_NAME}", 1],
        "tuple": ("${REC_DISTILL_NAME}",),
        "unchanged": "$NOT_A_PATTERN",
    }

    resolved = config.ConfigResolver().resolve(raw)

    assert resolved.data == {
        "root": "/data/input",
        "items": ["demo", 1],
        "tuple": ("demo",),
        "unchanged": "$NOT_A_PATTERN",
    }


def test_resolver_reports_sorted_unique_missing_environment_names(monkeypatch):
    monkeypatch.delenv("MISSING_A", raising=False)
    monkeypatch.delenv("MISSING_B", raising=False)

    with pytest.raises(ConfigError) as exc_info:
        config.ConfigResolver().resolve(
            {"value": "${MISSING_B}/${MISSING_A}/${MISSING_B}"}
        )

    assert str(exc_info.value) == "缺少环境变量：['MISSING_A', 'MISSING_B']"


def test_assert_fully_resolved_reports_nested_container_path():
    with pytest.raises(ConfigError) as exc_info:
        config.ConfigResolver()._assert_fully_resolved(
            {"items": ["${UNRESOLVED}"]},
            path="config",
        )

    assert str(exc_info.value) == (
        "config.items[0] 仍存在未展开环境变量：'${UNRESOLVED}'"
    )


def test_resolver_resolves_relative_path_and_directory_values(tmp_path):
    source = tmp_path / "recipes" / "recipe.yaml"
    raw = {
        "raw_path": "data/raw",
        "cache_dir": "cache",
        "endpoint_path": "s3://bucket/data",
        "name": "data/raw",
        "nested": [{"item_dir": "items"}],
        "tuple": ({"output_dir": "outputs"},),
    }

    resolved = config.ConfigResolver().resolve(raw, source_path=source)

    assert resolved.data["raw_path"] == str((source.parent / "data/raw").resolve())
    assert resolved.data["cache_dir"] == str((source.parent / "cache").resolve())
    assert resolved.data["endpoint_path"] == "s3://bucket/data"
    assert resolved.data["name"] == "data/raw"
    assert resolved.data["nested"][0]["item_dir"] == str(
        (source.parent / "items").resolve()
    )
    assert resolved.data["tuple"][0]["output_dir"] == str(
        (source.parent / "outputs").resolve()
    )
    assert resolved.source_path == str(source.resolve())


def test_resolver_without_source_path_preserves_relative_paths():
    resolved = config.ConfigResolver().resolve({"raw_path": "data/raw"})

    assert resolved.data["raw_path"] == "data/raw"
    assert resolved.source_path is None


def test_resolver_hash_is_stable_and_sensitive_to_content():
    resolver = config.ConfigResolver()

    first = resolver.resolve({"b": 2, "a": 1})
    second = resolver.resolve({"a": 1, "b": 2})
    changed = resolver.resolve({"a": 1, "b": 3})

    assert len(first.config_sha256) == 64
    assert first.config_sha256 == second.config_sha256
    assert first.config_sha256 != changed.config_sha256


def test_canonical_sha256_wraps_unserializable_values():
    with pytest.raises(ConfigError) as exc_info:
        config._canonical_sha256({"unsupported": object()})

    assert str(exc_info.value) == "配置必须为可序列化的 YAML/JSON 值"


def test_validator_accepts_complete_supported_config():
    assert config.ConfigValidator().validate(make_resolved()) is None


def test_validator_accepts_optional_known_sections():
    data = make_data()
    data.update({"run": None, "evaluation": {}, "export": {}})

    assert config.ConfigValidator().validate(make_resolved(data)) is None


def test_validator_rejects_all_missing_required_sections():
    with pytest.raises(ConfigError) as exc_info:
        config.ConfigValidator().validate(make_resolved({}))

    assert str(exc_info.value) == (
        "缺少配置顶层字段：['backend', 'dataset', 'models', 'signals', 'training']"
    )


def test_validator_rejects_unknown_top_level_sections():
    data = make_data()
    data["unknown"] = {}

    with pytest.raises(ConfigError, match="未知配置顶层字段"):
        config.ConfigValidator().validate(make_resolved(data))


@pytest.mark.parametrize("section", ["dataset", "models", "training", "signals", "backend"])
def test_validator_rejects_non_mapping_required_sections(section):
    data = make_data()
    data[section] = None

    with pytest.raises(ConfigError) as exc_info:
        config.ConfigValidator().validate(make_resolved(data))

    assert str(exc_info.value) == f"{section} 必须是 Mapping"


@pytest.mark.parametrize(
    ("models", "error_type", "expected_message"),
    [
        pytest.param({}, ConfigError, "models.teacher 必须是 Mapping", id="missing-teacher"),
        pytest.param(
            {"teacher": {"model_type": "hstu"}, "students": {}},
            ConfigError,
            "models.students 必须是非空 Mapping",
            id="empty-students",
        ),
        pytest.param(
            {"teacher": {"model_type": "hstu"}, "students": []},
            ConfigError,
            "models.students 必须是非空 Mapping",
            id="students-not-mapping",
        ),
        pytest.param(
            {"teacher": {}, "students": {"s": {"model_type": "hstu"}}},
            ConfigError,
            "models.teacher.model_type 必须是非空字符串",
            id="missing-model-type",
        ),
        pytest.param(
            {"teacher": {"model_type": ""}, "students": {"s": {"model_type": "hstu"}}},
            ConfigError,
            "models.teacher.model_type 必须是非空字符串",
            id="empty-model-type",
        ),
        pytest.param(
            {"teacher": {"model_type": "unknown"}, "students": {"s": {"model_type": "hstu"}}},
            CapabilityError,
            "models.teacher 未知模型 'unknown'；支持：['hstu']",
            id="unknown-teacher",
        ),
        pytest.param(
            {"teacher": {"model_type": "hstu"}, "students": {"bad": {}}},
            ConfigError,
            "models.students.bad.model_type 必须是非空字符串",
            id="invalid-student",
        ),
    ],
)
def test_validator_rejects_invalid_model_definitions(
    models,
    error_type,
    expected_message,
):
    data = make_data()
    data["models"] = models

    with pytest.raises(error_type) as exc_info:
        config.ConfigValidator().validate(make_resolved(data))

    assert str(exc_info.value) == expected_message


def test_validator_rejects_unknown_backend():
    data = make_data()
    data["backend"] = {"name": "tpu"}

    with pytest.raises(CapabilityError) as exc_info:
        config.ConfigValidator().validate(make_resolved(data))

    assert str(exc_info.value) == (
        "未知后端 'tpu'；支持：['cpu', 'gpu', 'npu']"
    )


def test_validator_rejects_unknown_signal_store():
    data = make_data()
    data["signals"] = {"store": "database"}

    with pytest.raises(CapabilityError) as exc_info:
        config.ConfigValidator().validate(make_resolved(data))

    assert str(exc_info.value) == (
        "未知信号存储 'database'；支持：['memory', 'parquet']"
    )


@pytest.mark.parametrize("objectives", [None, {}, [], "label_ce"])
def test_validator_rejects_missing_empty_or_non_list_objectives(objectives):
    data = make_data()
    data["training"]["objectives"] = objectives

    with pytest.raises(ConfigError, match="training.objectives 必须是非空列表"):
        config.ConfigValidator().validate(make_resolved(data))


def test_validator_rejects_non_mapping_objective_item():
    data = make_data()
    data["training"]["objectives"] = ["label_ce"]

    with pytest.raises(ConfigError, match="objectives"):
        config.ConfigValidator().validate(make_resolved(data))


def test_validator_rejects_unknown_objective_name():
    data = make_data()
    data["training"]["objectives"] = [{"name": "unknown", "weight": 1}]

    with pytest.raises(CapabilityError) as exc_info:
        config.ConfigValidator().validate(make_resolved(data))

    assert str(exc_info.value) == (
        "未知损失 'unknown'；支持：['label_bce', 'label_ce', 'listwise_kl']"
    )


@pytest.mark.parametrize("weight", [True, False, "1", None, [1]])
def test_validator_rejects_non_numeric_objective_weight(weight):
    data = make_data()
    data["training"]["objectives"] = [{"name": "label_ce", "weight": weight}]

    with pytest.raises(ConfigError, match="weight 必须是数值"):
        config.ConfigValidator().validate(make_resolved(data))


@pytest.mark.parametrize("weight", [0, -1, 0.5, 2])
def test_validator_accepts_integer_and_float_objective_weights(weight):
    data = make_data()
    data["training"]["objectives"] = [{"name": "label_ce", "weight": weight}]

    assert config.ConfigValidator().validate(make_resolved(data)) is None


def test_validator_supports_explicit_capability_sets():
    validator = config.ConfigValidator(
        known_models={"custom_model"},
        known_backends={"custom_backend"},
        known_stores={"custom_store"},
        known_objectives={"custom_objective"},
    )
    data = make_data()
    data["models"]["teacher"]["model_type"] = "custom_model"
    data["models"]["students"]["student"]["model_type"] = "custom_model"
    data["backend"]["name"] = "custom_backend"
    data["signals"]["store"] = "custom_store"
    data["training"]["objectives"] = [
        {"name": "custom_objective", "weight": 1},
    ]

    assert validator.validate(make_resolved(data)) is None
