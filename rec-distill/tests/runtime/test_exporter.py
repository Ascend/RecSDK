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

"""rec_distill.runtime.exporter 的最小粒度参数化单元测试。"""

import json
from dataclasses import replace

import torch
import pytest
from torch import nn

from rec_distill.core import types
from rec_distill.runtime import exporter
from rec_distill.core.errors import ConfigError, ContractError
from rec_distill.models.adapters.hstu.adapter import HSTUAdapter
from rec_distill.core.hashing import compute_file_sha256, sha256_bytes


class ToyStudentAdapter(HSTUAdapter):
    """具有确定前向和单个权重参数的学生适配器。"""

    def __init__(self, config, output_offset: float = 0.0) -> None:
        super().__init__(encoder=object(), config=config)
        self.weight = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
        self.output_offset = output_offset

    def forward(self, history, candidate_ids):
        logits = candidate_ids.float() * self.weight + self.output_offset
        return types.ModelOutput(
            candidate_logits=logits,
            history_vector=history.item_ids.float(),
            extras={"candidate_sum": candidate_ids.float().sum(dim=1)},
        )


class ExtraStudentAdapter(ToyStudentAdapter):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.extra = nn.Parameter(torch.tensor([0.0]))


def export_toy_student(tmp_path, hstu_config_factory, **config_overrides):
    model = ToyStudentAdapter(hstu_config_factory(**config_overrides))
    info = exporter.StudentExporter(model=model).export(
        tmp_path / "student-export",
        metadata={"source": "test"},
    )
    return model, info


@pytest.mark.parametrize(
    "value",
    [{"b": 1, "a": 2}, [1, "two", None], {"finite": 1.5}],
)
def test_canonical_json_returns_sorted_utf8_json(value):
    encoded = exporter._canonical_json(value)

    assert isinstance(encoded, bytes)
    assert json.loads(encoded.decode("utf-8")) == value
    assert b"\n" not in encoded


@pytest.mark.parametrize("value", [{"set": {1, 2}}, {"nan": float("nan")}, object()])
def test_canonical_json_wraps_invalid_json_as_config_error(value):
    with pytest.raises(ConfigError, match="合法 JSON") as error:
        exporter._canonical_json(value)

    assert error.value.__cause__ is not None


@pytest.mark.parametrize("initial_value", [1.0, 2.5])
def test_cpu_state_dict_detaches_and_clones_model_tensors(hstu_adapter_factory, initial_value):
    model = hstu_adapter_factory()
    with torch.no_grad():
        model.weight.fill_(initial_value)

    state_dict = exporter._cpu_state_dict(model)
    with torch.no_grad():
        model.weight.fill_(99.0)

    assert set(state_dict) == {"weight"}
    assert state_dict["weight"].device.type == "cpu"
    assert state_dict["weight"].requires_grad is False
    assert state_dict["weight"].item() == pytest.approx(initial_value)
    assert state_dict["weight"].data_ptr() != model.weight.data_ptr()


@pytest.mark.parametrize("invalid_model", [None, object(), nn.Module()])
def test_student_exporter_rejects_non_hstu_adapter(invalid_model):
    with pytest.raises(ConfigError, match="role=student"):
        exporter.StudentExporter(model=invalid_model)


@pytest.mark.parametrize("role", ["teacher"])
def test_student_exporter_rejects_non_student_role(hstu_adapter_factory, role):
    with pytest.raises(ConfigError, match="role=student"):
        exporter.StudentExporter(model=hstu_adapter_factory(role=role))


@pytest.mark.parametrize("metadata", [None, {}, {"run": 7, "标签": "学生"}])
def test_student_exporter_writes_complete_immutable_package(
    tmp_path,
    hstu_config_factory,
    metadata,
):
    model = ToyStudentAdapter(hstu_config_factory())
    with torch.no_grad():
        model.weight.fill_(2.0)
    output = tmp_path / "exports" / "student"

    info = exporter.StudentExporter(model=model).export(
        output,
        metadata=metadata,
    )

    assert info.export_dir == str(output.resolve())
    assert info.manifest_path == str(output.resolve() / "manifest.json")
    assert info.weights_path == str(output.resolve() / "student.pt")
    assert len(info.model_config_sha256) == 64
    assert info.weights_sha256 == compute_file_sha256(info.weights_path)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest) == exporter._MANIFEST_FIELDS
    assert manifest["format_version"] == exporter.STUDENT_EXPORT_FORMAT_VERSION
    assert manifest["model_type"] == "hstu"
    assert manifest["weights_file"] == "student.pt"
    assert manifest["model_config"]["role"] == "student"
    assert manifest["model_config_sha256"] == info.model_config_sha256
    assert manifest["weights_sha256"] == info.weights_sha256
    assert manifest["metadata"] == (metadata or {})
    state_dict = torch.load(
        info.weights_path,
        map_location="cpu",
        weights_only=True,
    )
    assert set(state_dict) == {"weight"}
    assert state_dict["weight"].item() == pytest.approx(2.0)


@pytest.mark.parametrize("existing_kind", ["file", "directory"])
def test_student_exporter_refuses_existing_output(
    tmp_path,
    hstu_config_factory,
    existing_kind,
):
    output = tmp_path / "student-export"
    if existing_kind == "file":
        output.write_text("keep", encoding="utf-8")
    else:
        output.mkdir()
    model = ToyStudentAdapter(hstu_config_factory())

    with pytest.raises(FileExistsError, match="不可覆盖"):
        exporter.StudentExporter(model=model).export(output)

    if existing_kind == "file":
        assert output.read_text(encoding="utf-8") == "keep"
    else:
        assert output.is_dir()
        assert list(output.iterdir()) == []


@pytest.mark.parametrize(
    "metadata",
    [{"set": {1, 2}}, {"nan": float("nan")}, {"object": object()}],
)
def test_student_exporter_rejects_invalid_metadata_before_creating_output(
    tmp_path,
    hstu_config_factory,
    metadata,
):
    output = tmp_path / "student-export"
    model = ToyStudentAdapter(hstu_config_factory())

    with pytest.raises(ConfigError, match="合法 JSON"):
        exporter.StudentExporter(model=model).export(output, metadata=metadata)

    assert not output.exists()
    assert list(tmp_path.glob(".student-export.*")) == []


@pytest.mark.parametrize("weight", [0.5, 2.0])
def test_load_student_export_constructs_independent_eval_model(
    tmp_path,
    hstu_config_factory,
    weight,
):
    model = ToyStudentAdapter(hstu_config_factory())
    with torch.no_grad():
        model.weight.fill_(weight)
    info = exporter.StudentExporter(model=model).export(
        tmp_path / f"student-{weight}",
        metadata={},
    )

    loaded = exporter.load_student_export(
        info.export_dir,
        model_builder=lambda config: ToyStudentAdapter(config),
    )

    assert isinstance(loaded, HSTUAdapter)
    assert loaded is not model
    assert loaded.config == model.config
    assert loaded.training is False
    assert loaded.weight.item() == pytest.approx(weight)


@pytest.mark.parametrize("builder_kind", ["module", "teacher"])
def test_load_student_export_rejects_invalid_model_builder(
    tmp_path,
    hstu_config_factory,
    builder_kind,
):
    _, info = export_toy_student(tmp_path, hstu_config_factory)
    if builder_kind == "module":
        builder = lambda config: nn.Module()
    else:
        builder = lambda config: ToyStudentAdapter(replace(config, role="teacher"))

    with pytest.raises(ContractError, match="model_builder"):
        exporter.load_student_export(info.export_dir, model_builder=builder)


@pytest.mark.parametrize("extra_weight", [0.0, 1.0])
def test_load_student_export_wraps_strict_state_dict_mismatch(
    tmp_path,
    hstu_config_factory,
    extra_weight,
):
    _, info = export_toy_student(tmp_path, hstu_config_factory)

    def builder(config):
        model = ExtraStudentAdapter(config)
        with torch.no_grad():
            model.extra.fill_(extra_weight)
        return model

    with pytest.raises(ContractError, match="权重与模型结构不一致"):
        exporter.load_student_export(info.export_dir, model_builder=builder)


@pytest.mark.parametrize(
    ("mutation", "expected_message"),
    [
        pytest.param("invalid-json", "无法读取学生导出 manifest", id="invalid-json"),
        pytest.param("not-dict", "manifest 字段", id="not-dict"),
        pytest.param("missing-field", "manifest 字段", id="missing-field"),
        pytest.param("unknown-field", "manifest 字段", id="unknown-field"),
        pytest.param("format-version", "format_version", id="format-version"),
        pytest.param("model-type", "必须包含 HSTU", id="model-type"),
        pytest.param("weights-file", "必须包含 HSTU", id="weights-file"),
        pytest.param("config-not-mapping", "model_config 必须是 Mapping", id="config-type"),
        pytest.param("config-sha", "model_config_sha256 校验失败", id="config-sha"),
        pytest.param("weights-sha-format", "weights_sha256 非法", id="weights-sha-format"),
        pytest.param("weights-sha-mismatch", "权重 SHA256 校验失败", id="weights-sha-mismatch"),
    ],
)
def test_read_package_rejects_invalid_manifest_contracts(
    tmp_path,
    hstu_config_factory,
    mutation,
    expected_message,
):
    _, info = export_toy_student(tmp_path, hstu_config_factory)
    manifest_path = tmp_path / "student-export" / "manifest.json"
    weights_path = tmp_path / "student-export" / "student.pt"
    if mutation == "invalid-json":
        manifest_path.write_text("{", encoding="utf-8")
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if mutation == "not-dict":
            manifest = []
        elif mutation == "missing-field":
            del manifest["metadata"]
        elif mutation == "unknown-field":
            manifest["unknown"] = True
        elif mutation == "format-version":
            manifest["format_version"] = "student_export_v2"
        elif mutation == "model-type":
            manifest["model_type"] = "other"
        elif mutation == "weights-file":
            manifest["weights_file"] = "other.pt"
        elif mutation == "config-not-mapping":
            manifest["model_config"] = []
        elif mutation == "config-sha":
            manifest["model_config_sha256"] = "0" * 64
        elif mutation == "weights-sha-format":
            manifest["weights_sha256"] = "invalid"
        elif mutation == "weights-sha-mismatch":
            manifest["weights_sha256"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ContractError, match=expected_message):
        exporter.load_student_export(info.export_dir)


@pytest.mark.parametrize("config_mutation", ["empty", "teacher-role", "unknown-field"])
def test_read_package_rejects_invalid_model_config_after_hash_validation(
    tmp_path,
    hstu_config_factory,
    config_mutation,
):
    model, info = export_toy_student(tmp_path, hstu_config_factory)
    manifest_path = tmp_path / "student-export" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if config_mutation == "empty":
        model_config = {}
        expected_message = "模型结构非法"
    elif config_mutation == "teacher-role":
        model_config = dict(manifest["model_config"])
        model_config["role"] = "teacher"
        expected_message = "role 必须是 student"
    else:
        model_config = dict(manifest["model_config"])
        model_config["unknown"] = 1
        expected_message = "模型结构非法"
    manifest["model_config"] = model_config
    manifest["model_config_sha256"] = sha256_bytes(
        exporter._canonical_json(model_config)
    )
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ContractError, match=expected_message):
        exporter.load_student_export(info.export_dir)


@pytest.mark.parametrize("payload_kind", ["list", "non-tensor-value", "non-string-key"])
def test_read_package_rejects_invalid_state_dict_payload(
    tmp_path,
    hstu_config_factory,
    payload_kind,
):
    _, info = export_toy_student(tmp_path, hstu_config_factory)
    weights_path = tmp_path / "student-export" / "student.pt"
    if payload_kind == "list":
        payload = []
    elif payload_kind == "non-tensor-value":
        payload = {"weight": [1.0]}
    else:
        payload = {1: torch.tensor([1.0])}
    torch.save(payload, weights_path)
    manifest_path = tmp_path / "student-export" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["weights_sha256"] = compute_file_sha256(weights_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ContractError, match="dict"):
        exporter.load_student_export(info.export_dir)


@pytest.mark.parametrize("invalid_backend", [None, object()])
def test_export_validator_rejects_non_backend(invalid_backend):
    with pytest.raises(ConfigError, match="backend 必须是 Backend"):
        exporter.ExportValidator(backend=invalid_backend)


@pytest.mark.parametrize("reference_kind", ["none", "module", "teacher"])
def test_validate_isolated_rejects_invalid_reference_model(
    backend,
    history_factory,
    hstu_config_factory,
    tmp_path,
    reference_kind,
):
    if reference_kind == "none":
        reference_model = None
    elif reference_kind == "module":
        reference_model = nn.Module()
    else:
        reference_model = ToyStudentAdapter(hstu_config_factory(role="teacher"))
    validator = exporter.ExportValidator(backend=backend)

    with pytest.raises(ConfigError, match="reference_model"):
        validator.validate_isolated(
            export_dir=tmp_path / "missing",
            reference_model=reference_model,
            history=history_factory(item_ids=((1, 2),)),
            candidate_ids=torch.tensor([[10, 20]]),
        )


@pytest.mark.parametrize("invalid_field", ["history", "candidate_ids"])
def test_validate_isolated_rejects_invalid_input_types(
    backend,
    history_factory,
    hstu_config_factory,
    tmp_path,
    invalid_field,
):
    inputs = {
        "history": history_factory(item_ids=((1, 2),)),
        "candidate_ids": torch.tensor([[10, 20]]),
    }
    inputs[invalid_field] = None
    validator = exporter.ExportValidator(backend=backend)

    with pytest.raises(ContractError, match="验证输入"):
        validator.validate_isolated(
            export_dir=tmp_path / "missing",
            reference_model=ToyStudentAdapter(hstu_config_factory()),
            **inputs,
        )


@pytest.mark.parametrize("field", ["rtol", "atol"])
@pytest.mark.parametrize("value", [True, -1.0, float("nan"), float("inf"), "0.1", None])
def test_validate_isolated_rejects_invalid_tolerances(
    backend,
    history_factory,
    hstu_config_factory,
    tmp_path,
    field,
    value,
):
    validator = exporter.ExportValidator(backend=backend)

    with pytest.raises(ConfigError, match=field):
        validator.validate_isolated(
            export_dir=tmp_path / "missing",
            reference_model=ToyStudentAdapter(hstu_config_factory()),
            history=history_factory(item_ids=((1, 2),)),
            candidate_ids=torch.tensor([[10, 20]]),
            **{field: value},
        )


@pytest.mark.parametrize("initial_training", [True, False])
def test_validate_isolated_loads_and_compares_all_outputs(
    backend,
    history_factory,
    tmp_path,
    hstu_config_factory,
    initial_training,
):
    reference, info = export_toy_student(tmp_path, hstu_config_factory)
    reference.train(initial_training)
    validator = exporter.ExportValidator(
        backend=backend,
        model_builder=lambda config: ToyStudentAdapter(config),
    )

    result = validator.validate_isolated(
        export_dir=info.export_dir,
        reference_model=reference,
        history=history_factory(item_ids=((1, 2),)),
        candidate_ids=torch.tensor([[10, 20]]),
    )

    assert isinstance(result, exporter.StudentExportValidationResult)
    assert result.export_dir == info.export_dir
    assert result.passed is True
    assert result.message == "学生独立加载与输出一致性校验通过"
    assert result.logits_shape == (1, 2)
    assert result.max_abs_diff == pytest.approx(0.0)
    assert result.compared_outputs == (
        "candidate_logits",
        "history_vector",
        "extras.candidate_sum",
    )
    assert reference.training is initial_training


@pytest.mark.parametrize("changed_field", ["max_sequence_len", "embedding_dim"])
def test_validate_isolated_returns_failed_result_for_config_mismatch(
    backend,
    history_factory,
    tmp_path,
    hstu_config_factory,
    changed_field,
):
    reference, info = export_toy_student(tmp_path, hstu_config_factory)
    changed_config = replace(reference.config, **{changed_field: getattr(reference.config, changed_field) + 1})
    reference = ToyStudentAdapter(changed_config)
    validator = exporter.ExportValidator(
        backend=backend,
        model_builder=lambda config: ToyStudentAdapter(config),
    )

    result = validator.validate_isolated(
        export_dir=info.export_dir,
        reference_model=reference,
        history=history_factory(item_ids=((1, 2),)),
        candidate_ids=torch.tensor([[10, 20]]),
    )

    assert result.passed is False
    assert "HSTUConfig 不一致" in result.message
    assert result.logits_shape == ()
    assert result.max_abs_diff is None
    assert result.compared_outputs == ()


@pytest.mark.parametrize("output_offset", [0.1, 2.0])
def test_validate_isolated_returns_failed_result_for_output_mismatch(
    backend,
    history_factory,
    tmp_path,
    hstu_config_factory,
    output_offset,
):
    reference, info = export_toy_student(tmp_path, hstu_config_factory)
    reference.train()
    validator = exporter.ExportValidator(
        backend=backend,
        model_builder=lambda config: ToyStudentAdapter(config, output_offset),
    )

    result = validator.validate_isolated(
        export_dir=info.export_dir,
        reference_model=reference,
        history=history_factory(item_ids=((1, 2),)),
        candidate_ids=torch.tensor([[10, 20]]),
    )

    assert result.passed is False
    assert "输出与原模型不一致" in result.message
    assert result.max_abs_diff is None
    assert result.compared_outputs == ()
    assert reference.training is True


@pytest.mark.parametrize("export_directory", ["missing", "nested/missing"])
def test_validate_isolated_converts_load_contract_error_to_result(
    backend,
    history_factory,
    tmp_path,
    hstu_config_factory,
    export_directory,
):
    validator = exporter.ExportValidator(backend=backend)

    result = validator.validate_isolated(
        export_dir=tmp_path / export_directory,
        reference_model=ToyStudentAdapter(hstu_config_factory()),
        history=history_factory(item_ids=((1, 2),)),
        candidate_ids=torch.tensor([[10, 20]]),
    )

    assert result.passed is False
    assert "无法读取学生导出 manifest" in result.message
    assert result.export_dir == str((tmp_path / export_directory).resolve())


def make_model_output(logits, history_vector=None, extras=None):
    return types.ModelOutput(
        candidate_logits=torch.tensor(logits, dtype=torch.float32),
        history_vector=history_vector,
        extras=extras or {},
    )


@pytest.mark.parametrize(
    ("history_vector", "extras", "expected_outputs"),
    [
        pytest.param(None, None, ("candidate_logits",), id="logits-only"),
        pytest.param(
            torch.tensor([[1.0, 2.0]]),
            None,
            ("candidate_logits", "history_vector"),
            id="history",
        ),
        pytest.param(
            None,
            {"extra": torch.tensor([1.0])},
            ("candidate_logits", "extras.extra"),
            id="extras",
        ),
        pytest.param(
            torch.tensor([[1.0, 2.0]]),
            {"extra": torch.tensor([1.0])},
            ("candidate_logits", "history_vector", "extras.extra"),
            id="all-outputs",
        ),
    ],
)
def test_assert_outputs_close_returns_compared_output_names(
    history_vector,
    extras,
    expected_outputs,
):
    expected = make_model_output([[1.0, 2.0]], history_vector, extras)
    actual = make_model_output([[1.0, 2.0]], history_vector, extras)

    compared = exporter._assert_outputs_close(
        expected,
        actual,
        rtol=1e-5,
        atol=1e-6,
    )

    assert compared == expected_outputs


@pytest.mark.parametrize("invalid_side", ["expected", "actual"])
def test_assert_outputs_close_rejects_non_model_output(invalid_side):
    valid = make_model_output([[1.0, 2.0]])
    inputs = {"expected": valid, "actual": valid}
    inputs[invalid_side] = object()

    with pytest.raises(ContractError, match="必须返回 ModelOutput"):
        exporter._assert_outputs_close(**inputs, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    ("mismatch", "expected_message"),
    [
        pytest.param("logits", "输出与原模型不一致", id="logits"),
        pytest.param("history-existence", "user_vector 存在性不一致", id="history-existence"),
        pytest.param("history-values", "输出与原模型不一致", id="history-values"),
        pytest.param("extras-keys", "extras 键不一致", id="extras-keys"),
        pytest.param("extras-values", "输出与原模型不一致", id="extras-values"),
    ],
)
def test_assert_outputs_close_rejects_each_output_mismatch(mismatch, expected_message):
    expected = make_model_output(
        [[1.0, 2.0]],
        torch.tensor([[1.0, 2.0]]),
        {"extra": torch.tensor([1.0])},
    )
    actual = make_model_output(
        [[1.0, 2.0]],
        torch.tensor([[1.0, 2.0]]),
        {"extra": torch.tensor([1.0])},
    )
    if mismatch == "logits":
        actual.candidate_logits[0, 0] = 9.0
    elif mismatch == "history-existence":
        actual.history_vector = None
    elif mismatch == "history-values":
        actual.history_vector[0, 0] = 9.0
    elif mismatch == "extras-keys":
        actual.extras = {"other": torch.tensor([1.0])}
    else:
        actual.extras["extra"][0] = 9.0

    with pytest.raises(ContractError, match=expected_message):
        exporter._assert_outputs_close(
            expected,
            actual,
            rtol=0.0,
            atol=0.0,
        )
