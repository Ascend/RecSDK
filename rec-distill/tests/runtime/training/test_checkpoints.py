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

"""rec_distill.runtime.training.checkpoints 的最小粒度参数化单元测试。"""

from __future__ import annotations

import json
from typing import Any
from pathlib import Path
from dataclasses import replace

import torch
import pytest
from torch import nn

from rec_distill.core.errors import ContractError
from rec_distill.core.hashing import compute_file_sha256
from rec_distill.runtime.training.checkpoints import (
    CHECKPOINT_FORMAT_VERSION,
    TeacherCheckpoint,
    TeacherCheckpointStore,
    _to_cpu,
)


def make_checkpoint_info(**overrides: Any) -> TeacherCheckpoint:
    payload = {
        "path": "best.pt",
        "sha256": "a" * 64,
        "kind": "best",
        "teacher_version": "teacher-v1",
        "epoch": 1,
        "global_step": 4,
        "validation_loss": 0.5,
        "train_start": 0,
        "train_end": 5,
        "label_cutoff": 8,
        "code_version": "code-v1",
        "config_sha256": "b" * 64,
        "full_item_pool_sha256": "c" * 64,
    }
    payload.update(overrides)
    return TeacherCheckpoint(**payload)


def make_store(tmp_path: Path, **overrides: Any) -> TeacherCheckpointStore:
    kwargs = {
        "teacher_version": "teacher-v1",
        "train_start": 0,
        "train_end": 5,
        "label_cutoff": 8,
        "code_version": "code-v1",
        "config_sha256": "b" * 64,
        "full_item_pool_sha256": "c" * 64,
    }
    kwargs.update(overrides)
    return TeacherCheckpointStore(tmp_path / "ckpt", **kwargs)


def make_model_and_optimizer() -> tuple[nn.Module, torch.optim.Optimizer]:
    model = nn.Linear(2, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    return model, optimizer


def save_training(store: TeacherCheckpointStore, kind: str = "best", **overrides: Any):
    model, optimizer = make_model_and_optimizer()
    kwargs = {
        "model": model,
        "optimizer": optimizer,
        "model_config": {"structure": "toy"},
        "training_config": {"epochs": 1},
        "epoch": 0,
        "global_step": 3,
        "validation_loss": 1.25,
    }
    kwargs.update(overrides)
    return store.save_training(kind, **kwargs)


def test_teacher_checkpoint_accepts_valid_payload() -> None:
    info = make_checkpoint_info(validation_loss=None)

    assert info.kind == "best"
    assert info.epoch == 1
    assert info.global_step == 4
    assert info.validation_loss is None


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"path": "  "}, "TeacherCheckpoint.path 不能为空"),
        ({"teacher_version": ""}, "TeacherCheckpoint.teacher_version 不能为空"),
        ({"code_version": ""}, "TeacherCheckpoint.code_version 不能为空"),
        ({"kind": "other"}, "未知教师 checkpoint 类型"),
        ({"epoch": -1}, "epoch/global_step 不能为负数"),
        ({"global_step": -1}, "epoch/global_step 不能为负数"),
        ({"validation_loss": float("nan")}, "validation_loss 必须是有限数或 None"),
        ({"validation_loss": float("inf")}, "validation_loss 必须是有限数或 None"),
        ({"sha256": "a" * 63}, "sha256 必须是 64 位小写 SHA256"),
        ({"sha256": "A" * 64}, "sha256 必须是 64 位小写 SHA256"),
        ({"config_sha256": "g" * 64}, "config_sha256 必须是 64 位小写 SHA256"),
        ({"full_item_pool_sha256": "C" * 64}, "full_item_pool_sha256 必须是 64 位小写 SHA256"),
    ],
)
def test_teacher_checkpoint_rejects_invalid_payload(overrides: dict, match: str) -> None:
    with pytest.raises(ContractError, match=match):
        make_checkpoint_info(**overrides)


@pytest.mark.parametrize("kind", ["last", "best", "frozen"])
def test_store_path_for_returns_kind_file(tmp_path: Path, kind: str) -> None:
    store = make_store(tmp_path)

    assert store.path_for(kind) == store.checkpoint_dir / f"{kind}.pt"


def test_store_path_for_rejects_unknown_kind(tmp_path: Path) -> None:
    store = make_store(tmp_path)

    with pytest.raises(ContractError, match="未知教师 checkpoint 类型"):
        store.path_for("other")


@pytest.mark.parametrize("kind", ["last", "best"])
def test_save_training_roundtrip(tmp_path: Path, kind: str) -> None:
    store = make_store(tmp_path)

    info = save_training(store, kind)

    path = store.path_for(kind)
    assert path.is_file()
    assert store.exists(kind) is True
    assert info.path == str(path)
    assert info.sha256 == compute_file_sha256(path)
    assert info.kind == kind
    assert info.epoch == 0
    assert info.global_step == 3
    assert info.validation_loss == 1.25
    assert store.read_info(kind) == info

    payload = store.load_payload(info)
    assert payload["format_version"] == CHECKPOINT_FORMAT_VERSION
    assert payload["kind"] == kind
    assert payload["model_config"] == {"structure": "toy"}
    assert payload["training_config"] == {"epochs": 1}
    assert payload["teacher_version"] == "teacher-v1"
    assert set(payload["model_state_dict"]) == {"weight", "bias"}
    assert "optimizer_state_dict" in payload


def test_save_training_rejects_frozen_kind(tmp_path: Path) -> None:
    store = make_store(tmp_path)

    with pytest.raises(ContractError, match="仅支持 last 或 best"):
        save_training(store, "frozen")


def test_save_training_can_overwrite_mutable_checkpoint(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    save_training(store, "last", epoch=0)

    info = save_training(store, "last", epoch=7)

    assert store.read_info("last").epoch == 7
    assert info.epoch == 7


def test_save_frozen_is_immutable(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    source = save_training(store, "best")
    model, _ = make_model_and_optimizer()

    frozen = store.save_frozen(
        model=model,
        model_config={"structure": "toy"},
        source=source,
    )

    assert frozen.kind == "frozen"
    assert frozen.epoch == source.epoch
    assert frozen.global_step == source.global_step
    assert frozen.validation_loss == source.validation_loss
    payload = store.load_payload(frozen)
    assert payload["source_checkpoint_sha256"] == source.sha256

    with pytest.raises(FileExistsError, match="不可覆盖"):
        store.save_frozen(
            model=model,
            model_config={"structure": "toy"},
            source=source,
        )


def test_load_payload_requires_existing_file(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    info = make_checkpoint_info(path=str(tmp_path / "missing.pt"))

    with pytest.raises(FileNotFoundError, match="教师 checkpoint 不存在"):
        store.load_payload(info)


def test_load_payload_rejects_sha_mismatch(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    info = save_training(store, "best")
    with Path(info.path).open("ab") as handle:
        handle.write(b"tampered")

    with pytest.raises(ContractError, match="SHA256 不一致"):
        store.load_payload(info)


def test_load_payload_rejects_kind_mismatch(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    info = save_training(store, "best")

    with pytest.raises(ContractError, match="类型与 manifest 不一致"):
        store.load_payload(replace(info, kind="last"))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"teacher_version": "other"}, "teacher_version 不匹配"),
        ({"train_end": 6}, "train_end 不匹配"),
        ({"config_sha256": "d" * 64}, "config_sha256 不匹配"),
    ],
)
def test_load_payload_rejects_identity_mismatch(
    tmp_path: Path,
    overrides: dict,
    match: str,
) -> None:
    store = make_store(tmp_path)
    info = save_training(store, "best")
    other_store = make_store(tmp_path, **overrides)

    with pytest.raises(ContractError, match=match):
        other_store.load_payload(info)


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ([1, 2, 3], "顶层必须是 dict"),
        ({"format_version": "other"}, "format_version 不受支持"),
    ],
)
def test_load_payload_rejects_invalid_payload_file(
    tmp_path: Path,
    payload: Any,
    match: str,
) -> None:
    store = make_store(tmp_path)
    path = store.path_for("best")
    torch.save(payload, path)
    info = make_checkpoint_info(
        path=str(path),
        sha256=compute_file_sha256(path),
        kind="best",
    )

    with pytest.raises(ContractError, match=match):
        store.load_payload(info)


def test_read_info_rejects_non_object_manifest(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    save_training(store, "best")
    manifest = store.path_for("best").with_name("best.pt.json")
    manifest.write_text(json.dumps(["bad"]), encoding="utf-8")

    with pytest.raises(ContractError, match="manifest 必须是 JSON object"):
        store.read_info("best")


def test_to_cpu_detaches_nested_tensors() -> None:
    tensor = torch.tensor([1.0], requires_grad=True)
    value = {
        "tensor": tensor,
        "items": [tensor],
        "pair": (tensor, 1),
        "name": "keep",
    }

    moved = _to_cpu(value)

    assert moved["tensor"].requires_grad is False
    assert moved["tensor"].device.type == "cpu"
    assert moved["items"][0].item() == 1.0
    assert isinstance(moved["pair"], tuple)
    assert moved["pair"][1] == 1
    assert moved["name"] == "keep"
    assert _to_cpu(3) == 3
