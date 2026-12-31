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

"""rec_distill.runtime.training.teacher 的最小粒度参数化单元测试。"""

from __future__ import annotations

from typing import Any
from pathlib import Path
from dataclasses import asdict
from unittest.mock import Mock

import torch
import pytest
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader

from rec_distill.core import types
from rec_distill.core.errors import ConfigError, ContractError
from rec_distill.models.adapters.hstu.adapter import HSTUAdapter
from rec_distill.runtime.training.teacher import (
    TeacherRunner,
    TeacherTrainConfig,
)
from rec_distill.runtime.training.checkpoints import TeacherCheckpoint


class ToyOfficialHstu(nn.Module):
    """仅含单个参数的教师官方模块替身。"""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))


class FixedTeacherObjective:
    """返回与模型参数相关的固定系数损失。"""

    def __init__(self, loss_scale: float = 2.0, valid_count: int = 2) -> None:
        self._loss_scale = loss_scale
        self._valid_count = valid_count

    def compute(self, model, batch):
        return types.LossResult(
            loss_sum=model.weight.sum() * self._loss_scale,
            valid_count=self._valid_count,
        )


class BatchDataset:
    def __init__(self, batches: list) -> None:
        self._batches = list(batches)

    def __len__(self) -> int:
        return len(self._batches)

    def __getitem__(self, index: int):
        return self._batches[index]


def make_loader(batches: list) -> DataLoader:
    return DataLoader(
        BatchDataset(batches),
        batch_size=1,
        collate_fn=lambda items: items[0],
    )


def make_sequence_batch() -> types.UserSequenceBatch:
    return types.UserSequenceBatch(
        user_ids=("user-1",),
        item_ids=torch.tensor([[1, 2, 3]], dtype=torch.int64),
        event_times=torch.tensor([[10, 20, 30]], dtype=torch.int64),
        padding_mask=torch.zeros((1, 3), dtype=torch.bool),
        labels=torch.zeros((1, 3), dtype=torch.float32),
        target_mask=torch.tensor([[False, True, True]]),
    )


def make_train_config(tmp_path: Path, **overrides: Any) -> TeacherTrainConfig:
    kwargs = {
        "teacher_version": "teacher-v1",
        "checkpoint_dir": str(tmp_path / "ckpt"),
        "code_version": "code-v1",
        "config_sha256": "b" * 64,
        "full_item_pool_sha256": "c" * 64,
        "train_start": 0,
        "train_end": 5,
        "label_cutoff": 8,
        "epochs": 1,
        "learning_rate": 0.1,
    }
    kwargs.update(overrides)
    return TeacherTrainConfig(**kwargs)


def make_runner(hstu_config_factory, backend, tmp_path: Path, **overrides: Any):
    kwargs = {
        "model": HSTUAdapter(
            encoder=ToyOfficialHstu(),
            config=hstu_config_factory(role="teacher"),
        ),
        "objective": FixedTeacherObjective(),
        "backend": backend,
        "config": make_train_config(tmp_path),
    }
    kwargs.update(overrides)
    return TeacherRunner(**kwargs)


def make_checkpoint_info(**overrides: Any) -> TeacherCheckpoint:
    payload = {
        "path": "best.pt",
        "sha256": "a" * 64,
        "kind": "best",
        "teacher_version": "teacher-v1",
        "epoch": 0,
        "global_step": 1,
        "validation_loss": 1.0,
        "train_start": 0,
        "train_end": 5,
        "label_cutoff": 8,
        "code_version": "code-v1",
        "config_sha256": "b" * 64,
        "full_item_pool_sha256": "c" * 64,
    }
    payload.update(overrides)
    return TeacherCheckpoint(**payload)


def test_teacher_train_config_defaults(tmp_path: Path) -> None:
    config = make_train_config(tmp_path)

    assert config.adam_betas == (0.9, 0.999)
    assert config.adam_eps == 1e-8
    assert config.weight_decay == 0.0
    assert config.grad_clip_norm is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"teacher_version": ""},
        {"checkpoint_dir": "  "},
        {"config_sha256": ""},
        {"epochs": 0},
        {"epochs": True},
        {"learning_rate": 0.0},
        {"adam_eps": -1e-8},
        {"adam_betas": (0.9,)},
        {"adam_betas": (0.9, 1.0)},
        {"adam_betas": (0.9, False)},
        {"weight_decay": -0.5},
        {"grad_clip_norm": 0.0},
        {"train_start": -1},
        {"train_start": 3, "train_end": 2},
        {"train_end": 9},
    ],
)
def test_teacher_train_config_rejects_invalid_values(
    tmp_path: Path,
    overrides: dict,
) -> None:
    with pytest.raises(ConfigError):
        make_train_config(tmp_path, **overrides)


def test_runner_requires_teacher_role(hstu_config_factory, backend, tmp_path) -> None:
    with pytest.raises(ConfigError, match="role=teacher"):
        make_runner(
            hstu_config_factory,
            backend,
            tmp_path,
            model=HSTUAdapter(
                encoder=ToyOfficialHstu(),
                config=hstu_config_factory(role="student"),
            ),
        )


@pytest.mark.parametrize(
    ("result", "match"),
    [
        (object(), "必须返回 LossResult"),
        (
            types.LossResult(loss_sum=torch.tensor(float("inf")), valid_count=1),
            "教师 loss_sum 包含 NaN 或 Inf",
        ),
        (
            types.LossResult(
                loss_sum=torch.tensor(1.0),
                valid_count=torch.tensor(-2.0),
            ),
            "教师 valid_count 必须是有限非负数",
        ),
        (
            types.LossResult(
                loss_sum=torch.tensor(1.0),
                valid_count=torch.tensor(0.5),
            ),
            "教师 valid_count 必须是非负整数",
        ),
    ],
)
def test_check_result_rejects_invalid_loss(
    hstu_config_factory,
    backend,
    tmp_path,
    result: Any,
    match: str,
) -> None:
    runner = make_runner(hstu_config_factory, backend, tmp_path)

    with pytest.raises(ContractError, match=match):
        runner._check_result(result)


def test_check_result_returns_loss_and_count(
    hstu_config_factory,
    backend,
    tmp_path,
) -> None:
    runner = make_runner(hstu_config_factory, backend, tmp_path)
    result = types.LossResult(loss_sum=torch.tensor(4.0), valid_count=2)

    loss_sum, valid_count = runner._check_result(result)

    assert loss_sum.item() == 4.0
    assert valid_count.dtype == torch.float64
    assert valid_count.item() == 2.0


def test_check_loader_rejects_non_data_loader(
    hstu_config_factory,
    backend,
    tmp_path,
) -> None:
    runner = make_runner(hstu_config_factory, backend, tmp_path)

    with pytest.raises(ContractError, match="必须是 torch.utils.data.DataLoader"):
        runner._check_loader([make_sequence_batch()], name="train_loader")


def test_check_loader_requires_distributed_sampler(
    hstu_config_factory,
    backend,
    tmp_path,
) -> None:
    runner = make_runner(hstu_config_factory, backend, tmp_path)
    backend._world_size = 2

    with pytest.raises(ConfigError, match="DistributedSampler"):
        runner._check_loader(make_loader([make_sequence_batch()]), name="train_loader")


def test_set_epoch_invokes_sampler_hook(hstu_config_factory, backend, tmp_path) -> None:
    runner = make_runner(hstu_config_factory, backend, tmp_path)

    class Sampler:
        def __init__(self) -> None:
            self.epochs = []

        def set_epoch(self, epoch: int) -> None:
            self.epochs.append(epoch)

    class Loader:
        def __init__(self) -> None:
            self.sampler = Sampler()

    loader = Loader()
    runner._set_epoch(loader, 3)

    assert loader.sampler.epochs == [3]


def test_set_epoch_ignores_sampler_without_hook(
    hstu_config_factory,
    backend,
    tmp_path,
) -> None:
    runner = make_runner(hstu_config_factory, backend, tmp_path)

    class Loader:
        def __init__(self) -> None:
            self.sampler = object()

    # 采样器没有 set_epoch 时应静默跳过，不抛异常。
    runner._set_epoch(Loader(), 1)


def test_train_saves_best_and_last_checkpoints(
    hstu_config_factory,
    backend,
    tmp_path,
) -> None:
    runner = make_runner(hstu_config_factory, backend, tmp_path)
    # 冻结参数更新，使训练与验证损失均保持可精确预测的 1.0。
    for group in runner.optimizer.param_groups:
        group["lr"] = 0.0
    train_loader = make_loader([make_sequence_batch()])
    validation_loader = make_loader([make_sequence_batch()])

    result = runner.train(
        train_loader=train_loader,
        validation_loader=validation_loader,
    )

    assert len(result.history) == 1
    metrics = result.history[0]
    assert metrics.epoch == 0
    assert metrics.global_step == 1
    # loss_sum=1.0*2=2.0，valid_count=2，因此均值为 1.0。
    assert metrics.train_loss == pytest.approx(1.0)
    assert metrics.validation_loss == pytest.approx(1.0)
    assert result.best_checkpoint.kind == "best"
    assert result.last_checkpoint.kind == "last"
    assert runner.checkpoints.path_for("best").is_file()
    assert runner.checkpoints.path_for("last").is_file()
    assert result.best_checkpoint.validation_loss == pytest.approx(1.0)


def test_train_with_grad_clip_and_multiple_epochs(
    hstu_config_factory,
    backend,
    tmp_path,
) -> None:
    runner = make_runner(
        hstu_config_factory,
        backend,
        tmp_path,
        config=make_train_config(tmp_path, epochs=2, grad_clip_norm=1.0),
    )

    result = runner.train(
        train_loader=make_loader([make_sequence_batch()]),
        validation_loader=make_loader([make_sequence_batch()]),
    )

    assert [metrics.epoch for metrics in result.history] == [0, 1]
    assert result.history[-1].global_step == 2


def test_train_rejects_epoch_without_valid_targets(
    hstu_config_factory,
    backend,
    tmp_path,
) -> None:
    runner = make_runner(
        hstu_config_factory,
        backend,
        tmp_path,
        objective=FixedTeacherObjective(valid_count=0),
    )

    with pytest.raises(ContractError, match="没有任何有效训练目标"):
        runner.train(
            train_loader=make_loader([make_sequence_batch()]),
            validation_loader=make_loader([make_sequence_batch()]),
        )


def test_train_rejects_empty_validation_targets(
    hstu_config_factory,
    backend,
    tmp_path,
) -> None:
    runner = make_runner(hstu_config_factory, backend, tmp_path)

    with pytest.raises(ContractError, match="没有任何有效 validation 目标"):
        runner.train(
            train_loader=make_loader([make_sequence_batch()]),
            validation_loader=make_loader([]),
        )


def test_train_rejects_frozen_runner(hstu_config_factory, backend, tmp_path) -> None:
    runner = make_runner(hstu_config_factory, backend, tmp_path)
    runner._frozen = True

    with pytest.raises(ContractError, match="已冻结"):
        runner.train(
            train_loader=make_loader([make_sequence_batch()]),
            validation_loader=make_loader([make_sequence_batch()]),
        )


def test_freeze_rejects_non_training_checkpoint_kind(
    hstu_config_factory,
    backend,
    tmp_path,
) -> None:
    runner = make_runner(hstu_config_factory, backend, tmp_path)

    with pytest.raises(ContractError, match="仅接受 best 或 last"):
        runner.freeze(make_checkpoint_info(kind="frozen"))


def test_freeze_rejects_overwriting_existing_frozen(
    hstu_config_factory,
    backend,
    tmp_path,
) -> None:
    runner = make_runner(hstu_config_factory, backend, tmp_path)
    runner.checkpoints.path_for("frozen").touch()

    with pytest.raises(FileExistsError, match="不可覆盖"):
        runner.freeze(make_checkpoint_info(kind="best"))


def test_load_model_payload_validates_config_and_state(
    hstu_config_factory,
    backend,
    tmp_path,
) -> None:
    runner = make_runner(hstu_config_factory, backend, tmp_path)

    with pytest.raises(ContractError, match="模型结构与当前 HSTUConfig 不一致"):
        runner._load_model_payload({"model_config": {"other": 1}})

    with pytest.raises(ContractError, match="缺少 model_state_dict"):
        runner._load_model_payload(
            {"model_config": asdict(runner.model.config)},
        )

    runner._load_model_payload(
        {
            "model_config": asdict(runner.model.config),
            "model_state_dict": runner.model.state_dict(),
        },
    )


def test_train_uses_distributed_loss_scaling_and_reductions(
    hstu_config_factory,
    backend,
    tmp_path,
    monkeypatch,
) -> None:
    runner = make_runner(hstu_config_factory, backend, tmp_path)
    backend._world_size = 2
    runner._check_loader = Mock()
    reduced_shapes = []

    def all_reduce_sum(value: torch.Tensor, op: Any) -> None:
        assert op == dist.ReduceOp.SUM
        reduced_shapes.append(tuple(value.shape))
        value.mul_(2)

    monkeypatch.setattr(dist, "all_reduce", all_reduce_sum)

    result = runner.train(
        train_loader=make_loader([make_sequence_batch()]),
        validation_loader=make_loader([make_sequence_batch()]),
    )

    assert len(result.history) == 1
    metrics = result.history[0]
    assert metrics.global_step == 1
    assert metrics.train_loss == pytest.approx(1.0)
    assert metrics.validation_loss == pytest.approx(0.9)
    assert runner.prepared_model.weight.item() == pytest.approx(0.9)
    assert reduced_shapes == [(), (2,), (2,)]
    assert runner._check_loader.call_count == 2
    assert result.best_checkpoint.validation_loss == pytest.approx(0.9)
    assert result.last_checkpoint.validation_loss == pytest.approx(0.9)


def test_train_skips_checkpoint_writes_off_main_process(
    hstu_config_factory,
    backend,
    tmp_path,
    monkeypatch,
) -> None:
    runner = make_runner(
        hstu_config_factory,
        backend,
        tmp_path,
        config=make_train_config(tmp_path, epochs=2),
    )
    for group in runner.optimizer.param_groups:
        group["lr"] = 0.0
    monkeypatch.setattr(
        type(backend),
        "is_main_process",
        property(lambda _: False),
    )
    runner.checkpoints.save_training = Mock()
    runner.checkpoints.read_info = Mock(
        side_effect=lambda kind: make_checkpoint_info(
            kind=kind,
            path=f"{kind}.pt",
        ),
    )
    backend.synchronize = Mock()
    backend.barrier = Mock()

    result = runner.train(
        train_loader=make_loader([make_sequence_batch()]),
        validation_loader=make_loader([make_sequence_batch()]),
    )

    assert [metrics.epoch for metrics in result.history] == [0, 1]
    assert [metrics.validation_loss for metrics in result.history] == [1.0, 1.0]
    runner.checkpoints.save_training.assert_not_called()
    backend.synchronize.assert_not_called()
    backend.barrier.assert_called_once_with()
    read_kinds = [
        invocation.args[0]
        for invocation in runner.checkpoints.read_info.call_args_list
    ]
    assert read_kinds == ["best", "last"]
    assert result.best_checkpoint.kind == "best"
    assert result.last_checkpoint.kind == "last"


def test_freeze_publishes_frozen_checkpoint(
    hstu_config_factory,
    backend,
    tmp_path,
) -> None:
    runner = make_runner(hstu_config_factory, backend, tmp_path)
    source = runner.checkpoints.save_training(
        "best",
        model=runner.model,
        optimizer=runner.optimizer,
        model_config=asdict(runner.model.config),
        training_config=asdict(runner.config),
        epoch=0,
        global_step=1,
        validation_loss=1.0,
    )
    backend.synchronize = Mock()
    backend.barrier = Mock()

    frozen = runner.freeze(source)

    assert runner._frozen is True
    assert frozen.is_frozen is True
    assert frozen.checkpoint.kind == "frozen"
    assert runner.checkpoints.path_for("frozen").is_file()
    payload = runner.checkpoints.load_payload(frozen.checkpoint)
    assert payload["source_checkpoint_sha256"] == source.sha256
    backend.synchronize.assert_called_once_with()
    backend.barrier.assert_called_once_with()
