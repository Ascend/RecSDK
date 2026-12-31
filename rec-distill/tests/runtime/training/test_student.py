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

"""rec_distill.runtime.training.student 的最小粒度参数化单元测试。"""

from __future__ import annotations

from typing import Any
from unittest.mock import Mock

import torch
import pytest
from torch import nn
from torch.utils.data import DataLoader

from rec_distill.core import types
from rec_distill.core.errors import ConfigError, ContractError
from rec_distill.signals.joiner import SignalJoiner
from rec_distill.models.adapters.hstu.adapter import HSTUAdapter
from rec_distill.runtime.training.student import (
    StudentTrainer,
    StudentTrainConfig,
    _as_float,
)


class ToyStudentAdapter(HSTUAdapter):
    """带单个可训练参数的学生适配器，forward 不依赖上游 HSTU。"""

    def __init__(self, config: Any) -> None:
        super().__init__(encoder=object(), config=config)
        self.weight = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))

    def forward(self, history, candidate_ids):
        logits = candidate_ids.to(dtype=torch.float32) * self.weight
        return types.ModelOutput(candidate_logits=logits)


class SumLabelObjective:
    """以 logits 之和作为损失、logits 元素数作为有效数的标签目标。"""

    def __init__(self, name: str = "label_ce", valid_count: int | None = None) -> None:
        self.name = name
        self._valid_count = valid_count

    def compute(self, batch, output, signals):
        logits = output.candidate_logits
        valid_count = (
            int(logits.numel()) if self._valid_count is None else self._valid_count
        )
        return types.LossResult(loss_sum=logits.sum(), valid_count=valid_count)


class BatchDataset:
    """把预构造 batch 作为样本的 map-style 数据集。"""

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


def make_train_config(**overrides: Any) -> StudentTrainConfig:
    kwargs = {"epochs": 1, "learning_rate": 0.1}
    kwargs.update(overrides)
    return StudentTrainConfig(**kwargs)


def make_trainer(hstu_config_factory, backend, /, **overrides: Any) -> StudentTrainer:
    kwargs = {
        "model": ToyStudentAdapter(hstu_config_factory(role="student")),
        "label_objective": SumLabelObjective(),
        "backend": backend,
        "config": make_train_config(),
    }
    kwargs.update(overrides)
    return StudentTrainer(**kwargs)


def make_distill_kwargs() -> dict:
    return {
        "distill_objective": SumLabelObjective(name="listwise_kl"),
        "joiner": Mock(spec=SignalJoiner),
    }


def test_student_train_config_defaults() -> None:
    config = make_train_config(grad_clip_norm=1.0)

    assert config.adam_betas == (0.9, 0.999)
    assert config.adam_eps == 1e-8
    assert config.weight_decay == 0.0
    assert config.grad_clip_norm == 1.0


@pytest.mark.parametrize(
    "overrides",
    [
        {"epochs": 0},
        {"epochs": True},
        {"epochs": 1.5},
        {"learning_rate": 0.0},
        {"learning_rate": -0.1},
        {"learning_rate": float("nan")},
        {"adam_eps": 0.0},
        {"adam_betas": (0.9,)},
        {"adam_betas": (0.9, 1.0)},
        {"adam_betas": (True, 0.9)},
        {"adam_betas": [0.9, 0.999]},
        {"weight_decay": -0.1},
        {"weight_decay": float("inf")},
        {"grad_clip_norm": 0.0},
        {"grad_clip_norm": -1.0},
    ],
)
def test_student_train_config_rejects_invalid_values(overrides: dict) -> None:
    with pytest.raises(ConfigError):
        make_train_config(**overrides)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_as_float_rejects_non_finite(value: float) -> None:
    with pytest.raises(ContractError, match="NaN 或 Inf"):
        _as_float(value)


def test_as_float_returns_finite_value() -> None:
    assert _as_float(1.5) == 1.5


def test_trainer_requires_student_role(hstu_config_factory, backend) -> None:
    with pytest.raises(ConfigError, match="role=student"):
        make_trainer(
            hstu_config_factory,
            backend,
            model=ToyStudentAdapter(hstu_config_factory(role="teacher")),
        )


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"model": object()}, "role=student"),
        ({"backend": object()}, "backend 必须是 Backend"),
        ({"config": object()}, "config 必须是 StudentTrainConfig"),
        ({"label_objective": SumLabelObjective(name="other")}, "label_ce 或 label_bce"),
        (
            {"distill_objective": SumLabelObjective(name="listwise_kl")},
            "同时提供或同时为空",
        ),
        ({"joiner": Mock(spec=SignalJoiner)}, "同时提供或同时为空"),
        ({"label_weight": 0.0}, "student.label_weight"),
        ({"label_weight": -1.0}, "student.label_weight"),
    ],
)
def test_trainer_rejects_invalid_components(
    hstu_config_factory,
    backend,
    override: dict,
    match: str,
) -> None:
    with pytest.raises(ConfigError, match=match):
        make_trainer(hstu_config_factory, backend, **override)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (
            {"label_objective": SumLabelObjective(name="label_bce")},
            "SKD 的真实标签损失必须是 label_ce",
        ),
        (
            {"distill_objective": SumLabelObjective(name="other")},
            "SKD 的蒸馏损失必须是 listwise_kl",
        ),
        ({"joiner": object()}, "SKD.joiner 必须是 SignalJoiner"),
    ],
)
def test_trainer_rejects_invalid_distill_combination(
    hstu_config_factory,
    backend,
    overrides: dict,
    match: str,
) -> None:
    kwargs = make_distill_kwargs()
    kwargs.update(overrides)

    with pytest.raises(ConfigError, match=match):
        make_trainer(hstu_config_factory, backend, **kwargs)


def test_trainer_rejects_non_positive_distill_weight(hstu_config_factory, backend) -> None:
    with pytest.raises(ConfigError, match="student.distill_weight"):
        make_trainer(
            hstu_config_factory,
            backend,
            distill_weight=0.0,
            **make_distill_kwargs(),
        )


def test_trainer_distill_weight_defaults(hstu_config_factory, backend) -> None:
    plain = make_trainer(hstu_config_factory, backend)
    distilled = make_trainer(hstu_config_factory, backend, **make_distill_kwargs())

    assert plain.distill_weight == 0.0
    assert plain.label_weight == 1.0
    assert distilled.distill_weight == 0.5


@pytest.mark.parametrize(
    ("result", "match"),
    [
        (object(), "label.compute 必须返回 LossResult"),
        (
            types.LossResult(loss_sum=torch.tensor(float("nan")), valid_count=1),
            "label.loss_sum 包含 NaN 或 Inf",
        ),
        (
            types.LossResult(
                loss_sum=torch.tensor(1.0),
                valid_count=torch.tensor(-1.0),
            ),
            "label.valid_count 必须是有限非负数",
        ),
        (
            types.LossResult(
                loss_sum=torch.tensor(1.0),
                valid_count=torch.tensor(1.5),
            ),
            "label.valid_count 必须是非负整数",
        ),
    ],
)
def test_normalize_rejects_invalid_results(
    hstu_config_factory,
    backend,
    result: Any,
    match: str,
) -> None:
    trainer = make_trainer(hstu_config_factory, backend)

    with pytest.raises(ContractError, match=match):
        trainer.normalize(result, name="label")


def test_normalize_returns_float_loss_and_count(hstu_config_factory, backend) -> None:
    trainer = make_trainer(hstu_config_factory, backend)
    result = types.LossResult(loss_sum=torch.tensor(4.0), valid_count=2)

    loss_sum, count = trainer.normalize(result, name="label")

    assert loss_sum.dtype == torch.float32
    assert loss_sum.item() == 4.0
    assert count.dtype == torch.float64
    assert count.item() == 2.0


@pytest.mark.parametrize(
    ("count", "world_size", "expected"),
    [
        (3.0, 1, 2.0),
        (3.0, 2, 4.0),
        (0.0, 1, None),
    ],
)
def test_scaled_term(count: float, world_size: int, expected: float | None) -> None:
    loss_sum = torch.tensor(6.0)

    term = StudentTrainer._scaled_term(
        loss_sum,
        torch.tensor(count),
        world_size,
    )

    if expected is None:
        assert term is None
    else:
        assert term.item() == pytest.approx(expected)


def test_combine_losses_label_only(hstu_config_factory, backend) -> None:
    trainer = make_trainer(hstu_config_factory, backend, label_weight=2.0)
    label = types.LossResult(loss_sum=torch.tensor(6.0), valid_count=3)

    loss = trainer.combine_losses(label)

    assert loss.item() == pytest.approx(4.0)


def test_combine_losses_returns_none_when_no_valid_label(
    hstu_config_factory,
    backend,
) -> None:
    trainer = make_trainer(hstu_config_factory, backend)
    label = types.LossResult(loss_sum=torch.tensor(0.0), valid_count=0)

    assert trainer.combine_losses(label) is None


@pytest.mark.parametrize(
    ("distill_count", "expected"),
    [(4, 3.0), (0, 2.0)],
)
def test_combine_losses_with_distill(
    hstu_config_factory,
    backend,
    distill_count: int,
    expected: float,
) -> None:
    trainer = make_trainer(hstu_config_factory, backend, **make_distill_kwargs())
    label = types.LossResult(loss_sum=torch.tensor(6.0), valid_count=3)
    distill = types.LossResult(
        loss_sum=torch.tensor(8.0),
        valid_count=distill_count,
    )

    loss = trainer.combine_losses(label, distill_result=distill)

    # label 项为 6/3=2，distill 项仅在有效时计入 0.5*8/4=1。
    assert loss.item() == pytest.approx(expected)


def test_train_epoch_accumulates_totals_and_steps(
    hstu_config_factory,
    backend,
    train_batch_factory,
) -> None:
    trainer = make_trainer(hstu_config_factory, backend)
    # 冻结参数更新，保证第二个 batch 的 logits 之和仍可精确预测。
    for group in trainer.optimizer.param_groups:
        group["lr"] = 0.0
    batches = [train_batch_factory(), train_batch_factory()]

    totals, steps = trainer.train_epoch(batches)

    assert steps == 2
    assert totals.shape == (4,)
    # 每个 batch 的 logits 之和为 10+20+30+40=100，有效数为 4。
    assert totals[0].item() == pytest.approx(200.0)
    assert totals[1].item() == pytest.approx(8.0)
    assert totals[2].item() == 0.0
    assert totals[3].item() == 0.0


def test_train_epoch_skips_step_without_valid_samples(
    hstu_config_factory,
    backend,
    train_batch_factory,
) -> None:
    trainer = make_trainer(
        hstu_config_factory,
        backend,
        label_objective=SumLabelObjective(valid_count=0),
    )

    totals, steps = trainer.train_epoch([train_batch_factory()])

    assert steps == 0
    assert totals[1].item() == 0.0


def test_train_epoch_applies_grad_clip(
    hstu_config_factory,
    backend,
    train_batch_factory,
) -> None:
    trainer = make_trainer(
        hstu_config_factory,
        backend,
        config=make_train_config(grad_clip_norm=1.0),
    )

    _, steps = trainer.train_epoch([train_batch_factory()])

    assert steps == 1


def test_train_epoch_rejects_non_train_batch(hstu_config_factory, backend) -> None:
    trainer = make_trainer(hstu_config_factory, backend)

    with pytest.raises(ContractError, match="必须产出 TrainBatch"):
        trainer.train_epoch([object()])


def test_validate_epoch_returns_mean_label_loss(
    hstu_config_factory,
    backend,
    train_batch_factory,
) -> None:
    trainer = make_trainer(hstu_config_factory, backend)

    loss = trainer.validate_epoch([train_batch_factory(), train_batch_factory()])

    assert loss == pytest.approx(25.0)


def test_validate_epoch_rejects_empty_valid_samples(
    hstu_config_factory,
    backend,
    train_batch_factory,
) -> None:
    trainer = make_trainer(
        hstu_config_factory,
        backend,
        label_objective=SumLabelObjective(valid_count=0),
    )

    with pytest.raises(ContractError, match="没有有效样本"):
        trainer.validate_epoch([train_batch_factory()])


def test_train_returns_history_and_restores_best(
    hstu_config_factory,
    backend,
    train_batch_factory,
) -> None:
    trainer = make_trainer(
        hstu_config_factory,
        backend,
        config=make_train_config(epochs=2),
    )
    train_loader = make_loader([train_batch_factory()])
    validation_loader = make_loader([train_batch_factory()])

    result = trainer.train(
        train_loader=train_loader,
        validation_loader=validation_loader,
    )

    assert len(result.history) == 2
    assert [metrics.epoch for metrics in result.history] == [0, 1]
    assert result.history[0].global_step == 1
    assert result.history[1].global_step == 2
    assert result.history[0].distill_loss is None
    assert result.history[0].distill_valid_count is None
    assert result.history[0].train_loss == result.history[0].label_loss
    assert result.best == min(
        result.history,
        key=lambda metrics: metrics.validation_loss,
    )

    restored = trainer.load_best()
    assert restored is trainer.model


def test_train_rejects_non_data_loader(
    hstu_config_factory,
    backend,
    train_batch_factory,
) -> None:
    trainer = make_trainer(hstu_config_factory, backend)

    with pytest.raises(ContractError, match="必须是 torch.utils.data.DataLoader"):
        trainer.train(
            train_loader=[train_batch_factory()],
            validation_loader=make_loader([train_batch_factory()]),
        )


def test_train_requires_distributed_sampler_for_multi_rank(
    hstu_config_factory,
    backend,
    train_batch_factory,
) -> None:
    trainer = make_trainer(hstu_config_factory, backend)
    backend._world_size = 2

    with pytest.raises(ConfigError, match="DistributedSampler"):
        trainer.train(
            train_loader=make_loader([train_batch_factory()]),
            validation_loader=make_loader([train_batch_factory()]),
        )


def test_train_rejects_empty_training_labels(
    hstu_config_factory,
    backend,
    train_batch_factory,
) -> None:
    trainer = make_trainer(
        hstu_config_factory,
        backend,
        label_objective=SumLabelObjective(valid_count=0),
    )

    with pytest.raises(ContractError, match="没有有效真实标签样本"):
        trainer.train(
            train_loader=make_loader([train_batch_factory()]),
            validation_loader=make_loader([train_batch_factory()]),
        )


def test_load_best_requires_training(hstu_config_factory, backend) -> None:
    trainer = make_trainer(hstu_config_factory, backend)

    with pytest.raises(ContractError, match="尚未训练"):
        trainer.load_best()


def test_set_epoch_invokes_sampler_hook(hstu_config_factory, backend) -> None:
    class Sampler:
        def __init__(self) -> None:
            self.epochs = []

        def set_epoch(self, epoch: int) -> None:
            self.epochs.append(epoch)

    class Loader:
        def __init__(self) -> None:
            self.sampler = Sampler()

    loader = Loader()

    StudentTrainer._set_epoch(loader, 3)

    assert loader.sampler.epochs == [3]


def test_normalize_reduces_global_count(hstu_config_factory, backend) -> None:
    trainer = make_trainer(hstu_config_factory, backend)
    backend._world_size = 2
    backend.all_reduce = Mock(
        return_value=torch.tensor(6.0, dtype=torch.float64),
    )
    result = types.LossResult(loss_sum=torch.tensor(4.0), valid_count=2)

    loss_sum, count = trainer.normalize(result, name="label")

    assert loss_sum.dtype == torch.float32
    assert loss_sum.item() == 4.0
    assert count.item() == 6.0
    backend.all_reduce.assert_called_once()
    reduced_input = backend.all_reduce.call_args.args[0]
    assert reduced_input.item() == 2.0
    assert reduced_input.dtype == torch.float64
    assert backend.all_reduce.call_args.kwargs == {"op": "sum"}


def test_normalize_rejects_non_integer_global_count(
    hstu_config_factory,
    backend,
) -> None:
    trainer = make_trainer(hstu_config_factory, backend)
    backend._world_size = 2
    backend.all_reduce = Mock(
        return_value=torch.tensor(1.5, dtype=torch.float64),
    )
    result = types.LossResult(loss_sum=torch.tensor(4.0), valid_count=1)

    with pytest.raises(ContractError, match="全局 valid_count 不是整数"):
        trainer.normalize(result, name="label")

    backend.all_reduce.assert_called_once()


def test_signals_to_device_moves_only_tensor_fields(
    hstu_config_factory,
    backend,
) -> None:
    trainer = make_trainer(hstu_config_factory, backend)
    signals = types.SignalBatch(
        records=(None,),
        teacher_logits=torch.tensor([[1.0, 2.0]]),
        mask=torch.tensor([True]),
        reason_counts={"missing": 1},
    )
    backend.to_device = Mock(side_effect=lambda value: value.clone())

    moved = trainer._signals_to_device(signals)

    assert moved is not signals
    assert moved.records is signals.records
    assert moved.reason_counts is signals.reason_counts
    assert moved.teacher_logits is not signals.teacher_logits
    assert moved.mask is not signals.mask
    torch.testing.assert_close(moved.teacher_logits, signals.teacher_logits)
    torch.testing.assert_close(moved.mask, signals.mask)
    assert backend.to_device.call_count == 2
    calls = backend.to_device.call_args_list
    assert calls[0].args[0] is signals.teacher_logits
    assert calls[1].args[0] is signals.mask


def test_validate_epoch_rejects_non_train_batch(hstu_config_factory, backend) -> None:
    trainer = make_trainer(hstu_config_factory, backend)

    with pytest.raises(ContractError, match="validation_loader 必须产出 TrainBatch"):
        trainer.validate_epoch([object()])


def test_validate_epoch_uses_reduced_totals(
    hstu_config_factory,
    backend,
    train_batch_factory,
) -> None:
    trainer = make_trainer(hstu_config_factory, backend)
    backend._world_size = 2
    backend.all_reduce = Mock(
        return_value=torch.tensor([300.0, 10.0], dtype=torch.float64),
    )

    loss = trainer.validate_epoch([train_batch_factory()])

    assert loss == pytest.approx(30.0)
    backend.all_reduce.assert_called_once()
    local_totals = backend.all_reduce.call_args.args[0]
    assert local_totals.tolist() == [100.0, 4.0]
    assert backend.all_reduce.call_args.kwargs == {"op": "sum"}


@pytest.mark.parametrize(
    (
        "reduced_values",
        "expected_distill_count",
        "expected_distill_loss",
        "expected_train_loss",
    ),
    [
        ((6.0, 3.0, 8.0, 4.0), 4, 2.0, 3.0),
        ((6.0, 3.0, 8.0, 0.0), 0, 0.0, 2.0),
    ],
)
def test_train_reduces_and_combines_distill_metrics(
    hstu_config_factory,
    backend,
    reduced_values: tuple[float, float, float, float],
    expected_distill_count: int,
    expected_distill_loss: float,
    expected_train_loss: float,
) -> None:
    trainer = make_trainer(hstu_config_factory, backend, **make_distill_kwargs())
    backend._world_size = 2
    local_totals = torch.zeros(4, dtype=torch.float64)
    reduced_totals = torch.tensor(reduced_values, dtype=torch.float64)
    backend.all_reduce = Mock(return_value=reduced_totals)
    trainer._validate_loader = Mock()
    trainer.train_epoch = Mock(return_value=(local_totals, 2))
    trainer.validate_epoch = Mock(return_value=0.5)
    train_loader = make_loader([])
    validation_loader = make_loader([])

    result = trainer.train(
        train_loader=train_loader,
        validation_loader=validation_loader,
    )

    assert len(result.history) == 1
    metrics = result.history[0]
    assert metrics.global_step == 2
    assert metrics.label_loss == pytest.approx(2.0)
    assert metrics.validation_loss == pytest.approx(0.5)
    assert metrics.distill_valid_count == expected_distill_count
    assert metrics.distill_loss == pytest.approx(expected_distill_loss)
    assert metrics.train_loss == pytest.approx(expected_train_loss)
    assert result.best == metrics
    assert trainer._validate_loader.call_count == 2
    trainer.train_epoch.assert_called_once_with(train_loader)
    trainer.validate_epoch.assert_called_once_with(validation_loader)
    backend.all_reduce.assert_called_once()
    assert backend.all_reduce.call_args.args[0] is local_totals
    assert backend.all_reduce.call_args.kwargs == {"op": "sum"}


def test_train_rejects_missing_best_state(
    hstu_config_factory,
    backend,
) -> None:
    trainer = make_trainer(hstu_config_factory, backend)
    totals = torch.tensor([2.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    trainer.train_epoch = Mock(return_value=(totals, 1))
    trainer.validate_epoch = Mock(return_value=float("inf"))

    with pytest.raises(ContractError, match="未产生可用的最佳模型"):
        trainer.train(
            train_loader=make_loader([]),
            validation_loader=make_loader([]),
        )

    assert trainer._best_state_dict is None
    trainer.train_epoch.assert_called_once()
    trainer.validate_epoch.assert_called_once()
