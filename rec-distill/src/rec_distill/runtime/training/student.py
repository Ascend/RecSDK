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

"""S0／SKD 共用学生训练、损失归一化、validation 和最佳状态恢复。"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from rec_distill.backends.base import Backend
from rec_distill.core.interfaces import Objective
from rec_distill.signals.joiner import SignalJoiner
from rec_distill.core.errors import ConfigError, ContractError
from rec_distill.models.adapters.hstu.adapter import HSTUAdapter
from rec_distill.core.tensor_validation import require_finite_tensor
from rec_distill.core.types import LossResult, SignalBatch, TrainBatch
from rec_distill.core.validation import require_finite_number, require_int


@dataclass(frozen=True)
class StudentTrainConfig:
    """S0／SKD 共享优化器和训练预算。"""

    epochs: int
    learning_rate: float
    adam_betas: tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-8
    weight_decay: float = 0.0
    grad_clip_norm: float | None = None

    def __post_init__(self) -> None:
        require_int(
            "student.epochs",
            self.epochs,
            minimum=1,
            error_type=ConfigError,
        )
        for name in ("learning_rate", "adam_eps"):
            require_finite_number(
                f"student.{name}",
                getattr(self, name),
                minimum=0,
                include_minimum=False,
                error_type=ConfigError,
            )
        if (
            not isinstance(self.adam_betas, tuple)
            or len(self.adam_betas) != 2
            or any(
                isinstance(beta, bool)
                or not isinstance(beta, (int, float))
                or not 0.0 <= beta < 1.0
                for beta in self.adam_betas
            )
        ):
            raise ConfigError("student.adam_betas 必须是两个位于 [0,1) 的数")
        require_finite_number(
            "student.weight_decay",
            self.weight_decay,
            minimum=0,
            error_type=ConfigError,
        )
        if self.grad_clip_norm is not None:
            require_finite_number(
                "student.grad_clip_norm",
                self.grad_clip_norm,
                minimum=0,
                include_minimum=False,
                error_type=ConfigError,
            )


@dataclass(frozen=True)
class StudentEpochMetrics:
    """统一 epoch 指标；S0 的 distill_loss／distill_valid_count 固定为 None。"""

    epoch: int
    global_step: int
    train_loss: float
    label_loss: float
    distill_loss: float | None
    distill_valid_count: int | None
    validation_loss: float


@dataclass(frozen=True)
class StudentTrainResult:
    best: StudentEpochMetrics
    history: tuple[StudentEpochMetrics, ...]


def _as_float(value: float) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ContractError("学生训练指标包含 NaN 或 Inf")
    return result


def _positive_weight(name: str, value: float) -> float:
    return float(require_finite_number(
        name,
        value,
        minimum=0,
        include_minimum=False,
        error_type=ConfigError,
    ))


def _result_parts(
    result: LossResult,
    *,
    name: str,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    if not isinstance(result, LossResult):
        raise ContractError(f"{name}.compute 必须返回 LossResult")
    require_finite_tensor(
        f"{name}.loss_sum",
        result.loss_sum,
        error_type=ContractError,
    )
    count = torch.as_tensor(
        result.valid_count,
        dtype=torch.float64,
        device=device,
    )
    count_value = float(count.item())
    require_finite_number(
        f"{name}.valid_count",
        count_value,
        minimum=0,
        error_type=ContractError,
    )
    if not count_value.is_integer():
        raise ContractError(f"{name}.valid_count 必须是非负整数")
    return result.loss_sum, count


class StudentTrainer:
    """公共训练器；可选蒸馏组件决定 S0 或 SKD，不使用 mode 分支。"""

    def __init__(
        self,
        *,
        model: HSTUAdapter,
        label_objective: Objective,
        backend: Backend,
        config: StudentTrainConfig,
        distill_objective: Objective | None = None,
        joiner: SignalJoiner | None = None,
        label_weight: float = 1.0,
        distill_weight: float = 0.5,
    ) -> None:
        if not isinstance(model, HSTUAdapter) or model.config.role != "student":
            raise ConfigError("StudentTrainer 要求 role=student 的 HSTUAdapter")
        if not isinstance(backend, Backend):
            raise ConfigError("StudentTrainer.backend 必须是 Backend")
        if not isinstance(config, StudentTrainConfig):
            raise ConfigError("StudentTrainer.config 必须是 StudentTrainConfig")
        if label_objective.name not in {"label_ce", "label_bce"}:
            raise ConfigError("学生真实标签损失只支持 label_ce 或 label_bce")
        if (distill_objective is None) != (joiner is None):
            raise ConfigError("distill_objective 与 joiner 必须同时提供或同时为空")
        if distill_objective is not None:
            if label_objective.name != "label_ce":
                raise ConfigError("SKD 的真实标签损失必须是 label_ce")
            if distill_objective.name != "listwise_kl":
                raise ConfigError("SKD 的蒸馏损失必须是 listwise_kl")
            if not isinstance(joiner, SignalJoiner):
                raise ConfigError("SKD.joiner 必须是 SignalJoiner")

        self.model = model
        self.label_objective = label_objective
        self.distill_objective = distill_objective
        self.joiner = joiner
        self.backend = backend
        self.config = config
        self.label_weight = _positive_weight("student.label_weight", label_weight)
        self.distill_weight = (
            _positive_weight("student.distill_weight", distill_weight)
            if distill_objective is not None
            else 0.0
        )
        # DDP 包装实际执行固定候选 forward 的 Adapter，optimizer 后创建。
        self.prepared_model = backend.prepare_model(model, model.config)
        self.optimizer = torch.optim.Adam(
            self.prepared_model.parameters(),
            lr=config.learning_rate,
            betas=config.adam_betas,
            eps=config.adam_eps,
            weight_decay=config.weight_decay,
        )
        self._best_state_dict: dict[str, Tensor] | None = None

    def _validate_loader(self, loader: DataLoader, name: str) -> None:
        if not isinstance(loader, DataLoader):
            raise ContractError(f"{name} 必须是 torch.utils.data.DataLoader")
        if self.backend.world_size > 1 and not isinstance(
            loader.sampler,
            DistributedSampler,
        ):
            raise ConfigError(f"分布式学生训练的 {name} 必须使用 DistributedSampler")

    @staticmethod
    def _set_epoch(loader: DataLoader, epoch: int) -> None:
        set_epoch = getattr(loader.sampler, "set_epoch", None)
        if callable(set_epoch):
            set_epoch(epoch)

    def normalize(
        self,
        result: LossResult,
        *,
        name: str,
    ) -> tuple[Tensor, Tensor]:
        """校验 LossResult，并返回配置精度的损失之和及全局 FP64 有效数。"""
        loss_sum, count = _result_parts(
            result,
            name=name,
            device=self.backend.device,
        )
        if self.backend.world_size > 1:
            count = self.backend.all_reduce(count, op="sum")
        if not float(count.item()).is_integer():
            raise ContractError(f"{name} 的全局 valid_count 不是整数")
        return loss_sum.to(dtype=self.backend.config.loss_torch_dtype), count

    @staticmethod
    def _scaled_term(
        loss_sum: Tensor,
        count: Tensor,
        world_size: int,
    ) -> Tensor | None:
        global_count = int(count.item())
        if global_count == 0:
            return None
        scale = world_size / global_count if world_size > 1 else 1.0 / global_count
        return loss_sum * scale

    def combine_losses(
        self,
        label_result: LossResult,
        *,
        distill_result: LossResult | None = None,
    ) -> Tensor | None:
        """分别归一化真实标签损失和 KD，再加权得到反向传播损失。"""
        label_sum, label_count = self.normalize(
            label_result,
            name="label",
        )
        distill_term = None
        if distill_result is not None:
            distill_sum, distill_count = self.normalize(
                distill_result,
                name="distill",
            )
            distill_term = self._scaled_term(
                distill_sum,
                distill_count,
                self.backend.world_size,
            )
        label_term = self._scaled_term(
            label_sum,
            label_count,
            self.backend.world_size,
        )
        if label_term is None:
            # 两项 normalize 已按固定顺序在所有 rank 完成。
            return None
        loss = self.label_weight * label_term
        if distill_term is not None:
            loss = loss + self.distill_weight * distill_term
        return loss

    def _signals_to_device(self, signals: SignalBatch) -> SignalBatch:
        # records 保留 CPU 元数据，只迁移教师 logits 和事件 mask。
        moved = copy.copy(signals)
        object.__setattr__(
            moved,
            "teacher_logits",
            self.backend.to_device(signals.teacher_logits),
        )
        object.__setattr__(
            moved,
            "mask",
            self.backend.to_device(signals.mask),
        )
        return moved

    def train_epoch(self, train_loader: DataLoader) -> tuple[Tensor, int]:
        """执行一轮 batch 训练，返回包含四项汇总值的 Tensor 和本轮实际优化步数。"""
        self.prepared_model.train()
        totals = torch.zeros(
            4,
            dtype=torch.float64,
            device=self.backend.device,
        )
        epoch_steps = 0
        for batch in train_loader:
            if not isinstance(batch, TrainBatch):
                raise ContractError("学生 train_loader 必须产出 TrainBatch")
            self.optimizer.zero_grad(set_to_none=True)
            moved = self.backend.to_device(batch)
            signals = (
                self._signals_to_device(self.joiner.join(batch))
                if self.joiner is not None
                else None
            )
            with self.backend.autocast():
                output = self.prepared_model(
                    moved.history,
                    moved.candidates.item_ids,
                )
                label_result = self.label_objective.compute(moved, output, None)
                distill_result = (
                    self.distill_objective.compute(moved, output, signals)
                    if self.distill_objective is not None
                    else None
                )
            loss = self.combine_losses(
                label_result,
                distill_result=distill_result,
            )
            zero = torch.tensor(0.0, dtype=torch.float64, device=self.backend.device,)
            totals += torch.stack([
                label_result.loss_sum.detach().to(torch.float64),
                torch.as_tensor(
                    label_result.valid_count,
                    dtype=torch.float64,
                    device=self.backend.device,
                ),
                (
                    distill_result.loss_sum.detach().to(torch.float64)
                    if distill_result is not None
                    else zero
                ),
                (
                    torch.as_tensor(
                        distill_result.valid_count,
                        dtype=torch.float64,
                        device=self.backend.device,
                    )
                    if distill_result is not None
                    else zero
                ),
            ])
            if loss is None:
                continue
            loss.backward()
            if self.config.grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.prepared_model.parameters(),
                    self.config.grad_clip_norm,
                )
            self.optimizer.step()
            epoch_steps += 1
        return totals, epoch_steps

    def validate_epoch(self, validation_loader: DataLoader) -> float:
        """validation 始终只计算真实标签损失，不读取教师信号。"""
        self.prepared_model.eval()
        totals = torch.zeros(
            2,
            dtype=torch.float64,
            device=self.backend.device,
        )
        with torch.no_grad():
            for batch in validation_loader:
                if not isinstance(batch, TrainBatch):
                    raise ContractError("学生 validation_loader 必须产出 TrainBatch")
                moved = self.backend.to_device(batch)
                with self.backend.autocast():
                    output = self.prepared_model(
                        moved.history,
                        moved.candidates.item_ids,
                    )
                    result = self.label_objective.compute(moved, output, None)
                loss_sum, count = _result_parts(
                    result,
                    name="validation.label",
                    device=self.backend.device,
                )
                totals += torch.stack([
                    loss_sum.detach().to(torch.float64),
                    count,
                ])
        if self.backend.world_size > 1:
            totals = self.backend.all_reduce(totals, op="sum")
        if totals[1].item() == 0.0:
            raise ContractError("学生 validation_loader 没有有效样本")
        return _as_float((totals[0] / totals[1]).item())

    def train(
        self,
        *,
        train_loader: DataLoader,
        validation_loader: DataLoader,
    ) -> StudentTrainResult:
        """执行公共 epoch 循环，并按 validation 真实标签损失保存最佳状态。"""
        self._validate_loader(train_loader, "train_loader")
        self._validate_loader(validation_loader, "validation_loader")
        history: list[StudentEpochMetrics] = []
        best_validation = math.inf
        global_step = 0
        self._best_state_dict = None

        for epoch in range(self.config.epochs):
            self._set_epoch(train_loader, epoch)
            totals, epoch_steps = self.train_epoch(train_loader)
            if self.backend.world_size > 1:
                totals = self.backend.all_reduce(totals, op="sum")
            if totals[1].item() == 0.0:
                raise ContractError("学生 train_loader 没有有效真实标签样本")
            global_step += epoch_steps
            label_loss = _as_float((totals[0] / totals[1]).item())
            self._set_epoch(validation_loader, epoch)
            validation_loss = self.validate_epoch(validation_loader)

            if self.distill_objective is None:
                distill_loss = None
                distill_count = None
                train_loss = label_loss
            else:
                distill_count = int(totals[3].item())
                distill_loss = (
                    _as_float((totals[2] / totals[3]).item())
                    if distill_count > 0
                    else 0.0
                )
                train_loss = _as_float(
                    self.label_weight * label_loss
                    + self.distill_weight * distill_loss
                )
            metrics = StudentEpochMetrics(
                epoch=epoch,
                global_step=global_step,
                train_loss=train_loss,
                label_loss=label_loss,
                distill_loss=distill_loss,
                distill_valid_count=distill_count,
                validation_loss=validation_loss,
            )
            history.append(metrics)
            if validation_loss < best_validation:
                best_validation = validation_loss
                self._best_state_dict = {
                    name: value.detach().cpu().clone()
                    for name, value in self.model.state_dict().items()
                }
            self.backend.barrier()

        if not history or self._best_state_dict is None:
            raise ContractError("学生训练未产生可用的最佳模型")
        return StudentTrainResult(
            best=min(history, key=lambda item: item.validation_loss),
            history=tuple(history),
        )

    def load_best(self) -> HSTUAdapter:
        """恢复 validation 最优的内存状态，不隐式保存学生 checkpoint。"""
        if self._best_state_dict is None:
            raise ContractError("学生尚未训练，无法恢复最佳模型")
        self.model.load_state_dict(
            copy.deepcopy(self._best_state_dict),
            strict=True,
        )
        return self.model