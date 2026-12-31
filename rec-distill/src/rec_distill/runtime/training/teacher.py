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

"""教师序列训练、validation 选模与 checkpoint 落盘。"""

from __future__ import annotations

import math
from typing import Any, Protocol
from dataclasses import asdict, dataclass

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from rec_distill.backends.base import Backend
from rec_distill.runtime.frozen import FrozenTeacher
from rec_distill.core.errors import ConfigError, ContractError
from rec_distill.core.types import LossResult, UserSequenceBatch
from rec_distill.models.adapters.hstu.adapter import HSTUAdapter
from rec_distill.core.tensor_validation import require_finite_tensor
from rec_distill.runtime.training.checkpoints import (
    TeacherCheckpoint,
    TeacherCheckpointStore,
)
from rec_distill.core.validation import (
    require_finite_number,
    require_int,
    require_non_empty_string,
)

TeacherDataLoader = DataLoader[UserSequenceBatch]


class TeacherObjective(Protocol):
    """官方序列训练目标；返回本地 rank 的损失之和及有效目标数。"""

    def compute(
        self,
        model: nn.Module,
        batch: UserSequenceBatch,
    ) -> LossResult:
        ...


@dataclass(frozen=True)
class TeacherTrainConfig:
    """一个教师版本的完整训练预算、权限范围和版本元数据。"""

    teacher_version: str
    checkpoint_dir: str
    code_version: str
    config_sha256: str
    full_item_pool_sha256: str
    train_start: int
    train_end: int
    label_cutoff: int
    epochs: int
    learning_rate: float
    adam_betas: tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-8
    weight_decay: float = 0.0
    grad_clip_norm: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "teacher_version",
            "checkpoint_dir",
            "code_version",
            "config_sha256",
            "full_item_pool_sha256",
        ):
            require_non_empty_string(
                f"teacher.{name}",
                getattr(self, name),
                error_type=ConfigError,
            )
        for name in (
            "train_start",
            "train_end",
            "label_cutoff",
            "epochs",
        ):
            require_int(
                f"teacher.{name}",
                getattr(self, name),
                minimum=1 if name == "epochs" else None,
                error_type=ConfigError,
            )
        if not 0 <= self.train_start <= self.train_end <= self.label_cutoff:
            raise ConfigError(
                "教师时间范围必须满足 0 <= train_start <= train_end <= label_cutoff"
            )
        for name in ("learning_rate", "adam_eps"):
            require_finite_number(
                f"teacher.{name}",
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
            raise ConfigError("teacher.adam_betas 必须是两个位于 [0,1) 的数")
        require_finite_number(
            "teacher.weight_decay",
            self.weight_decay,
            minimum=0,
            error_type=ConfigError,
        )
        if self.grad_clip_norm is not None:
            require_finite_number(
                "teacher.grad_clip_norm",
                self.grad_clip_norm,
                minimum=0,
                include_minimum=False,
                error_type=ConfigError,
            )


@dataclass(frozen=True)
class TeacherEpochMetrics:
    epoch: int
    global_step: int
    train_loss: float
    validation_loss: float


@dataclass(frozen=True)
class TeacherTrainResult:
    best_checkpoint: TeacherCheckpoint
    last_checkpoint: TeacherCheckpoint
    history: tuple[TeacherEpochMetrics, ...]


class TeacherRunner:
    """训练一个独立教师实例；不负责数据切分、候选生成或信号写入。"""

    def __init__(
        self,
        *,
        model: HSTUAdapter,
        objective: TeacherObjective,
        backend: Backend,
        config: TeacherTrainConfig,
    ) -> None:
        if model.config.role != "teacher":
            raise ConfigError("TeacherRunner 要求 model.config.role=teacher")
        self.model = model
        self.objective = objective
        self.backend = backend
        self.config = config
        self._frozen = False

        # 教师 DDP 必须包装实际执行官方序列 forward 的对象，而非候选适配器。
        self.prepared_model = backend.prepare_model(model.official_hstu, model.config)
        self.optimizer = torch.optim.Adam(
            self.prepared_model.parameters(),
            lr=config.learning_rate,
            betas=config.adam_betas,
            eps=config.adam_eps,
            weight_decay=config.weight_decay,
        )
        self.checkpoints = TeacherCheckpointStore(
            config.checkpoint_dir,
            teacher_version=config.teacher_version,
            train_start=config.train_start,
            train_end=config.train_end,
            label_cutoff=config.label_cutoff,
            code_version=config.code_version,
            config_sha256=config.config_sha256,
            full_item_pool_sha256=config.full_item_pool_sha256,
        )

    def train(
        self,
        *,
        train_loader: TeacherDataLoader,
        validation_loader: TeacherDataLoader,
    ) -> TeacherTrainResult:
        """按 epoch 训练并以全局 validation 均值选择 best。

        Dataset、collate_fn 和 DataLoader 由数据层构造。分布式训练要求两个
        loader 都使用 DistributedSampler；runner 在每轮迭代前设置 sampler
        的 epoch。训练 DataLoader 应保证各 rank 步数一致，checkpoint 目录
        需为共享目录。
        """
        if self._frozen:
            raise ContractError("教师已冻结，不能继续使用同一 TeacherRunner 训练")
        self._check_loader(train_loader, name="train_loader")
        self._check_loader(validation_loader, name="validation_loader")
        best_validation_loss = math.inf
        global_step = 0
        history: list[TeacherEpochMetrics] = []

        for epoch in range(self.config.epochs):
            self._set_epoch(train_loader, epoch)
            self.prepared_model.train()
            train_totals = self._zeros()
            for batch in train_loader:
                moved = self.backend.to_device(batch)
                self.optimizer.zero_grad(set_to_none=True)
                with self.backend.autocast():
                    result = self.objective.compute(self.prepared_model, moved)
                loss_sum, valid_count = self._check_result(result)
                loss_sum = loss_sum.to(
                    dtype=self.backend.config.loss_torch_dtype
                )
                global_count = self._global_count(valid_count)

                if global_count.item() == 0:
                    continue

                if self.backend.world_size > 1:
                    # DDP 会再除以 world_size；此处预先乘回，得到全局样本均值梯度。
                    backward_loss = (
                        loss_sum * self.backend.world_size / global_count
                    )
                else:
                    backward_loss = loss_sum / valid_count
                backward_loss.backward()
                if self.config.grad_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.prepared_model.parameters(),
                        max_norm=self.config.grad_clip_norm,
                    )
                self.optimizer.step()
                global_step += 1
                train_totals += torch.stack(
                    [loss_sum.detach().float(), valid_count.detach().float()]
                )

            train_totals = self._reduce_totals(train_totals)
            if train_totals[1].item() == 0:
                raise ContractError(f"教师 epoch={epoch} 没有任何有效训练目标")
            train_loss = (train_totals[0] / train_totals[1]).item()

            validation_loss = self._validate(validation_loader, epoch)
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                if self.backend.is_main_process:
                    self.checkpoints.save_training(
                        "best",
                        model=self.model,
                        optimizer=self.optimizer,
                        model_config=asdict(self.model.config),
                        training_config=asdict(self.config),
                        epoch=epoch,
                        global_step=global_step,
                        validation_loss=validation_loss,
                    )
            if self.backend.is_main_process:
                self.backend.synchronize()
                self.checkpoints.save_training(
                    "last",
                    model=self.model,
                    optimizer=self.optimizer,
                    model_config=asdict(self.model.config),
                    training_config=asdict(self.config),
                    epoch=epoch,
                    global_step=global_step,
                    validation_loss=validation_loss,
                )

            history.append(TeacherEpochMetrics(
                epoch=epoch,
                global_step=global_step,
                train_loss=train_loss,
                validation_loss=validation_loss,
            ))

        # 等待 rank 0 完成最后写入；所有 rank 从同一 manifest 得到一致选择结果。
        self.backend.barrier()
        return TeacherTrainResult(
            best_checkpoint=self.checkpoints.read_info("best"),
            last_checkpoint=self.checkpoints.read_info("last"),
            history=tuple(history),
        )

    def freeze(self, checkpoint: TeacherCheckpoint) -> "FrozenTeacher":
        """加载选定 checkpoint，发布不可覆盖的 frozen.pt 并返回冻结教师。"""
        if checkpoint.kind not in {"best", "last"}:
            raise ContractError("freeze() 仅接受 best 或 last 训练 checkpoint")
        frozen_path = self.checkpoints.path_for("frozen")
        if self.checkpoints.exists("frozen"):
            raise FileExistsError(f"冻结教师版本不可覆盖：{frozen_path}")

        payload = self.checkpoints.load_payload(checkpoint)
        self._load_model_payload(payload)
        if self.backend.is_main_process:
            self.backend.synchronize()
            self.checkpoints.save_frozen(
                model=self.model,
                model_config=asdict(self.model.config),
                source=checkpoint,
            )
        self.backend.barrier()
        frozen = FrozenTeacher.from_store(
            model=self.model,
            backend=self.backend,
            store=self.checkpoints,
        )
        self._frozen = True
        return frozen

    def _validate(
        self,
        loader: TeacherDataLoader,
        epoch: int,
    ) -> float:
        self._set_epoch(loader, epoch)
        self.prepared_model.eval()
        totals = self._zeros()
        with torch.no_grad():
            for batch in loader:
                moved = self.backend.to_device(batch)
                with self.backend.autocast():
                    result = self.objective.compute(self.prepared_model, moved)
                loss_sum, valid_count = self._check_result(result)
                totals += torch.stack(
                    [loss_sum.detach().float(), valid_count.detach().float()]
                )
        totals = self._reduce_totals(totals)
        if totals[1].item() == 0:
            raise ContractError(f"教师 epoch={epoch} 没有任何有效 validation 目标")
        return (totals[0] / totals[1]).item()

    def _check_loader(
        self,
        loader: TeacherDataLoader,
        *,
        name: str,
    ) -> None:
        if not isinstance(loader, DataLoader):
            raise ContractError(f"{name} 必须是 torch.utils.data.DataLoader")
        if self.backend.world_size > 1 and not isinstance(
            loader.sampler,
            DistributedSampler,
        ):
            raise ConfigError(f"分布式教师训练要求 {name} 使用 DistributedSampler")

    @staticmethod
    def _set_epoch(loader: TeacherDataLoader, epoch: int) -> None:
        # 在创建本 epoch 的迭代器之前调用，确保 worker 使用新的采样顺序。
        set_epoch = getattr(loader.sampler, "set_epoch", None)
        if callable(set_epoch):
            set_epoch(epoch)

    def _load_model_payload(self, payload: dict[str, Any]) -> None:
        if payload.get("model_config") != asdict(self.model.config):
            raise ContractError("checkpoint 模型结构与当前 HSTUConfig 不一致")
        state_dict = payload.get("model_state_dict")
        if not isinstance(state_dict, dict):
            raise ContractError("checkpoint 缺少 model_state_dict")
        self.model.load_state_dict(state_dict, strict=True)

    def _check_result(self, result: LossResult) -> tuple[Tensor, Tensor]:
        if not isinstance(result, LossResult):
            raise ContractError("TeacherObjective.compute() 必须返回 LossResult")
        loss_sum = result.loss_sum
        require_finite_tensor(
            "教师 loss_sum",
            loss_sum,
            error_type=ContractError,
        )
        valid_count = torch.as_tensor(
            result.valid_count,
            device=loss_sum.device,
            dtype=torch.float64,
        )
        count_value = float(valid_count.item())
        require_finite_number(
            "教师 valid_count",
            count_value,
            minimum=0,
            error_type=ContractError,
        )
        if not count_value.is_integer():
            raise ContractError("教师 valid_count 必须是非负整数")
        return loss_sum, valid_count

    def _global_count(self, valid_count: Tensor) -> Tensor:
        if self.backend.world_size == 1:
            return valid_count
        global_count = valid_count.detach().clone()
        dist.all_reduce(global_count, op=dist.ReduceOp.SUM)
        return global_count

    def _reduce_totals(self, totals: Tensor) -> Tensor:
        if self.backend.world_size > 1:
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        return totals

    def _zeros(self) -> Tensor:
        return torch.zeros(2, device=self.backend.device, dtype=torch.float32)
