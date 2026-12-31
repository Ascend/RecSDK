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

from __future__ import annotations

import argparse
from typing import Any
from pathlib import Path
from collections.abc import Mapping

from rec_distill.data.artifacts import DataFiles
from rec_distill.runtime import StudentTrainConfig
from rec_distill.objectives import ObjectiveFactory
from rec_distill.core.errors import ConfigError, ContractError
from rec_distill.models import HSTUConfig, HSTUDataLoaderConfig, ParquetHistoryAccessor
from rec_distill.data.pipeline import DataConfig, DataPipeline, PreparedData
from rec_distill.core.config import ConfigLoader, ConfigResolver, ConfigValidator


def _seed(config: Mapping[str, Any]) -> int:
    value = config.get("run", {})["seed"]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError("run.seed 必须是非负整数")
    return value


def _checkpoint_dir(config: Mapping[str, Any]) -> Path:
    configured = config["training"]["teacher"].get("checkpoint_dir")
    if configured is not None:
        return Path(configured).expanduser().resolve()
    return (
        Path(config["run"]["output_dir"])
        / "teacher"
        / config["signals"]["teacher_version"]
    )


def _history_accessor(config: Mapping[str, Any]) -> ParquetHistoryAccessor:
    return ParquetHistoryAccessor(
        user_sequences_path=config["dataset"]["user_sequences_path"],
    )


def _data_pipeline(config: Mapping[str, Any]) -> DataPipeline:
    dataset = config["dataset"]
    split = dataset["split"]
    return DataPipeline(DataConfig(
        dataset_name=dataset["name"],
        raw_path=dataset["raw_path"],
        output_dir=dataset["output_dir"],
        dataset_version=dataset["version"],
        train_ratio=split[0],
        validation_ratio=split[1],
        seed=dataset.get("seed", _seed(config)),
        candidate_size=dataset["candidate_count"],
        hard_negative_count=dataset["train_high_score_negatives"],
        train_random_negative_count=dataset["train_random_negatives"],
        eval_random_negative_count=dataset["eval_random_negatives"],
        teacher_score_batch_size=dataset["teacher_score_batch_size"],
    ))


def _bind_data_paths(config: dict[str, Any], pipeline: DataPipeline) -> None:
    dataset = config["dataset"]
    dataset.update({
        "user_sequences_path": str(pipeline.base_dir / DataFiles.USER_SEQUENCES),
        "event_history_index_path": str(
            pipeline.base_dir / DataFiles.EVENT_HISTORY_INDEX
        ),
        "full_item_pool_path": str(
            pipeline.base_dir / DataFiles.FULL_ITEM_POOL
        ),
        "cumulative_item_pool_path": str(
            pipeline.base_dir / DataFiles.CUMULATIVE_ITEM_POOL
        ),
        "train_candidates_path": str(
            pipeline.train_candidates_dir / DataFiles.TRAIN_CANDIDATES
        ),
        "validation_candidates_path": str(
            pipeline.base_dir / DataFiles.VALIDATION_CANDIDATES
        ),
        "test_candidates_path": str(
            pipeline.base_dir / DataFiles.TEST_CANDIDATES
        ),
    })
    config["evaluation"]["candidate_path"] = str(
        pipeline.base_dir / DataFiles.TEST_CANDIDATES
    )


def _set_teacher_time_range(
    config: dict[str, Any],
    prepared: PreparedData,
) -> None:
    train_events = prepared.train_events
    if train_events.empty:
        raise ContractError("训练分区为空，无法确定教师时间范围")
    train_start = int(train_events["event_time"].min())
    train_end = int(train_events["event_time"].max())
    config["training"]["teacher"].update({
        "train_start": train_start,
        "train_end": train_end,
        "label_cutoff": train_end,
    })


def _load_config(args: argparse.Namespace) -> tuple[dict[str, Any], Path, str]:
    recipe_path = Path(args.recipe).expanduser().resolve()
    raw = ConfigLoader().load(recipe_path)
    if args.raw_path is not None:
        raw["dataset"]["raw_path"] = args.raw_path
    for name, value in (
        ("device_index", args.device_index),
        ("compute_dtype", args.compute_dtype),
    ):
        if value is not None:
            raw["backend"][name] = value
    resolved = ConfigResolver().resolve(raw, source_path=recipe_path)
    ConfigValidator().validate(resolved)
    config = resolved.to_dict()
    if config["backend"]["distributed"]:
        raise ConfigError("一键全流程要求 backend.distributed=false")

    training = config["training"]
    student_name = training["s0"]["student"]
    if student_name not in config["models"]["students"]:
        raise ConfigError(f"未知学生：{student_name!r}")
    _validate_model_compatibility(config, student_name)
    training["s0"]["student"] = student_name
    training["skd"]["student"] = student_name
    run_output = Path(config["run"]["output_dir"]).expanduser().resolve()
    training["student_init_path"] = str(run_output / "student_init.pt")
    config["signals"]["output_dir"] = str(run_output / "signals")
    config["signals"]["commit_id"] = None
    config["export"]["s0_output_dir"] = str(run_output / "student_s0")
    config["export"]["skd_output_dir"] = str(run_output / "student_skd")
    config["evaluation"]["output_dir"] = str(run_output / "evaluation")
    _validate_student_parity(config)
    return config, recipe_path, student_name


def _adam_betas(value: Any) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ConfigError("adam_betas 必须包含两个数")
    return float(value[0]), float(value[1])


def _student_objectives(
    config: Mapping[str, Any],
    method: str,
) -> tuple[Any, Any | None, float, float]:
    training = config["training"]
    factory = ObjectiveFactory()
    if method == "S0":
        name = training["s0"]["objective"]
        return factory.create({"name": name}), None, 1.0, 0.0

    objectives: dict[str, Any] = {}
    weights: dict[str, float] = {}
    for spec in training["objectives"]:
        objective = factory.create(spec)
        if objective.name not in {"label_ce", "listwise_kl"}:
            raise ConfigError(f"SKD 不支持损失 {objective.name!r}")
        if objective.name in objectives:
            raise ConfigError(f"SKD 损失重复：{objective.name}")
        objectives[objective.name] = objective
        weights[objective.name] = float(spec["weight"])
    if set(objectives) != {"label_ce", "listwise_kl"}:
        raise ConfigError("SKD 必须同时配置 label_ce 和 listwise_kl")
    return (
        objectives["label_ce"],
        objectives["listwise_kl"],
        weights["label_ce"],
        weights["listwise_kl"],
    )


def _student_train_config(
    config: Mapping[str, Any],
    method: str,
) -> StudentTrainConfig:
    training = config["training"]
    section = training[method.lower()]
    return StudentTrainConfig(
        epochs=section["epochs"],
        learning_rate=training["learning_rate"],
        adam_betas=_adam_betas(section["adam_betas"]),
        adam_eps=section["adam_eps"],
        weight_decay=section["weight_decay"],
        grad_clip_norm=section["grad_clip_norm"],
    )


def _student_loader_config(
    config: Mapping[str, Any],
    method: str,
) -> HSTUDataLoaderConfig:
    training = config["training"]
    section = training[method.lower()]
    return HSTUDataLoaderConfig(
        batch_size=training["student_batch_size"],
        num_workers=section["num_workers"],
        pin_memory=section["pin_memory"],
        persistent_workers=section["persistent_workers"],
        seed=_seed(config),
    )


def _validate_model_compatibility(
    config: Mapping[str, Any],
    student_name: str,
) -> None:
    teacher_config = HSTUConfig.from_recipe(config["models"]["teacher"])
    student_config = HSTUConfig.from_recipe(
        config["models"]["students"][student_name]
    )
    if teacher_config.max_sequence_len != student_config.max_sequence_len:
        raise ConfigError("统一评测复用 TrainBatch，要求教师和学生历史长度一致")


def _validate_student_parity(config: Mapping[str, Any]) -> None:
    if config["training"].get("optimizer") != "adam":
        raise ConfigError("StudentTrainer 当前仅支持 optimizer=adam")
    if _student_train_config(config, "S0") != _student_train_config(config, "SKD"):
        raise ConfigError("S0 与 SKD 必须使用相同训练预算和优化器参数")
    if _student_loader_config(config, "S0") != _student_loader_config(config, "SKD"):
        raise ConfigError("S0 与 SKD 必须使用相同 DataLoader 参数")
    s0_label, _, s0_label_weight, _ = _student_objectives(config, "S0")
    skd_label, _, skd_label_weight, _ = _student_objectives(config, "SKD")
    if s0_label.name != skd_label.name or s0_label_weight != skd_label_weight:
        raise ConfigError("S0 与 SKD 必须使用相同真实标签目标和权重")
