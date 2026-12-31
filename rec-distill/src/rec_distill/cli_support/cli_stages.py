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

import os
import random
from typing import Any
from pathlib import Path
from dataclasses import asdict
from collections.abc import Mapping

import torch
import pandas as pd

from rec_distill.data.artifacts import DataFiles
from rec_distill.core.validation import require_sha256
from rec_distill.core.hashing import compute_file_sha256
from rec_distill.core.errors import ConfigError, ContractError
from rec_distill.data.pipeline import DataPipeline, PreparedData
from rec_distill.evaluation import EvaluationSuite, MetricRegistry, NDCGAtK, RecallAtK
from rec_distill.cli_support.cli_artifacts import (
    _candidate_file_sha256,
    _signal_commit_manifest,
)
from rec_distill.signals import (
    SignalJoiner,
    SignalProducer,
    SignalSchemaValidator,
    SignalStoreFactory,
)
from rec_distill.cli_support.cli_config import (
    _seed,
    _checkpoint_dir,
    _history_accessor,
    _adam_betas,
    _student_objectives,
    _student_train_config,
    _student_loader_config,
)
from rec_distill.runtime import (
    Evaluator,
    ExportValidator,
    FrozenTeacher,
    StudentExporter,
    StudentTrainer,
    TeacherRunner,
    TeacherTrainConfig,
    load_student_export,
    make_teacher_score_fn,
)
from rec_distill.models import (
    HSTUAutoregressiveObjective,
    HSTUConfig,
    HSTUDataLoaderConfig,
    HSTUTeacherObjectiveConfig,
    HSTUUserSequence,
    build_hstu,
    build_hstu_dataloader,
    build_student_dataloader,
    make_hstu_user_sequence_view,
)


def _teacher_sequences(
    prepared: PreparedData,
    split: str,
) -> tuple[HSTUUserSequence, ...]:
    if split not in {"train", "validation"}:
        raise ConfigError(f"不支持的教师序列分区：{split!r}")
    sequences: list[HSTUUserSequence] = []
    for row in prepared.history_artifacts.user_sequences.to_dict("records"):
        sequence = make_hstu_user_sequence_view(row, split)
        if sequence is not None:
            sequences.append(sequence)
    if not sequences:
        raise ContractError(f"教师 {split} 分区没有符合条件的用户序列")
    return tuple(sequences)


def _train_teacher(
    prepared: PreparedData,
    config: dict[str, Any],
    config_sha256: str,
    backend: Any,
) -> tuple[dict[str, Any], FrozenTeacher]:
    training = config["training"]
    teacher = training["teacher"]
    if training.get("optimizer") != "adam":
        raise ConfigError("TeacherRunner 当前仅支持 optimizer=adam")
    model_config = HSTUConfig.from_recipe(config["models"]["teacher"])
    seed = _seed(config)
    loader_config = HSTUDataLoaderConfig(
        batch_size=training["teacher_batch_size"],
        num_workers=teacher["num_workers"],
        pin_memory=teacher["pin_memory"],
        persistent_workers=teacher["persistent_workers"],
        seed=seed,
    )
    train_config = TeacherTrainConfig(
        teacher_version=config["signals"]["teacher_version"],
        checkpoint_dir=str(_checkpoint_dir(config)),
        code_version=teacher["code_version"],
        config_sha256=config_sha256,
        full_item_pool_sha256=compute_file_sha256(
            config["dataset"]["full_item_pool_path"]
        ),
        train_start=teacher["train_start"],
        train_end=teacher["train_end"],
        label_cutoff=teacher["label_cutoff"],
        epochs=teacher["epochs"],
        learning_rate=training["learning_rate"],
        adam_betas=_adam_betas(teacher["adam_betas"]),
        adam_eps=teacher["adam_eps"],
        weight_decay=teacher["weight_decay"],
        grad_clip_norm=teacher["grad_clip_norm"],
    )
    random.seed(seed)
    torch.manual_seed(seed)
    train_loader = build_hstu_dataloader(
        _teacher_sequences(prepared, "train"),
        model_config=model_config,
        loader_config=loader_config,
        training=True,
        rank=backend.rank,
        world_size=backend.world_size,
    )
    validation_loader = build_hstu_dataloader(
        _teacher_sequences(prepared, "validation"),
        model_config=model_config,
        loader_config=loader_config,
        training=False,
        rank=backend.rank,
        world_size=backend.world_size,
    )
    adapter = build_hstu(model_config)
    objective = HSTUAutoregressiveObjective.from_upstream(
        adapter,
        HSTUTeacherObjectiveConfig(
            num_negatives=teacher["num_negatives"],
            softmax_temperature=teacher["softmax_temperature"],
            item_l2_norm=teacher["item_l2_norm"],
            l2_norm_eps=teacher["l2_norm_eps"],
            activation_checkpoint=teacher["activation_checkpoint"],
        ),
    )
    runner = TeacherRunner(
        model=adapter,
        objective=objective,
        backend=backend,
        config=train_config,
    )
    result = runner.train(
        train_loader=train_loader,
        validation_loader=validation_loader,
    )
    frozen = runner.freeze(result.best_checkpoint)
    return {
        "teacher_version": train_config.teacher_version,
        "best_checkpoint": result.best_checkpoint.path,
        "last_checkpoint": result.last_checkpoint.path,
        "frozen_checkpoint": frozen.checkpoint.path,
        "teacher_checkpoint_sha256": frozen.checkpoint.sha256,
        "history": [asdict(metrics) for metrics in result.history],
    }, frozen


def _generate_train_candidates(
    pipeline: DataPipeline,
    prepared: PreparedData,
    config: Mapping[str, Any],
    frozen: FrozenTeacher,
) -> dict[str, Any]:
    teacher_config = HSTUConfig.from_recipe(config["models"]["teacher"])
    teacher_version = config["signals"]["teacher_version"]
    train_candidates = pipeline.generate_train_candidates(
        prepared=prepared,
        teacher_score_fn=make_teacher_score_fn(
            frozen,
            max_history_length=teacher_config.max_sequence_len,
        ),
        teacher_version=teacher_version,
    )
    manifest = pipeline.commit_train_candidates(
        train_candidates=train_candidates,
        teacher_version=teacher_version,
        teacher_checkpoint_sha256=frozen.checkpoint.sha256,
    )
    return {
        "manifest": manifest,
        "candidate_path": str(
            pipeline.train_candidates_dir / DataFiles.TRAIN_CANDIDATES
        ),
        "manifest_path": str(pipeline.train_candidate_committer.manifest_path),
    }


def _produce_signals(
    prepared: PreparedData,
    candidate_result: Mapping[str, Any],
    config: Mapping[str, Any],
    student_name: str,
    backend: Any,
    frozen: FrozenTeacher,
) -> dict[str, Any]:
    dataset = config["dataset"]
    signals = config["signals"]
    teacher = config["training"]["teacher"]
    student_config = HSTUConfig.from_recipe(
        config["models"]["students"][student_name]
    )
    teacher_config = HSTUConfig.from_recipe(config["models"]["teacher"])
    if student_config.max_sequence_len > teacher_config.max_sequence_len:
        raise ConfigError("学生历史长度不能超过教师 max_sequence_len")
    if signals.get("store") != "parquet":
        raise ConfigError("一键流程要求 Parquet 原始信号")
    validator = SignalSchemaValidator(
        schema_version=signals["schema_version"],
        signal_type=signals["signal_type"],
        dtype=signals["dtype"],
        teacher_checkpoints={
            signals["teacher_version"]: frozen.checkpoint.sha256,
        },
    )
    loader_config = HSTUDataLoaderConfig(
        batch_size=signals["batch_size"],
        num_workers=signals["num_workers"],
        pin_memory=signals["pin_memory"],
        persistent_workers=signals["persistent_workers"],
        seed=_seed(config),
    )
    event_metadata = {
        str(row["event_id"]): {
            "event_time": int(row["event_time"]),
            "feature_cutoff": int(row["event_time"]),
            "label_available_time": int(row["event_time"]),
        }
        for row in prepared.train_events.to_dict("records")
    }
    manifest = candidate_result["manifest"]
    bindings = manifest["summary"]["bindings"]
    if (
        bindings["teacher_version"] != signals["teacher_version"]
        or bindings["teacher_checkpoint_sha256"] != frozen.checkpoint.sha256
    ):
        raise ContractError("固定训练候选与当前冻结教师版本不一致")
    candidate_path = str(candidate_result["candidate_path"])
    candidate_sha256 = _candidate_file_sha256(manifest)
    if compute_file_sha256(candidate_path) != candidate_sha256:
        raise ContractError("固定训练候选文件 SHA256 与 manifest 不一致")

    loader = build_student_dataloader(
        candidate_path,
        model_config=student_config,
        loader_config=loader_config,
        candidate_count=dataset["candidate_count"],
        task_id=dataset["task_id"],
        view_id=dataset["view_id"],
        training=False,
        history_accessor=_history_accessor(config),
        require_hard_labels=False,
        rank=0,
        world_size=1,
    )
    producer = SignalProducer(
        model=frozen,
        backend=backend,
        namespace=signals["namespace"],
        checkpoint_sha256=frozen.checkpoint.sha256,
        teacher_train_start=teacher["train_start"],
        teacher_train_end=teacher["train_end"],
        teacher_label_cutoff=teacher["label_cutoff"],
        temperature_applied=signals["temperature_applied"],
        validator=validator,
    )
    records = []
    batch_count = 0
    for batch in loader:
        records.extend(producer.produce(
            batch,
            signals["teacher_version"],
            event_metadata=event_metadata,
        ))
        batch_count += 1
    expected = manifest["summary"]["train_candidate_event_count"]
    if len(records) != expected:
        raise ContractError("教师信号事件数与固定训练候选不一致")

    store = SignalStoreFactory.create(signals, validator=validator)
    store.write_partition(records, signals["partition"])
    commit = store.commit(
        signals["partition"],
        _signal_commit_manifest(
            config,
            candidate_result,
            student_name,
            frozen,
        ),
    )
    store.cleanup_staging(
        signals["partition"],
        commit.commit_id,
        expected_record_count=len(records),
    )
    return {
        "commit_id": commit.commit_id,
        "record_count": commit.record_count,
        "batch_count": batch_count,
        "partition": commit.partition,
        "manifest_sha256": commit.manifest_sha256,
        "teacher_checkpoint_sha256": frozen.checkpoint.sha256,
        "staging_cleaned": True,
    }


def _create_shared_student_init(
    config: Mapping[str, Any],
    student_name: str,
) -> dict[str, Any]:
    path = Path(config["training"]["student_init_path"]).expanduser().resolve()
    seed = _seed(config)
    random.seed(seed)
    torch.manual_seed(seed)
    model = build_hstu(HSTUConfig.from_recipe(
        config["models"]["students"][student_name]
    ))
    state_dict = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as handle:
            torch.save(state_dict, handle)
            handle.flush()
            os.fsync(handle.fileno())
        regenerated_sha256 = compute_file_sha256(temporary)
        if path.exists():
            initialization_sha256 = compute_file_sha256(path)
            if initialization_sha256 != regenerated_sha256:
                raise ContractError(
                    "已存在共享学生初始化与当前生成结果 SHA256 不一致："
                    f"{path}"
                )
        else:
            os.replace(temporary, path)
            initialization_sha256 = regenerated_sha256
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "path": str(path),
        "sha256": initialization_sha256,
        "student": student_name,
        "seed": seed,
    }


def _load_shared_initialization(
    model: Any,
    configured_path: Any,
    expected_sha256: str,
) -> None:
    if not isinstance(configured_path, str) or not configured_path:
        raise ConfigError("training.student_init_path 必须指向共享初始化")
    path = Path(configured_path).expanduser().resolve()
    actual_sha256 = compute_file_sha256(path)
    if actual_sha256 != expected_sha256:
        raise ContractError(
            "共享学生初始化 SHA256 不一致："
            f"期望 {expected_sha256}，实际 {actual_sha256}"
        )
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)


def _train_student(
    config: Mapping[str, Any],
    student_name: str,
    method: str,
    backend: Any,
    *,
    initialization_sha256: str,
    signal_commit_id: str | None = None,
    expected_teacher_checkpoint_sha256: str | None = None,
) -> dict[str, Any]:
    if method not in {"S0", "SKD"}:
        raise ConfigError(f"未知学生训练方法：{method}")
    dataset = config["dataset"]
    model_config = HSTUConfig.from_recipe(config["models"]["students"][student_name])
    train_config = _student_train_config(config, method)
    loader_config = _student_loader_config(config, method)
    label_objective, distill_objective, label_weight, distill_weight = (
        _student_objectives(config, method)
    )
    seed = _seed(config)
    random.seed(seed)
    torch.manual_seed(seed)
    require_hard_labels = label_objective.name == "label_bce"
    train_loader = build_student_dataloader(
        dataset["train_candidates_path"],
        model_config=model_config,
        loader_config=loader_config,
        candidate_count=dataset["candidate_count"],
        task_id=dataset["task_id"],
        view_id=dataset["view_id"],
        training=True,
        history_accessor=_history_accessor(config),
        require_hard_labels=require_hard_labels,
        rank=backend.rank,
        world_size=backend.world_size,
    )
    validation_loader = build_student_dataloader(
        dataset["validation_candidates_path"],
        model_config=model_config,
        loader_config=loader_config,
        candidate_count=dataset["candidate_count"],
        task_id=dataset["task_id"],
        view_id=dataset["view_id"],
        training=False,
        history_accessor=_history_accessor(config),
        require_hard_labels=require_hard_labels,
        rank=backend.rank,
        world_size=backend.world_size,
    )
    joiner = None
    if method == "SKD":
        if not signal_commit_id:
            raise ConfigError("SKD 训练必须提供实际信号 commit_id")
        expected_teacher_checkpoint_sha256 = require_sha256(
            "expected_teacher_checkpoint_sha256",
            expected_teacher_checkpoint_sha256,
            error_type=ConfigError,
        )
        validator = SignalSchemaValidator(
            schema_version=config["signals"]["schema_version"],
            signal_type=config["signals"]["signal_type"],
            dtype=config["signals"]["dtype"],
            teacher_checkpoints={
                config["signals"]["teacher_version"]: (
                    expected_teacher_checkpoint_sha256
                )
            },
        )
        reader = SignalStoreFactory.create(
            config["signals"],
            validator=validator,
        ).open_committed(signal_commit_id)
        joiner = SignalJoiner(
            namespace=config["signals"]["namespace"],
            reader=reader,
            teacher_version=config["signals"]["teacher_version"],
            commit_id=signal_commit_id,
            schema_validator=validator,
        )
    adapter = build_hstu(model_config)
    _load_shared_initialization(
        adapter,
        config["training"].get("student_init_path"),
        initialization_sha256,
    )
    runner = StudentTrainer(
        model=adapter,
        label_objective=label_objective,
        backend=backend,
        config=train_config,
        distill_objective=distill_objective,
        joiner=joiner,
        label_weight=label_weight,
        distill_weight=distill_weight,
    )
    result = runner.train(
        train_loader=train_loader,
        validation_loader=validation_loader,
    )
    runner.load_best()
    export_dir = (
        config["export"]["s0_output_dir"]
        if method == "S0"
        else config["export"]["skd_output_dir"]
    )
    export_info = StudentExporter(model=runner.model).export(
        export_dir,
        metadata={
            "method": method,
            "student": student_name,
            "config_sha256": config["config_sha256"],
            "signal_commit_id": signal_commit_id,
            "best_epoch": result.best.epoch,
            "global_step": result.best.global_step,
            "validation_loss": result.best.validation_loss,
        },
    )
    backend.barrier()
    validation_batch = next(iter(validation_loader), None)
    if validation_batch is None:
        raise ContractError("学生导出验证需要至少一个 validation batch")
    export_validation = ExportValidator(
        backend=backend,
        model_builder=build_hstu,
    ).validate_isolated(
        export_dir=export_dir,
        reference_model=runner.model,
        history=validation_batch.history,
        candidate_ids=validation_batch.candidates.item_ids,
    )
    if not export_validation.passed:
        raise ContractError(
            f"{method} 学生独立导出验证失败：{export_validation.message}"
        )
    return {
        "method": method,
        "student": student_name,
        "best": asdict(result.best),
        "history": [asdict(metrics) for metrics in result.history],
        "signal_commit_id": signal_commit_id,
        "export": {
            **asdict(export_info),
            "passed": export_validation.passed,
            "message": export_validation.message,
            "max_abs_diff": export_validation.max_abs_diff,
            "compared_outputs": list(export_validation.compared_outputs),
        },
    }


def _metric_registry(config: Mapping[str, Any]) -> MetricRegistry:
    metrics = []
    for spec in config["evaluation"].get("metrics", ()):
        if spec["name"] == "recall":
            metrics.append(RecallAtK(spec["k"]))
        elif spec["name"] == "ndcg":
            metrics.append(NDCGAtK(spec["k"]))
        else:
            raise ConfigError(f"不支持的评测指标：{spec['name']!r}")
    return MetricRegistry(metrics)


def _select_evaluation_candidates(
    candidates: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not isinstance(candidates, pd.DataFrame):
        raise ContractError("统一评测候选必须是 DataFrame")
    if candidates.empty:
        raise ContractError("统一评测候选不能为空")
    missing = sorted({"event_id", "history_length"} - set(candidates.columns))
    if missing:
        raise ContractError(f"统一评测候选缺少必需列：{missing}")

    event_ids = candidates["event_id"].astype(str)
    if event_ids.duplicated().any():
        raise ContractError("统一评测候选 event_id 存在重复")
    history_length = candidates["history_length"]
    if (
        not pd.api.types.is_integer_dtype(history_length.dtype)
        or history_length.isna().any()
        or history_length.lt(0).any()
    ):
        raise ContractError("统一评测 history_length 必须是非负整数")

    eligible_mask = history_length.gt(0)
    skipped_mask = history_length.eq(0)
    eligible_candidates = candidates.loc[eligible_mask]
    eligible_event_ids = frozenset(event_ids.loc[eligible_mask])
    skipped_event_ids = frozenset(event_ids.loc[skipped_mask])
    source_event_ids = frozenset(event_ids)
    if (
        eligible_event_ids.intersection(skipped_event_ids)
        or eligible_event_ids.union(skipped_event_ids) != source_event_ids
        or len(candidates) != len(eligible_candidates) + len(skipped_event_ids)
    ):
        raise ContractError("统一评测事件覆盖关系或计数不守恒")
    if eligible_candidates.empty:
        raise ContractError("没有具备严格历史的统一评测事件")

    return eligible_candidates, {
        "coverage_policy": "skip_empty_strict_history_v1",
        "source_event_count": len(candidates),
        "evaluated_event_count": len(eligible_candidates),
        "skipped_empty_strict_history_event_count": len(skipped_event_ids),
    }


def _evaluate_all(
    prepared: PreparedData,
    config: Mapping[str, Any],
    student_name: str,
    backend: Any,
    frozen: FrozenTeacher,
) -> dict[str, Any]:
    dataset = config["dataset"]
    evaluation = config["evaluation"]
    teacher_config = HSTUConfig.from_recipe(config["models"]["teacher"])
    student_config = HSTUConfig.from_recipe(config["models"]["students"][student_name])
    if teacher_config.max_sequence_len != student_config.max_sequence_len:
        raise ConfigError("统一评测复用 TrainBatch，要求教师和学生历史长度一致")
    evaluation_candidates, event_coverage = _select_evaluation_candidates(
        prepared.test_candidates
    )
    positives = {
        str(row["event_id"]): int(
            row["candidate_ids"][int(row["positive_index"])]
        )
        for row in evaluation_candidates.to_dict("records")
    }
    s0 = load_student_export(
        config["export"]["s0_output_dir"],
        model_builder=build_hstu,
    )
    skd = load_student_export(
        config["export"]["skd_output_dir"],
        model_builder=build_hstu,
    )
    loader = build_student_dataloader(
        evaluation["candidate_path"],
        model_config=student_config,
        loader_config=HSTUDataLoaderConfig(
            batch_size=evaluation["batch_size"],
            num_workers=evaluation["num_workers"],
            pin_memory=evaluation["pin_memory"],
            persistent_workers=evaluation["persistent_workers"],
            seed=_seed(config),
        ),
        candidate_count=dataset["candidate_count"],
        task_id=dataset["task_id"],
        view_id=dataset["view_id"],
        training=False,
        history_accessor=_history_accessor(config),
        require_hard_labels=False,
        rank=0,
        world_size=1,
    )
    summary = EvaluationSuite(
        evaluator=Evaluator(backend=backend),
        metric_registry=_metric_registry(config),
    ).run(
        models={"T": frozen, "S0": s0, "SKD": skd},
        eval_samples=loader,
        positives=positives,
        output_dir=evaluation["output_dir"],
    )
    output_dir = Path(evaluation["output_dir"]).expanduser().resolve()
    return {
        **asdict(summary),
        "event_coverage": event_coverage,
        "output_dir": str(output_dir),
        "summary_path": str(output_dir / "evaluation_summary.json"),
    }
