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

import json
from typing import Any
from pathlib import Path
from dataclasses import asdict
from collections.abc import Mapping

import pandas as pd

from rec_distill.data.artifacts import DataFiles
from rec_distill.models import HSTUConfig, build_hstu
from rec_distill.cli_support.cli_config import _checkpoint_dir
from rec_distill.core.errors import ConfigError, ContractError
from rec_distill.data.pipeline import DataPipeline, PreparedData
from rec_distill.core.validation import require_int, require_sha256
from rec_distill.runtime import FrozenTeacher, TeacherCheckpointStore
from rec_distill.core.hashing import canonical_hash, compute_file_sha256
from rec_distill.data.history import HistoryArtifacts, StrictHistoryBuilder
from rec_distill.data.item_pools import FullItemPool, SlidingCumulativeItemPool


_REQUIRED_BASE_FILES = frozenset({
    DataFiles.EVENTS,
    DataFiles.SPLIT_EVENTS,
    DataFiles.USER_SEQUENCES,
    DataFiles.EVENT_HISTORY_INDEX,
    DataFiles.FULL_ITEM_POOL,
    DataFiles.CUMULATIVE_ITEM_POOL,
    DataFiles.VALIDATION_CANDIDATES,
    DataFiles.TEST_CANDIDATES,
})


def _read_base_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError(f"无法读取基础数据 JSON：{path}，原因={exc}") from exc


def _validate_reused_base_manifest(
    pipeline: DataPipeline,
    manifest: Any,
) -> None:
    if not isinstance(manifest, Mapping) or manifest.get("status") != "complete":
        raise ContractError("复用基础数据要求 complete 状态的 data_manifest.json")
    if manifest.get("dataset_version") != pipeline.config.dataset_version:
        raise ContractError("基础数据 dataset_version 与当前配置不一致")
    if manifest.get("config_sha256") != pipeline.config.config_sha256():
        raise ContractError(
            "基础数据 config_sha256 与当前配置不一致；"
            "请使用 --start-from data 重新生成"
        )

    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list):
        raise ContractError("基础数据 manifest 缺少 artifacts 列表")
    records = {
        artifact.get("path"): artifact
        for artifact in artifacts
        if isinstance(artifact, Mapping)
    }
    missing = sorted(_REQUIRED_BASE_FILES - set(records))
    if missing:
        raise ContractError(f"基础数据 manifest 缺少必需产物：{missing}")

    for name in sorted(_REQUIRED_BASE_FILES):
        path = pipeline.base_dir / name
        if not path.is_file():
            raise ContractError(f"基础数据产物不存在：{path}")
        expected = records[name].get("file_sha256")
        try:
            actual = compute_file_sha256(path)
        except OSError as exc:
            raise ContractError(f"无法读取基础数据产物：{path}，原因={exc}") from exc
        if not isinstance(expected, str) or actual != expected:
            raise ContractError(f"基础数据产物 SHA256 校验失败：{path}")


def _load_reused_base(
    pipeline: DataPipeline,
) -> tuple[PreparedData, dict[str, Any]]:
    manifest = _read_base_json(pipeline.base_committer.manifest_path)
    _validate_reused_base_manifest(pipeline, manifest)

    frame_names = (
        DataFiles.EVENTS,
        DataFiles.SPLIT_EVENTS,
        DataFiles.USER_SEQUENCES,
        DataFiles.EVENT_HISTORY_INDEX,
        DataFiles.VALIDATION_CANDIDATES,
        DataFiles.TEST_CANDIDATES,
    )
    try:
        frames = {
            name: pd.read_parquet(
                pipeline.base_dir / name,
                engine="pyarrow",
            )
            for name in frame_names
        }
    except Exception as exc:
        raise ContractError(f"无法恢复基础数据 Parquet：{exc}") from exc

    user_sequences = frames[DataFiles.USER_SEQUENCES]
    missing_sequence_columns = sorted(
        set(StrictHistoryBuilder.USER_SEQUENCE_COLUMNS)
        - set(user_sequences.columns)
    )
    if missing_sequence_columns:
        raise ContractError(
            "复用的 user_sequences.parquet 缺少必需列："
            f"{missing_sequence_columns}"
        )

    split_events = frames[DataFiles.SPLIT_EVENTS]
    full_item_pool = FullItemPool().build(split_events)
    cumulative_item_pool = SlidingCumulativeItemPool(
        split_events.loc[split_events["split"] == "train"]
    )
    full_pool_payload = _read_base_json(
        pipeline.base_dir / DataFiles.FULL_ITEM_POOL
    )
    cumulative_pool_payload = _read_base_json(
        pipeline.base_dir / DataFiles.CUMULATIVE_ITEM_POOL
    )
    if full_item_pool.to_dict(pipeline.config.dataset_name) != full_pool_payload:
        raise ContractError("恢复的全量物品池与已提交 JSON 不一致")
    if (
        cumulative_item_pool.to_dict(pipeline.config.dataset_name)
        != cumulative_pool_payload
    ):
        raise ContractError("恢复的累积物品池与已提交 JSON 不一致")

    prepared = PreparedData(
        events=frames[DataFiles.EVENTS],
        split_events=split_events,
        history_artifacts=HistoryArtifacts(
            user_sequences=user_sequences,
            event_history_index=frames[DataFiles.EVENT_HISTORY_INDEX],
        ),
        full_item_pool=full_item_pool,
        cumulative_item_pool=cumulative_item_pool,
        validation_candidates=frames[DataFiles.VALIDATION_CANDIDATES],
        test_candidates=frames[DataFiles.TEST_CANDIDATES],
    )
    return prepared, dict(manifest)


def _load_frozen_teacher(
    config: dict[str, Any],
    config_sha256: str,
    backend: Any,
) -> tuple[dict[str, Any], FrozenTeacher]:
    teacher = config["training"]["teacher"]
    checkpoint_dir = _checkpoint_dir(config)
    if not checkpoint_dir.is_dir():
        raise ContractError(f"冻结教师 checkpoint 目录不存在：{checkpoint_dir}")
    frozen_path = checkpoint_dir / "frozen.pt"
    frozen_manifest_path = checkpoint_dir / "frozen.pt.json"
    for path in (frozen_path, frozen_manifest_path):
        if not path.is_file():
            raise ContractError(f"冻结教师产物不存在：{path}")

    store = TeacherCheckpointStore(
        checkpoint_dir,
        teacher_version=config["signals"]["teacher_version"],
        train_start=teacher["train_start"],
        train_end=teacher["train_end"],
        label_cutoff=teacher["label_cutoff"],
        code_version=teacher.get("code_version", "local"),
        config_sha256=config_sha256,
        full_item_pool_sha256=compute_file_sha256(
            config["dataset"]["full_item_pool_path"]
        ),
    )
    model_config = HSTUConfig.from_recipe(config["models"]["teacher"])
    adapter = build_hstu(model_config)
    backend.prepare_model(adapter.official_hstu, model_config)
    frozen = FrozenTeacher.from_store(
        model=adapter,
        backend=backend,
        store=store,
    )
    return {
        "teacher_version": config["signals"]["teacher_version"],
        "best_checkpoint": None,
        "last_checkpoint": None,
        "frozen_checkpoint": frozen.checkpoint.path,
        "teacher_checkpoint_sha256": frozen.checkpoint.sha256,
        "history": [],
    }, frozen


def _load_reused_train_candidates(
    pipeline: DataPipeline,
    prepared: PreparedData,
    base_manifest: Mapping[str, Any],
    config: Mapping[str, Any],
    frozen: FrozenTeacher,
) -> dict[str, Any]:
    manifest_path = pipeline.train_candidate_committer.manifest_path
    candidate_path = pipeline.train_candidates_dir / DataFiles.TRAIN_CANDIDATES
    manifest = _read_base_json(manifest_path)
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("schema_version") != "data_manifest_v1"
        or manifest.get("status") != "complete"
    ):
        raise ContractError("复用训练候选要求 complete 状态的 data_manifest.json")
    if manifest.get("dataset_version") != pipeline.config.dataset_version:
        raise ContractError("训练候选 dataset_version 与当前配置不一致")

    generator = pipeline.candidate_generator
    expected_config_sha256 = canonical_hash({
        "schema_version": "train_candidate_config_v1",
        "seed": pipeline.config.seed,
        "candidate_size": generator.candidate_size,
        "score_candidate_size": generator.candidate_size,
        "hard_negative_count": generator.hard_negative_count,
        "final_random_negative_count": generator.train_random_negative_count,
        "candidate_order": "positive,hard_negative_score_desc,random_negative",
    })
    if manifest.get("config_sha256") != expected_config_sha256:
        raise ContractError("训练候选 config_sha256 与当前配置不一致")

    artifacts = manifest.get("artifacts")
    records = [
        artifact
        for artifact in artifacts
        if isinstance(artifact, Mapping)
        and artifact.get("path") == DataFiles.TRAIN_CANDIDATES
    ] if isinstance(artifacts, list) else []
    if manifest.get("artifact_count") != 1 or len(records) != 1:
        raise ContractError("训练候选 manifest 必须唯一登记 train_candidates.parquet")
    artifact = records[0]
    if (
        artifact.get("format") != "parquet"
        or artifact.get("schema_version") != "train_candidates_v1"
        or artifact.get("file_hash_algorithm") != "file-bytes-sha256"
    ):
        raise ContractError("训练候选 artifact 格式或摘要算法不受支持")
    if not candidate_path.is_file():
        raise ContractError(f"训练候选产物不存在：{candidate_path}")
    if compute_file_sha256(candidate_path) != artifact.get("file_sha256"):
        raise ContractError(f"训练候选产物 SHA256 校验失败：{candidate_path}")

    summary = manifest.get("summary")
    bindings = summary.get("bindings") if isinstance(summary, Mapping) else None
    if not isinstance(summary, Mapping) or not isinstance(bindings, Mapping):
        raise ContractError("训练候选 manifest 缺少 summary.bindings")
    expected_bindings = {
        "base_dataset_version": base_manifest["dataset_version"],
        "base_config_sha256": base_manifest["config_sha256"],
        "base_manifest_sha256": compute_file_sha256(
            pipeline.base_committer.manifest_path
        ),
        "teacher_version": config["signals"]["teacher_version"],
        "teacher_checkpoint_sha256": frozen.checkpoint.sha256,
    }
    for name, expected in expected_bindings.items():
        if bindings.get(name) != expected:
            raise ContractError(f"训练候选绑定字段 {name} 与当前产物不一致")

    for name, expected in (
        ("candidate_size", generator.candidate_size),
        ("hard_negative_count", generator.hard_negative_count),
        ("final_random_negative_count", generator.train_random_negative_count),
    ):
        if summary.get(name) != expected:
            raise ContractError(f"训练候选摘要字段 {name} 与当前配置不一致")

    try:
        candidate_event_ids = pd.read_parquet(
            candidate_path,
            columns=["event_id"],
            engine="pyarrow",
        )["event_id"]
    except Exception as exc:
        raise ContractError(f"无法读取训练候选 event_id：{exc}") from exc

    train_events = prepared.train_events
    try:
        skipped_event_ids = pipeline.validate_train_candidate_coverage(
            train_events=train_events,
            event_history_index=prepared.history_artifacts.event_history_index,
            candidate_event_ids=candidate_event_ids,
        )
    except ValueError as exc:
        raise ContractError(f"训练候选覆盖校验失败：{exc}") from exc

    artifact_rows = artifact.get("row_count")
    summary_rows = summary.get("train_candidate_event_count")
    source_rows = summary.get("train_source_event_count")
    skipped_rows = summary.get(
        "train_skipped_empty_strict_history_event_count"
    )
    coverage_policy = summary.get("train_candidate_coverage_policy")
    if skipped_event_ids and (
        source_rows is None
        or skipped_rows is None
        or coverage_policy != "skip_empty_strict_history_v1"
    ):
        raise ContractError(
            "包含空严格历史跳过的训练候选 manifest 缺少覆盖摘要，请重新生成"
        )
    if source_rows is None:
        source_rows = len(train_events)
    if skipped_rows is None:
        skipped_rows = 0
    if (
        coverage_policy is not None
        and coverage_policy != "skip_empty_strict_history_v1"
    ):
        raise ContractError("训练候选覆盖策略不受支持")
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in (artifact_rows, summary_rows, source_rows, skipped_rows)
    ):
        raise ContractError("训练候选 manifest 的计数必须是非负整数")
    if not artifact_rows == summary_rows == len(candidate_event_ids):
        raise ContractError("训练候选 manifest 与 Parquet 行数不一致")
    if source_rows != len(train_events) or skipped_rows != len(skipped_event_ids):
        raise ContractError("训练候选覆盖摘要与当前训练事件不一致")
    if source_rows != summary_rows + skipped_rows:
        raise ContractError(
            "训练事件数必须等于固定训练候选事件数与空严格历史跳过事件数之和"
        )

    return {
        "manifest": dict(manifest),
        "candidate_path": str(candidate_path),
        "manifest_path": str(manifest_path),
    }


def _candidate_file_sha256(manifest: Mapping[str, Any]) -> str:
    for artifact in manifest["artifacts"]:
        if artifact["path"] == DataFiles.TRAIN_CANDIDATES:
            return artifact["file_sha256"]
    raise ContractError("固定训练候选 manifest 缺少 Parquet 文件摘要")


def _signal_commit_manifest(
    config: Mapping[str, Any],
    candidate_result: Mapping[str, Any],
    student_name: str,
    frozen: FrozenTeacher,
) -> dict[str, Any]:
    return {
        "purpose": "fixed_candidate_teacher_logits",
        "teacher_version": config["signals"]["teacher_version"],
        "teacher_checkpoint_sha256": frozen.checkpoint.sha256,
        "candidate_path": str(
            Path(candidate_result["candidate_path"]).resolve()
        ),
        "candidate_sha256": _candidate_file_sha256(
            candidate_result["manifest"]
        ),
        "candidate_count": config["dataset"]["candidate_count"],
        "student": student_name,
        "config_sha256": config["config_sha256"],
    }


def _load_reused_signals(
    candidate_result: Mapping[str, Any],
    config: Mapping[str, Any],
    student_name: str,
    frozen: FrozenTeacher,
    commit_id: str,
) -> dict[str, Any]:
    signals = config["signals"]
    if (
        signals.get("store") != "parquet"
        or signals.get("temperature_applied") != 1.0
    ):
        raise ConfigError(
            "复用教师信号要求 Parquet 原始信号且 temperature_applied=1.0"
        )
    commit_id = require_sha256(
        "signal_commit_id",
        commit_id,
        error_type=ConfigError,
    )
    commit_dir = (
        Path(signals["output_dir"]).expanduser().resolve()
        / "commits"
        / commit_id
    )
    manifest_path = commit_dir / "manifest.json"
    data_path = commit_dir / "data.parquet"
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError(
            f"无法读取复用信号 manifest：{commit_id}，原因={exc}"
        ) from exc
    if not isinstance(payload, Mapping) or set(payload) != {
        "partition",
        "record_count",
        "parquet_sha256",
        "commit_id",
        "manifest",
    }:
        raise ContractError("复用信号 manifest 字段不完整或包含未知字段")
    if payload["commit_id"] != commit_id:
        raise ContractError("复用信号 manifest 的 commit_id 与目录不一致")
    base_payload = {
        key: value for key, value in payload.items() if key != "commit_id"
    }
    if canonical_hash(base_payload) != commit_id:
        raise ContractError("复用信号 manifest 内容摘要与 commit_id 不一致")
    if payload["partition"] != signals["partition"]:
        raise ContractError("复用信号 partition 与当前配置不一致")
    require_sha256(
        "复用信号 parquet_sha256",
        payload["parquet_sha256"],
        error_type=ContractError,
    )
    record_count = require_int(
        "复用信号 record_count",
        payload["record_count"],
        minimum=1,
        error_type=ContractError,
    )
    expected_record_count = require_int(
        "固定候选 train_candidate_event_count",
        candidate_result["manifest"]["summary"][
            "train_candidate_event_count"
        ],
        minimum=1,
        error_type=ContractError,
    )
    if record_count != expected_record_count:
        raise ContractError(
            "复用信号 record_count 与固定训练候选事件数不一致："
            f"信号={record_count}，候选={expected_record_count}"
        )
    expected_manifest = _signal_commit_manifest(
        config,
        candidate_result,
        student_name,
        frozen,
    )
    if payload["manifest"] != expected_manifest:
        actual_manifest = payload["manifest"]
        mismatches = (
            sorted(
                key
                for key in expected_manifest
                if actual_manifest.get(key) != expected_manifest[key]
            )
            if isinstance(actual_manifest, Mapping)
            else ["manifest"]
        )
        raise ContractError(f"复用信号绑定不一致，字段：{mismatches}")
    if not data_path.is_file():
        raise ContractError(f"复用信号 Parquet 不存在：{data_path}")
    try:
        actual_parquet_sha256 = compute_file_sha256(data_path)
    except OSError as exc:
        raise ContractError(
            f"无法读取复用信号 Parquet：{data_path}，原因={exc}"
        ) from exc
    if actual_parquet_sha256 != payload["parquet_sha256"]:
        raise ContractError(f"复用信号 Parquet SHA256 校验失败：{data_path}")
    return {
        "commit_id": commit_id,
        "record_count": record_count,
        "batch_count": None,
        "partition": payload["partition"],
        "manifest_sha256": compute_file_sha256(manifest_path),
        "teacher_checkpoint_sha256": frozen.checkpoint.sha256,
        "staging_cleaned": None,
    }


def _load_reused_student_export(
    config: Mapping[str, Any],
    student_name: str,
    method: str,
    signal_commit_id: str | None = None,
) -> dict[str, Any]:
    if method not in {"S0", "SKD"}:
        raise ConfigError(f"未知学生训练方法：{method}")
    expected_signal_commit_id = signal_commit_id if method == "SKD" else None
    export_key = "s0_output_dir" if method == "S0" else "skd_output_dir"
    export_dir = Path(config["export"][export_key]).expanduser().resolve()
    manifest_path = export_dir / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError(
            f"无法读取复用学生导出 manifest：{manifest_path}，原因={exc}"
        ) from exc
    if not isinstance(manifest, Mapping):
        raise ContractError(f"{method} 学生导出 manifest 必须是 Mapping")
    metadata = manifest.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ContractError(f"{method} 学生导出 metadata 必须是 Mapping")
    expected_metadata = {
        "method": method,
        "student": student_name,
        "config_sha256": config["config_sha256"],
        "signal_commit_id": expected_signal_commit_id,
    }
    mismatches = [
        key
        for key, expected in expected_metadata.items()
        if metadata.get(key) != expected
    ]
    if mismatches:
        raise ContractError(f"{method} 学生导出绑定不一致，字段：{mismatches}")
    expected_model_config = asdict(HSTUConfig.from_recipe(
        config["models"]["students"][student_name]
    ))
    if manifest.get("model_config") != expected_model_config:
        raise ContractError(f"{method} 学生导出模型结构与当前配置不一致")
    if manifest.get("weights_file") != "student.pt":
        raise ContractError(f"{method} 学生导出 weights_file 必须是 student.pt")
    weights_path = export_dir / "student.pt"
    return {
        "method": method,
        "student": student_name,
        "best": None,
        "history": None,
        "signal_commit_id": expected_signal_commit_id,
        "export": {
            "export_dir": str(export_dir),
            "manifest_path": str(manifest_path),
            "weights_path": str(weights_path),
            "model_config_sha256": require_sha256(
                f"{method} 学生导出 model_config_sha256",
                manifest.get("model_config_sha256"),
                error_type=ContractError,
            ),
            "weights_sha256": require_sha256(
                f"{method} 学生导出 weights_sha256",
                manifest.get("weights_sha256"),
                error_type=ContractError,
            ),
            "passed": None,
            "message": "复用已有学生导出，未重新执行独立导出校验",
            "max_abs_diff": None,
            "compared_outputs": [],
        },
    }
