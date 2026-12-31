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

"""编排 DataPipeline、教师、信号、S0／SKD 和统一评测。"""

from __future__ import annotations

import os
import json
import argparse
from typing import Any
from pathlib import Path
from collections.abc import Sequence

from rec_distill.backends import BackendFactory
from rec_distill.core.errors import ConfigError
from rec_distill.core.validation import require_sha256
from rec_distill.core.config import ConfigLoader, ConfigResolver, ConfigValidator
from rec_distill.cli_support.cli_config import (
    _data_pipeline,
    _bind_data_paths,
    _set_teacher_time_range,
    _load_config,
)
from rec_distill.cli_support.cli_artifacts import (
    _load_reused_base,
    _load_frozen_teacher,
    _load_reused_train_candidates,
    _load_reused_signals,
    _load_reused_student_export,
)
from rec_distill.cli_support.cli_stages import (
    _train_teacher,
    _generate_train_candidates,
    _produce_signals,
    _create_shared_student_init,
    _train_student,
    _evaluate_all,
)


_START_FROM_STAGES = (
    "data",
    "teacher",
    "train-candidates",
    "signals",
    "students",
    "evaluation",
)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(
                payload,
                handle,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(payload, handle, allow_unicode=True, sort_keys=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="一键运行 DataPipeline、教师、信号、S0／SKD 和三模型评测",
    )
    parser.add_argument("--recipe", default="recipes/ml1m_hstu_npu.yaml")
    parser.add_argument(
        "--raw-path",
        help="ML-1M ratings.dat 文件或包含 ratings.dat 的目录",
    )
    parser.add_argument("--device-index", type=int)
    parser.add_argument(
        "--compute-dtype",
        choices=("float32", "float16", "bfloat16"),
    )
    parser.add_argument(
        "--start-from",
        choices=_START_FROM_STAGES,
        default="data",
        help=(
            "从指定阶段开始执行并继续到统一评测；之前阶段复用已提交产物"
        ),
    )
    parser.add_argument(
        "--signal-commit-id",
        help=(
            "复用教师信号的 64 位小写 SHA256 commit ID；"
            "仅适用于 --start-from students 或 evaluation"
        ),
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.start_from not in _START_FROM_STAGES:
        raise ConfigError(
            f"--start-from 仅支持：{', '.join(_START_FROM_STAGES)}"
        )
    start_index = _START_FROM_STAGES.index(args.start_from)
    if args.start_from in {"students", "evaluation"}:
        if args.signal_commit_id is None:
            raise ConfigError(
                f"--start-from {args.start_from} 要求提供 --signal-commit-id"
            )
        require_sha256(
            "signal_commit_id",
            args.signal_commit_id,
            error_type=ConfigError,
        )
    elif args.signal_commit_id is not None:
        raise ConfigError(
            "--signal-commit-id 仅可与 --start-from students 或 evaluation 同用"
        )
    config, recipe_path, student_name = _load_config(args)

    pipeline = _data_pipeline(config)
    if start_index > 0:
        print("[基础数据] 复用已提交的基础数据产物", flush=True)
        prepared, base_manifest = _load_reused_base(pipeline)
        data_mode = "reuse"
    else:
        print("[基础数据] DataPipeline.prepare_base → commit_base", flush=True)
        prepared = pipeline.prepare_base()
        base_manifest = pipeline.commit_base(prepared)
        data_mode = "generate"
    _set_teacher_time_range(config, prepared)
    _bind_data_paths(config, pipeline)

    run_output = Path(config["run"]["output_dir"]).expanduser().resolve()
    runtime_recipe = run_output / "cli_runtime.yaml"
    _write_yaml(runtime_recipe, config)
    resolved = ConfigResolver().resolve(
        ConfigLoader().load(runtime_recipe),
        source_path=runtime_recipe,
    )
    ConfigValidator().validate(resolved)
    config = resolved.to_dict()
    config["config_sha256"] = resolved.config_sha256

    backend = BackendFactory().create(config["backend"])
    try:
        if start_index > 1:
            print("[教师] 复用已提交的冻结教师", flush=True)
            teacher_summary, frozen = _load_frozen_teacher(
                config,
                resolved.config_sha256,
                backend,
            )
            teacher_mode = "reuse"
        else:
            print("[教师] 训练、validation 选模并冻结", flush=True)
            teacher_summary, frozen = _train_teacher(
                prepared,
                config,
                resolved.config_sha256,
                backend,
            )
            teacher_mode = "train"
        if start_index > 2:
            print("[固定训练候选] 复用已提交的固定训练候选", flush=True)
            candidate_summary = _load_reused_train_candidates(
                pipeline,
                prepared,
                base_manifest,
                config,
                frozen,
            )
            train_candidate_mode = "reuse"
        else:
            print(
                "[固定训练候选] DataPipeline.generate_train_candidates "
                "→ commit_train_candidates",
                flush=True,
            )
            candidate_summary = _generate_train_candidates(
                pipeline,
                prepared,
                config,
                frozen,
            )
            train_candidate_mode = "generate"
        if start_index > 3:
            print("[教师信号] 复用已提交的教师信号", flush=True)
            signal_summary = _load_reused_signals(
                candidate_summary,
                config,
                student_name,
                frozen,
                args.signal_commit_id,
            )
            signal_mode = "reuse"
        else:
            print("[教师信号] 生成、提交、读取校验并清理暂存", flush=True)
            signal_summary = _produce_signals(
                prepared,
                candidate_summary,
                config,
                student_name,
                backend,
                frozen,
            )
            signal_mode = "generate"
        if start_index > 4:
            print("[学生] 复用 S0／SKD 导出包，跳过共享初始化和训练", flush=True)
            initialization_summary = None
            s0_summary = _load_reused_student_export(
                config,
                student_name,
                "S0",
            )
            skd_summary = _load_reused_student_export(
                config,
                student_name,
                "SKD",
                signal_summary["commit_id"],
            )
            student_mode = "reuse"
        else:
            print("[共享初始化] 创建 S0／SKD 共用学生权重", flush=True)
            initialization_summary = _create_shared_student_init(config, student_name)
            print("[S0] 训练、导出和独立导入校验", flush=True)
            s0_summary = _train_student(
                config,
                student_name,
                "S0",
                backend,
                initialization_sha256=initialization_summary["sha256"],
            )
            print("[SKD] 训练、导出和独立导入校验", flush=True)
            skd_summary = _train_student(
                config,
                student_name,
                "SKD",
                backend,
                initialization_sha256=initialization_summary["sha256"],
                signal_commit_id=signal_summary["commit_id"],
                expected_teacher_checkpoint_sha256=signal_summary[
                    "teacher_checkpoint_sha256"
                ],
            )
            student_mode = "train"
        print("[统一评测] 恢复 T／S0／SKD 并计算 Recall／NDCG", flush=True)
        evaluation_summary = _evaluate_all(
            prepared,
            config,
            student_name,
            backend,
            frozen,
        )

        pipeline_summary = {
            "status": "success",
            "data_mode": data_mode,
            "teacher_mode": teacher_mode,
            "train_candidate_mode": train_candidate_mode,
            "signal_mode": signal_mode,
            "student_mode": student_mode,
            "recipe": str(recipe_path),
            "runtime_recipe": str(runtime_recipe),
            "config_sha256": resolved.config_sha256,
            "student": student_name,
            "data": base_manifest,
            "teacher": teacher_summary,
            "train_candidates": candidate_summary,
            "signals": signal_summary,
            "student_initialization": initialization_summary,
            "s0": s0_summary,
            "skd": skd_summary,
            "evaluation": evaluation_summary,
        }
        summary_path = run_output / "pipeline_summary.json"
        _write_json(summary_path, pipeline_summary)
    finally:
        backend.close()

    print(json.dumps({
        "status": "success",
        "runtime_recipe": str(runtime_recipe),
        "pipeline_summary": str(summary_path),
        "evaluation_summary": evaluation_summary["summary_path"],
    }, ensure_ascii=False, indent=2))
    return pipeline_summary


def main() -> int:
    run(parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
