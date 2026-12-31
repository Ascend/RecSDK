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

"""统一候选预测、原子 Parquet 落盘和预测文件读取。"""

from __future__ import annotations

import os
import math
from pathlib import Path
from dataclasses import dataclass
from collections.abc import Iterable, Mapping, Sequence

import torch
import pyarrow as pa
import pyarrow.parquet as pq
from torch import Tensor, nn

from rec_distill.backends.base import Backend
from rec_distill.core.types import TrainBatch
from rec_distill.core.hashing import canonical_hash
from rec_distill.core.interfaces import RecommendationModel
from rec_distill.core.errors import ConfigError, ContractError

PREDICTION_SCHEMA_VERSION = "prediction_v1"


@dataclass(frozen=True)
class PredictionFile:
    path: str
    row_count: int
    model_role: str


def _arrow_schema(pa):
    list_int64 = pa.list_(pa.int64())
    return pa.schema([
        ("schema_version", pa.string()),
        ("model_role", pa.string()),
        ("event_id", pa.string()),
        ("candidate_ids", list_int64),
        ("candidate_order_hash", pa.string()),
        ("scores", pa.list_(pa.float32())),
        ("ranked_item_ids", list_int64),
    ])


def _candidate_rows(batch: TrainBatch) -> tuple[tuple[int, ...], ...]:
    """使用 TrainBatch 中的固定候选，并校验其声明顺序哈希。"""
    rows = tuple(
        tuple(row)
        for row in batch.candidates.item_ids.detach().cpu().tolist()
    )
    for event_id, candidates, declared_hash in zip(
        batch.event_ids,
        rows,
        batch.candidates.candidate_order_hashes,
        strict=True,
    ):
        if (
            not candidates
            or len(set(candidates)) != len(candidates)
            or any(
                isinstance(item, bool) or not isinstance(item, int) or item <= 0
                for item in candidates
            )
        ):
            raise ContractError(f"event={event_id!r} 的评测候选必须是非空、不重复正整数")
        if canonical_hash(candidates) != declared_hash:
            raise ContractError(f"event={event_id!r} 的 TrainBatch 候选顺序哈希不一致")
    return rows


class Evaluator:
    def __init__(self, *, backend: Backend) -> None:
        if not isinstance(backend, Backend):
            raise ConfigError("Evaluator.backend 必须是 Backend")
        if backend.world_size != 1:
            raise ConfigError("当前 PredictionFile 写入仅支持单进程评测")
        self.backend = backend

    def predict(
        self,
        model: RecommendationModel,
        samples: Iterable[TrainBatch],
        output_path: str | Path,
        model_role: str,
    ) -> PredictionFile:
        if not isinstance(model, nn.Module) or not isinstance(model, RecommendationModel):
            raise ConfigError("Evaluator.model 必须同时实现 nn.Module 和 RecommendationModel")
        if not isinstance(model_role, str) or not model_role.strip():
            raise ConfigError("model_role 必须是非空字符串")
        output = Path(output_path).expanduser().resolve()
        if output.exists():
            raise FileExistsError(f"预测文件不可覆盖：{output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")

        prepared = self.backend.prepare_model(model)
        # 遍历 PyTorch 模型中的所有子模块（modules），并记录每个模块当前的 training 状态
        training_modes = {module: module.training for module in model.modules()}
        prepared.eval()
        seen_event_ids: set[str] = set()    # 已见事件
        row_count = 0
        writer = None
        try:
            writer = pq.ParquetWriter(temporary, schema=_arrow_schema(pa))
            with torch.no_grad():
                for batch in samples:
                    if not isinstance(batch, TrainBatch):
                        raise ContractError("eval_samples 必须产出 TrainBatch")
                    if len(set(batch.event_ids)) != len(batch.event_ids):
                        raise ContractError("同一评测 batch 内 event_id 重复")
                    duplicate = seen_event_ids.intersection(batch.event_ids)    # 交集
                    if duplicate:
                        raise ContractError(f"评测事件重复：{sorted(duplicate)}")
                    seen_event_ids.update(batch.event_ids)
                    # candidate_rows是候选Tensor的CPU审计与序列化视图；它不参与模型计算，但负责前置校验和原始候选落盘。
                    candidate_rows = _candidate_rows(batch)
                    candidate_ids = batch.candidates.item_ids
                    moved_history = self.backend.to_device(batch.history)
                    moved_candidates = self.backend.to_device(candidate_ids)
                    with self.backend.autocast():
                        scores = prepared.score_candidates(
                            moved_history,
                            moved_candidates,
                        )
                    if not isinstance(scores, Tensor) or scores.shape != candidate_ids.shape:
                        raise ContractError("模型预测 logits 必须与评测候选同形")
                    scores = scores.detach().float().cpu()
                    if not torch.isfinite(scores).all().item():
                        raise ContractError("模型预测 logits 包含 NaN 或 Inf")
                    # 按评分降序排列，返回索引stable=True：同分时保留原固定候选列顺序。
                    order = torch.argsort(
                        scores,
                        dim=1,
                        descending=True,
                        stable=True,
                    )
                    ranked = candidate_ids.detach().cpu().gather(1, order)
                    rows = [
                        {
                            "schema_version": PREDICTION_SCHEMA_VERSION,
                            "model_role": model_role,
                            "event_id": event_id,
                            "candidate_ids": list(candidate_rows[row]),
                            "candidate_order_hash": batch.candidates.candidate_order_hashes[row],
                            "scores": scores[row].tolist(),
                            "ranked_item_ids": ranked[row].tolist(),
                        }
                        for row, event_id in enumerate(batch.event_ids)
                    ]
                    writer.write_table(
                        pa.Table.from_pylist(rows, schema=_arrow_schema(pa))
                    )
                    row_count += len(rows)
            if row_count == 0:
                raise ContractError("eval_samples 没有产生任何预测事件")
            writer.close()
            writer = None
            os.replace(temporary, output)
        except (OSError, ContractError):
            raise
        except Exception as exc:
            raise ContractError(f"模型预测或 Parquet 写入失败：{exc}") from exc
        finally:
            for module, training in training_modes.items():
                module.training = training
            if writer is not None:
                writer.close()
            temporary.unlink(missing_ok=True)

        return PredictionFile(
            path=str(output),
            row_count=row_count,
            model_role=model_role,
        )


def read_prediction_file(
    path: str | Path,
    *,
    expected_model_role: str | None = None,
) -> dict[str, tuple[int, ...]]:
    """读取并校验预测文件，返回 event_id→降序 item_id 列表。"""
    source = Path(path).expanduser().resolve()
    try:
        table = pq.read_table(source)
    except Exception as exc:
        raise ContractError(f"无法读取预测文件：{source}，原因={exc}") from exc
    if not table.schema.equals(_arrow_schema(pa), check_metadata=False):
        raise ContractError(f"预测文件 schema 不符合 {PREDICTION_SCHEMA_VERSION}")
    predictions: dict[str, tuple[int, ...]] = {}    #  event_id: ranked item_ids
    for row in table.to_pylist():
        event_id = row["event_id"]
        if event_id in predictions:
            raise ContractError(f"预测文件 event_id 重复：{event_id!r}")
        if row["schema_version"] != PREDICTION_SCHEMA_VERSION:
            raise ContractError("预测文件 schema_version 不一致")
        if expected_model_role is not None and row["model_role"] != expected_model_role:
            raise ContractError("预测文件 model_role 与预期角色不一致")
        candidates = tuple(row["candidate_ids"])
        scores = tuple(row["scores"])
        ranked = tuple(row["ranked_item_ids"])
        if (
            not candidates
            or len(candidates) != len(scores)
            or len(candidates) != len(ranked)
            or len(set(candidates)) != len(candidates)
            or set(candidates) != set(ranked)
            or any(not math.isfinite(score) for score in scores)
        ):
            raise ContractError(f"event={event_id!r} 的预测候选、分数或排序不合法")
        if canonical_hash(candidates) != row["candidate_order_hash"]:
            raise ContractError(f"event={event_id!r} 的预测候选顺序哈希不一致")
        order = sorted(
            range(len(candidates)),
            key=scores.__getitem__,
            reverse=True,
        )
        expected_ranked = tuple(candidates[index] for index in order)
        if ranked != expected_ranked:
            raise ContractError(
                f"event={event_id!r} 的预测排序必须按分数稳定降序排列"
            )
        predictions[event_id] = ranked
    if not predictions:
        raise ContractError("预测文件为空")
    return predictions
