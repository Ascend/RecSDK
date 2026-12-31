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

"""公共历史／候选契约到官方 HSTU 的适配。"""

from __future__ import annotations

import importlib
from typing import Any
from dataclasses import dataclass
from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from rec_distill.core.errors import ContractError
from rec_distill.models.upstream.hstu.hstu import HSTU
from rec_distill.core.interfaces import RecommendationModel
from rec_distill.core.types import HistoryBatch, ModelOutput
from rec_distill.models.adapters.hstu.config import HSTUConfig
from rec_distill.models.upstream.hstu.embedding_modules import LocalEmbeddingModule
from rec_distill.models.upstream.hstu.similarities.dot_product_similarity_fn import DotProductSimilarity
from rec_distill.models.upstream.hstu.input_features_preprocessors import LearnablePositionalEmbeddingInputFeaturesPreprocessor
from rec_distill.models.upstream.hstu.output_postprocessors import L2NormEmbeddingPostprocessor, LayerNormEmbeddingPostprocessor


@dataclass(frozen=True)
class HSTUInputs:
    """官方 HSTU.encode() 所需的四个位置参数。"""

    past_lengths: Tensor
    past_ids: Tensor
    past_embeddings: Tensor
    past_payloads: dict[str, Tensor]


class HSTUAdapter(nn.Module, RecommendationModel):
    """复用上游编码、物品 Embedding 和相似度模块的固定候选模型。"""

    def __init__(self, encoder: Any, config: HSTUConfig) -> None:
        super().__init__()
        self._encoder = encoder
        self.config = config

    @property
    def official_hstu(self) -> Any:
        """教师官方训练路径使用；学生训练只依赖公共接口。"""
        return self._encoder

    def to_hstu_inputs(self, history: HistoryBatch) -> HSTUInputs:
        _, history_len = history.item_ids.shape
        if history_len > self.config.max_sequence_len + self.config.max_output_len:
            raise ContractError(
                "历史长度超过模型 max_sequence_len："
                f"{history_len} > {self.config.max_sequence_len + self.config.max_output_len}"
            )


        # 官方 HSTU 的注意力 mask、位置 Embedding 和时间相对偏置统一使用 max_sequence_len + max_output_len。
        # 候选评分虽不生成 output 序列，也必须把全部输入一起右侧补齐到该工程宽度，不能只补 timestamps。
        input_len = self.config.max_sequence_len + self.config.max_output_len
        padding_len = input_len - history_len
        past_ids = history.item_ids
        event_times = history.event_times
        labels = history.labels
        padding_mask = history.padding_mask
        if padding_len > 0:
            past_ids = F.pad(
                past_ids,
                (0, padding_len),
                value=self.config.padding_idx,
            )
            event_times = F.pad(event_times, (0, padding_len), value=0)
            labels =  F.pad(labels, (0, padding_len), value=0)
            padding_mask = F.pad(padding_mask, (0, padding_len), value=True)

        # 公共契约保证有效历史左对齐、右侧连续 padding。
        # padding_mask=True 表示 padding；取反求和得到有效历史长度
        past_lengths = (~padding_mask).sum(
            dim=1,
            dtype=torch.int64,
        )
        if bool((past_lengths <= 0).any()):
            raise ContractError("HSTU 当前状态编码要求每个样本至少一个有效历史事件")

        return HSTUInputs(
            past_lengths=past_lengths,
            past_ids=past_ids,
            past_embeddings=self._encoder.get_item_embeddings(past_ids),
            past_payloads={
                "event_times": event_times,
                "labels": labels,
            },
        )

    def encode_history(self, history: HistoryBatch) -> Tensor:
        inputs = self.to_hstu_inputs(history)
        encoded = self._encoder.encode(
            past_lengths=inputs.past_lengths,
            past_ids=inputs.past_ids,
            past_embeddings=inputs.past_embeddings,
            past_payloads=inputs.past_payloads,
        )

        # 校验：HSTU.encode() 的返回值是否满足公共 encode_history() 接口约定 [B,D]
        if not isinstance(encoded, Tensor) or encoded.shape != (
            history.item_ids.size(0),
            self.config.embedding_dim,
        ):
            actual = tuple(encoded.shape) if isinstance(encoded, Tensor) else type(encoded)
            raise ContractError(
                "上游 HSTU.encode() 必须返回 "
                f"[B,{self.config.embedding_dim}]，实际为 {actual}"
            )
        return encoded

    # 教师模型训练不走该forward()
    def forward(
        self,
        history: HistoryBatch,
        candidate_ids: Tensor,
    ) -> ModelOutput:
        if not isinstance(candidate_ids, Tensor) or candidate_ids.ndim != 2:
            raise ContractError("candidate_ids 必须是 [B,N] Tensor")
        batch_size, candidate_count = candidate_ids.shape
        if batch_size != history.item_ids.size(0) or candidate_count <= 0:
            raise ContractError(
                "candidate_ids 的 batch size 必须与历史一致，且候选数必须大于 0"
            )

        history_vector = self.encode_history(history)
        candidate_embeddings = self._encoder.get_item_embeddings(candidate_ids)
        similarity_result = self._encoder.similarity_fn(
            query_embeddings=history_vector,
            item_ids=candidate_ids,
            item_embeddings=candidate_embeddings,
        )
        if (
            not isinstance(similarity_result, tuple)
            or len(similarity_result) != 2
        ):
            raise ContractError("上游 similarity_fn() 必须返回 (logits, extras)")
        candidate_logits, extras = similarity_result
        if not isinstance(candidate_logits, Tensor) or candidate_logits.shape != (
            batch_size,
            candidate_count,
        ):
            actual = (
                tuple(candidate_logits.shape)
                if isinstance(candidate_logits, Tensor)
                else type(candidate_logits)
            )
            raise ContractError(
                f"候选 logits 必须为 [{batch_size},{candidate_count}]，实际为 {actual}"
            )
        if not isinstance(extras, dict) or any(
            not isinstance(value, Tensor) for value in extras.values()
        ):
            raise ContractError("相似度模块 extras 必须是 dict[str, Tensor]")

        return ModelOutput(
            candidate_logits=candidate_logits,
            history_vector=history_vector,
            extras=extras,
        )

    def score_candidates(
        self,
        history: HistoryBatch,
        candidate_ids: Tensor,
    ) -> Tensor:
        return self.forward(history, candidate_ids).candidate_logits


def build_hstu(config: HSTUConfig | Mapping[str, Any]) -> HSTUAdapter:
    """构造锁定接口对应的官方 HSTU；导入失败时保留原始异常。"""
    if not isinstance(config, HSTUConfig):
        config = HSTUConfig.from_recipe(config)

    # HSTU 模型中仅支持 LocalEmbeddingModule
    embedding = LocalEmbeddingModule(
        num_items=config.num_embeddings - 1,
        item_embedding_dim=config.embedding_dim,
    )
    input_preprocessor = (
        LearnablePositionalEmbeddingInputFeaturesPreprocessor(
            max_sequence_len=config.max_sequence_len + config.max_output_len,
            embedding_dim=config.embedding_dim,
            dropout_rate=config.input_dropout_rate,
        )
    )
    postprocessor_class = (
        L2NormEmbeddingPostprocessor
        if config.user_embedding_norm == "l2_norm"
        else LayerNormEmbeddingPostprocessor
    )
    output_postprocessor = postprocessor_class(
        embedding_dim=config.embedding_dim,
        eps=config.output_norm_eps,
    )
    similarity = DotProductSimilarity()
    encoder = HSTU(
        embedding_module=embedding,
        similarity_module=similarity,
        input_features_preproc_module=input_preprocessor,
        output_postproc_module=output_postprocessor,
        **config.to_hstu_kwargs(),
    )
    return HSTUAdapter(encoder=encoder, config=config)
