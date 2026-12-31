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

"""rec_distill.models.adapters.hstu.adapter 的最小粒度参数化单元测试。"""

from __future__ import annotations

from typing import Any

import torch
import pytest

from rec_distill.core import types
from rec_distill.core.errors import ContractError
import rec_distill.models.adapters.hstu.adapter as adapter_module
from rec_distill.models.adapters.hstu.config import HSTUConfig
from rec_distill.models.adapters.hstu.adapter import HSTUAdapter, build_hstu


class StubEncoder:
    """记录调用的上游编码器替身，不依赖真实 HSTU。"""

    def __init__(
        self,
        embedding_dim: int = 4,
        encoded: Any = None,
        similarity_result: Any = None,
    ) -> None:
        self.embedding_dim = embedding_dim
        self.encoded = encoded
        self.similarity_result = similarity_result
        self.embedding_calls: list = []
        self.encode_calls: list = []
        self.similarity_calls: list = []

    def get_item_embeddings(self, ids: torch.Tensor) -> torch.Tensor:
        self.embedding_calls.append(ids)
        return torch.full(
            (*ids.shape, self.embedding_dim),
            0.5,
            dtype=torch.float32,
        )

    def encode(self, *, past_lengths, past_ids, past_embeddings, past_payloads):
        self.encode_calls.append(
            {
                "past_lengths": past_lengths,
                "past_ids": past_ids,
                "past_embeddings": past_embeddings,
                "past_payloads": past_payloads,
            },
        )
        if self.encoded is not None:
            return self.encoded
        return torch.zeros((past_ids.size(0), self.embedding_dim))

    def similarity_fn(self, *, query_embeddings, item_ids, item_embeddings):
        self.similarity_calls.append(
            {
                "query_embeddings": query_embeddings,
                "item_ids": item_ids,
                "item_embeddings": item_embeddings,
            },
        )
        if self.similarity_result is not None:
            return self.similarity_result
        logits = torch.zeros((item_ids.size(0), item_ids.size(1)))
        return logits, {"norm": torch.ones(item_ids.size(0))}


class Recorder:
    """记录构造参数的可调用替身，调用后返回自身。"""

    def __init__(self) -> None:
        self.kwargs: dict | None = None

    def __call__(self, **kwargs: Any) -> "Recorder":
        self.kwargs = kwargs
        return self


def make_config(**overrides: Any) -> HSTUConfig:
    parameters = {
        "model_type": "hstu",
        "role": "student",
        "upstream_commit": "a" * 40,
        "config_version": "test-v1",
        "max_sequence_len": 4,
        "max_output_len": 0,
        "num_blocks": 1,
        "num_heads": 1,
        "embedding_dim": 4,
        "dqk": 4,
        "dv": 4,
        "num_embeddings": 128,
        "padding_idx": 0,
        "normalization": "softmax_rel_bias",
        "linear_config": "uvqk",
        "linear_activation": "none",
        "linear_dropout_rate": 0.0,
        "attn_dropout_rate": 0.0,
        "enable_relative_attention_bias": False,
        "concat_ua": False,
        "input_dropout_rate": 0.0,
        "user_embedding_norm": "l2_norm",
        "output_norm_eps": 1e-6,
        "compute_dtype": "float32",
        "verbose": False,
        "precision_mode": False,
    }
    parameters.update(overrides)
    return HSTUConfig(**parameters)


def make_adapter(encoder: Any = None, **config_overrides: Any) -> HSTUAdapter:
    if encoder is None:
        encoder = StubEncoder()
    return HSTUAdapter(encoder=encoder, config=make_config(**config_overrides))


def make_history(
    item_ids: Any = ((1, 2), (3, 4)),
    padding_mask: Any = ((False, False), (False, True)),
) -> types.HistoryBatch:
    rows = [list(row) for row in item_ids]
    batch_size = len(rows)
    sequence_length = len(rows[0])
    return types.HistoryBatch(
        item_ids=torch.tensor(rows, dtype=torch.int64),
        event_times=torch.arange(
            1,
            batch_size * sequence_length + 1,
            dtype=torch.int64,
        ).reshape(batch_size, sequence_length),
        padding_mask=torch.tensor(padding_mask, dtype=torch.bool),
        labels=torch.zeros((batch_size, sequence_length), dtype=torch.float32),
        history_hashes=tuple(f"history-{index}" for index in range(batch_size)),
    )


def make_candidates() -> torch.Tensor:
    return torch.tensor([[5, 6, 7], [8, 9, 10]], dtype=torch.int64)


def test_to_hstu_inputs_right_pads_to_model_width() -> None:
    adapter = make_adapter()
    history = make_history()

    inputs = adapter.to_hstu_inputs(history)

    assert inputs.past_ids.shape == (2, 4)
    assert inputs.past_ids.tolist() == [[1, 2, 0, 0], [3, 4, 0, 0]]
    assert inputs.past_lengths.tolist() == [2, 1]
    assert inputs.past_payloads["event_times"].shape == (2, 4)
    assert inputs.past_payloads["event_times"][0].tolist() == [1, 2, 0, 0]
    assert inputs.past_payloads["event_times"][1].tolist() == [3, 4, 0, 0]
    assert inputs.past_payloads["labels"].shape == (2, 4)
    assert inputs.past_embeddings.shape == (2, 4, 4)
    # get_item_embeddings 必须接收补齐后的物品序列。
    assert torch.equal(adapter.official_hstu.embedding_calls[-1], inputs.past_ids)


def test_to_hstu_inputs_skips_padding_when_width_matches() -> None:
    adapter = make_adapter()
    history = make_history(
        item_ids=((1, 2, 3, 4), (5, 6, 7, 8)),
        padding_mask=((False,) * 4, (False,) * 4),
    )

    inputs = adapter.to_hstu_inputs(history)

    assert inputs.past_ids is history.item_ids
    assert inputs.past_lengths.tolist() == [4, 4]


def test_to_hstu_inputs_rejects_overlong_history() -> None:
    adapter = make_adapter()
    history = make_history(
        item_ids=((1, 2, 3, 4, 5), (6, 7, 8, 9, 10)),
        padding_mask=((False,) * 5, (False,) * 5),
    )

    with pytest.raises(ContractError, match="历史长度超过模型 max_sequence_len"):
        adapter.to_hstu_inputs(history)


def test_to_hstu_inputs_rejects_empty_valid_history() -> None:
    adapter = make_adapter()
    history = make_history(padding_mask=((True, True), (True, True)))

    with pytest.raises(ContractError, match="至少一个有效历史事件"):
        adapter.to_hstu_inputs(history)


def test_encode_history_delegates_to_encoder() -> None:
    adapter = make_adapter()
    history = make_history()

    encoded = adapter.encode_history(history)

    assert encoded.shape == (2, 4)
    call = adapter.official_hstu.encode_calls[0]
    assert call["past_lengths"].tolist() == [2, 1]
    assert set(call["past_payloads"]) == {"event_times", "labels"}


@pytest.mark.parametrize(
    "encoded",
    [torch.zeros(2, 3), torch.zeros(2, 4, 1), "not-a-tensor"],
)
def test_encode_history_rejects_invalid_encoded_shape(encoded: Any) -> None:
    adapter = make_adapter(encoder=StubEncoder(encoded=encoded))

    with pytest.raises(ContractError, match="上游 HSTU.encode"):
        adapter.encode_history(make_history())


def test_forward_returns_model_output() -> None:
    adapter = make_adapter()
    history = make_history()
    candidates = make_candidates()

    output = adapter(history, candidates)

    assert isinstance(output, types.ModelOutput)
    assert output.candidate_logits.shape == (2, 3)
    assert output.history_vector.shape == (2, 4)
    assert set(output.extras) == {"norm"}
    similarity_call = adapter.official_hstu.similarity_calls[0]
    assert torch.equal(similarity_call["item_ids"], candidates)
    assert similarity_call["item_embeddings"].shape == (2, 3, 4)


def test_score_candidates_returns_logits() -> None:
    adapter = make_adapter()

    logits = adapter.score_candidates(make_history(), make_candidates())

    assert logits.shape == (2, 3)


@pytest.mark.parametrize(
    "candidates",
    [
        [[5, 6], [7, 8]],
        torch.tensor([5, 6], dtype=torch.int64),
        torch.zeros((3, 2), dtype=torch.int64),
        torch.zeros((2, 0), dtype=torch.int64),
    ],
)
def test_forward_rejects_invalid_candidates(candidates: Any) -> None:
    adapter = make_adapter()

    with pytest.raises(ContractError, match="candidate_ids"):
        adapter(make_history(), candidates)


def test_forward_rejects_non_tuple_similarity_result() -> None:
    adapter = make_adapter(encoder=StubEncoder(similarity_result="bad"))

    with pytest.raises(ContractError, match=r"\(logits, extras\)"):
        adapter(make_history(), make_candidates())


def test_forward_rejects_invalid_logits_shape() -> None:
    result = (torch.zeros(2, 2), {})
    adapter = make_adapter(encoder=StubEncoder(similarity_result=result))

    with pytest.raises(ContractError, match="候选 logits 必须为"):
        adapter(make_history(), make_candidates())


@pytest.mark.parametrize(
    "extras",
    [["not-a-dict"], {"key": 1}],
)
def test_forward_rejects_invalid_extras(extras: Any) -> None:
    result = (torch.zeros(2, 3), extras)
    adapter = make_adapter(encoder=StubEncoder(similarity_result=result))

    with pytest.raises(ContractError, match="extras 必须是 dict"):
        adapter(make_history(), make_candidates())


def patch_upstream_factories(monkeypatch) -> dict:
    recorders = {
        "embedding": Recorder(),
        "preprocessor": Recorder(),
        "l2_postprocessor": Recorder(),
        "layer_postprocessor": Recorder(),
        "similarity": Recorder(),
        "hstu": Recorder(),
    }
    monkeypatch.setattr(adapter_module, "LocalEmbeddingModule", recorders["embedding"])
    monkeypatch.setattr(
        adapter_module,
        "LearnablePositionalEmbeddingInputFeaturesPreprocessor",
        recorders["preprocessor"],
    )
    monkeypatch.setattr(
        adapter_module,
        "L2NormEmbeddingPostprocessor",
        recorders["l2_postprocessor"],
    )
    monkeypatch.setattr(
        adapter_module,
        "LayerNormEmbeddingPostprocessor",
        recorders["layer_postprocessor"],
    )
    monkeypatch.setattr(adapter_module, "DotProductSimilarity", recorders["similarity"])
    monkeypatch.setattr(adapter_module, "HSTU", recorders["hstu"])
    return recorders


@pytest.mark.parametrize(
    ("user_embedding_norm", "selected", "unselected"),
    [
        ("l2_norm", "l2_postprocessor", "layer_postprocessor"),
        ("layer_norm", "layer_postprocessor", "l2_postprocessor"),
    ],
)
def test_build_hstu_assembles_official_modules(
    monkeypatch,
    user_embedding_norm: str,
    selected: str,
    unselected: str,
) -> None:
    recorders = patch_upstream_factories(monkeypatch)
    config = make_config(user_embedding_norm=user_embedding_norm)

    adapter = build_hstu(config)

    assert isinstance(adapter, HSTUAdapter)
    assert adapter.config is config
    assert adapter.official_hstu is recorders["hstu"]
    assert recorders["embedding"].kwargs == {
        "num_items": config.num_embeddings - 1,
        "item_embedding_dim": config.embedding_dim,
    }
    assert recorders["preprocessor"].kwargs == {
        "max_sequence_len": config.max_sequence_len + config.max_output_len,
        "embedding_dim": config.embedding_dim,
        "dropout_rate": config.input_dropout_rate,
    }
    assert recorders[selected].kwargs == {
        "embedding_dim": config.embedding_dim,
        "eps": config.output_norm_eps,
    }
    assert recorders[unselected].kwargs is None
    assert recorders["similarity"].kwargs == {}

    hstu_kwargs = recorders["hstu"].kwargs
    for key, value in config.to_hstu_kwargs().items():
        assert hstu_kwargs[key] == value
    assert hstu_kwargs["embedding_module"] is recorders["embedding"]
    assert hstu_kwargs["similarity_module"] is recorders["similarity"]
    assert hstu_kwargs["input_features_preproc_module"] is recorders["preprocessor"]
    assert hstu_kwargs["output_postproc_module"] is recorders[selected]


def test_build_hstu_accepts_recipe_mapping(monkeypatch) -> None:
    patch_upstream_factories(monkeypatch)
    recipe = {
        field: getattr(make_config(), field)
        for field in HSTUConfig.__dataclass_fields__
    }

    adapter = build_hstu(recipe)

    assert isinstance(adapter.config, HSTUConfig)
    assert adapter.config.model_type == "hstu"
