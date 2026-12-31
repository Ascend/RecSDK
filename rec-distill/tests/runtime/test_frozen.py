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

"""rec_distill.runtime.frozen 的最小粒度参数化单元测试。"""

from typing import Any
from dataclasses import asdict
from unittest.mock import Mock

import torch
import pytest
from torch import nn

from rec_distill.core import types
from rec_distill.core.errors import ContractError
from rec_distill.core.hashing import canonical_hash
from rec_distill.runtime.training.checkpoints import TeacherCheckpoint
from rec_distill.runtime.frozen import FrozenTeacher, make_teacher_score_fn


class ToyTeacherModel(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        self.config = config
        self.weight = nn.Parameter(torch.tensor([2.0], dtype=torch.float32))

    def forward(self, history, candidate_ids):
        return types.ModelOutput(
            candidate_logits=candidate_ids.to(dtype=torch.float64) * self.weight,
            history_vector=history.item_ids.float(),
        )

    def encode_history(self, history):
        return history.item_ids.to(dtype=torch.float64) * self.weight


class RecordingScorer:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits
        self.history = None
        self.candidate_ids = None

    def score_candidates(self, history, candidate_ids):
        self.history = history
        self.candidate_ids = candidate_ids
        return self.logits


def make_checkpoint(kind="frozen"):
    return TeacherCheckpoint(
        path="frozen.pt",
        sha256="a" * 64,
        kind=kind,
        teacher_version="teacher-v1",
        epoch=1,
        global_step=10,
        validation_loss=0.1,
        train_start=0,
        train_end=5,
        label_cutoff=8,
        code_version="test",
        config_sha256="b" * 64,
        full_item_pool_sha256="c" * 64,
    )


def make_history_row(item_ids=None, event_times=None, labels=None):
    return {
        "history_item_ids": [1, 2, 3] if item_ids is None else item_ids,
        "history_event_times": [10, 20, 30] if event_times is None else event_times,
        "history_labels": [0.0, 0.0, 1.0] if labels is None else labels,
    }


@pytest.mark.parametrize("kind", ["last", "best"])
def test_frozen_teacher_rejects_non_frozen_checkpoint(backend, hstu_config_factory, kind):
    model = ToyTeacherModel(hstu_config_factory(role="teacher"))

    with pytest.raises(ContractError, match="要求 frozen checkpoint"):
        FrozenTeacher(
            model=model,
            backend=backend,
            checkpoint=make_checkpoint(kind),
        )


@pytest.mark.parametrize("initial_training", [True, False])
def test_frozen_teacher_disables_training_and_gradients(
    backend,
    hstu_config_factory,
    initial_training,
):
    model = ToyTeacherModel(hstu_config_factory(role="teacher"))
    model.train(initial_training)

    teacher = FrozenTeacher(
        model=model,
        backend=backend,
        checkpoint=make_checkpoint(),
    )

    assert teacher.training is False
    assert model.training is False
    assert teacher.checkpoint == make_checkpoint()
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert teacher.is_frozen is True


@pytest.mark.parametrize("mode", [True, False])
def test_frozen_teacher_only_allows_disabling_training_mode(
    backend,
    hstu_config_factory,
    mode,
):
    teacher = FrozenTeacher(
        model=ToyTeacherModel(hstu_config_factory(role="teacher")),
        backend=backend,
        checkpoint=make_checkpoint(),
    )

    if mode:
        with pytest.raises(ContractError, match="不能切换到训练模式"):
            teacher.train(mode)
    else:
        assert teacher.train(mode) is teacher
        assert teacher.training is False


@pytest.mark.parametrize(
    ("model_training", "requires_grad", "expected"),
    [
        pytest.param(False, False, True, id="frozen"),
        pytest.param(True, False, False, id="training"),
        pytest.param(False, True, False, id="grad-enabled"),
        pytest.param(True, True, False, id="training-and-grad"),
    ],
)
def test_is_frozen_reflects_model_mode_and_all_parameters(
    backend,
    hstu_config_factory,
    model_training,
    requires_grad,
    expected,
):
    teacher = FrozenTeacher(
        model=ToyTeacherModel(hstu_config_factory(role="teacher")),
        backend=backend,
        checkpoint=make_checkpoint(),
    )
    teacher._model.train(model_training)
    for parameter in teacher._model.parameters():
        parameter.requires_grad_(requires_grad)

    assert teacher.is_frozen is expected


@pytest.mark.parametrize("weight", [1.5, 3.0])
def test_from_store_restores_matching_model_configuration_and_weights(
    backend,
    hstu_config_factory,
    weight,
):
    model = ToyTeacherModel(hstu_config_factory(role="teacher"))
    with torch.no_grad():
        model.weight.fill_(weight)
    checkpoint = make_checkpoint()
    store = Mock()
    store.read_info.return_value = checkpoint
    store.load_payload.return_value = {
        "model_config": asdict(model.config),
        "model_state_dict": {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
        },
    }
    with torch.no_grad():
        model.weight.zero_()

    teacher = FrozenTeacher.from_store(
        model=model,
        backend=backend,
        store=store,
    )

    store.read_info.assert_called_once_with("frozen")
    store.load_payload.assert_called_once_with(checkpoint)
    assert isinstance(teacher, FrozenTeacher)
    assert teacher.checkpoint == checkpoint
    assert teacher._model is model
    assert model.weight.item() == pytest.approx(weight)
    assert teacher.is_frozen is True


@pytest.mark.parametrize("changed_field", ["max_sequence_len", "embedding_dim"])
def test_from_store_rejects_model_configuration_mismatch(
    backend,
    hstu_config_factory,
    changed_field,
):
    model = ToyTeacherModel(hstu_config_factory(role="teacher"))
    payload_config = asdict(model.config)
    payload_config[changed_field] += 1
    store = Mock()
    store.read_info.return_value = make_checkpoint()
    store.load_payload.return_value = {
        "model_config": payload_config,
        "model_state_dict": model.state_dict(),
    }
    model.load_state_dict = Mock()

    with pytest.raises(ContractError, match="模型结构"):
        FrozenTeacher.from_store(model=model, backend=backend, store=store)

    model.load_state_dict.assert_not_called()


@pytest.mark.parametrize("candidate_ids", [torch.tensor([[1, 2]]), torch.tensor([[3, 4], [5, 6]])])
def test_forward_returns_detached_fp32_candidate_logits(
    backend,
    history_factory,
    hstu_config_factory,
    candidate_ids,
):
    model = ToyTeacherModel(hstu_config_factory(role="teacher"))
    teacher = FrozenTeacher(
        model=model,
        backend=backend,
        checkpoint=make_checkpoint(),
    )
    history = history_factory(
        item_ids=tuple((index + 1,) for index in range(candidate_ids.shape[0]))
    )

    output = teacher.forward(history, candidate_ids)

    assert isinstance(output, types.ModelOutput)
    assert output.candidate_logits.dtype == torch.float32
    assert output.candidate_logits.requires_grad is False
    torch.testing.assert_close(
        output.candidate_logits,
        candidate_ids.float() * 2.0,
    )
    torch.testing.assert_close(
        teacher.score_candidates(history, candidate_ids),
        output.candidate_logits,
    )


@pytest.mark.parametrize("item_ids", [((1, 2),), ((3, 4), (5, 6))])
def test_encode_history_uses_no_grad_and_preserves_batch(
    backend,
    history_factory,
    hstu_config_factory,
    item_ids,
):
    teacher = FrozenTeacher(
        model=ToyTeacherModel(hstu_config_factory(role="teacher")),
        backend=backend,
        checkpoint=make_checkpoint(),
    )
    history = history_factory(item_ids=item_ids)

    encoded = teacher.encode_history(history)

    assert encoded.shape == history.item_ids.shape
    assert encoded.requires_grad is False
    torch.testing.assert_close(
        encoded,
        history.item_ids.to(dtype=torch.float64) * 2.0,
    )


@pytest.mark.parametrize("max_history_length", [0, -1, 1.5, True, "2"])
def test_make_teacher_score_fn_validates_max_history_length(max_history_length):
    with pytest.raises(ValueError, match="max_history_length"):
        make_teacher_score_fn(
            RecordingScorer(torch.zeros((1, 1))),
            max_history_length=max_history_length,
        )


@pytest.mark.parametrize("inputs", [([], [], [])])
def test_teacher_score_fn_returns_empty_list_for_empty_batch(inputs):
    score_fn = make_teacher_score_fn(
        RecordingScorer(torch.zeros((0, 0))),
        max_history_length=2,
    )

    assert score_fn(*inputs) == []


@pytest.mark.parametrize("max_history_length", [2, 3])
def test_teacher_score_fn_truncates_pads_hashes_and_returns_raw_logits(max_history_length):
    scorer = RecordingScorer(
        torch.tensor([[0.1, 0.2], [0.3, 0.4]], dtype=torch.float64)
    )
    score_fn = make_teacher_score_fn(
        scorer,
        max_history_length=max_history_length,
    )
    histories = [
        make_history_row(),
        make_history_row(item_ids=[4], event_times=[40], labels=[1.0]),
    ]

    result = score_fn(
        [{"ignored": 1}, {}],
        histories,
        [[10, 20], [30, 40]],
    )

    first_items = [1, 2, 3][-max_history_length:]
    first_times = [10, 20, 30][-max_history_length:]
    first_labels = [0.0, 0.0, 1.0][-max_history_length:]
    width = max(len(first_items), 1)
    first_padding = width - len(first_items)
    second_padding = width - 1
    assert scorer.history.item_ids.tolist() == [
        first_items + [0] * first_padding,
        [4] + [0] * second_padding,
    ]
    assert scorer.history.event_times.tolist() == [
        first_times + [0] * first_padding,
        [40] + [0] * second_padding,
    ]
    assert scorer.history.labels.tolist() == [
        first_labels + [0.0] * first_padding,
        [1.0] + [0.0] * second_padding,
    ]
    assert scorer.history.padding_mask.tolist() == [
        [False] * len(first_items) + [True] * first_padding,
        [False] + [True] * second_padding,
    ]
    assert scorer.history.history_hashes == (
        canonical_hash({"item_ids": first_items, "event_times": first_times}),
        canonical_hash({"item_ids": [4], "event_times": [40]}),
    )
    assert scorer.candidate_ids.dtype == torch.int64
    assert scorer.candidate_ids.tolist() == [[10, 20], [30, 40]]
    assert isinstance(result, list)
    torch.testing.assert_close(
        torch.tensor(result),
        torch.tensor([[0.1, 0.2], [0.3, 0.4]]),
    )


@pytest.mark.parametrize("lengths", [(1, 2, 1), (1, 1, 2), (2, 1, 1)])
def test_teacher_score_fn_rejects_outer_length_mismatch(lengths):
    score_fn = make_teacher_score_fn(
        RecordingScorer(torch.zeros((1, 2))),
        max_history_length=2,
    )
    events = [{} for _ in range(lengths[0])]
    histories = [make_history_row() for _ in range(lengths[1])]
    candidates = [[10, 20] for _ in range(lengths[2])]

    with pytest.raises(ValueError, match="序列长度不一致"):
        score_fn(events, histories, candidates)


@pytest.mark.parametrize(
    "field",
    ["history_item_ids", "history_event_times", "history_labels"],
)
def test_teacher_score_fn_rejects_inner_history_length_mismatch(field):
    score_fn = make_teacher_score_fn(
        RecordingScorer(torch.zeros((1, 2))),
        max_history_length=2,
    )
    history = make_history_row()
    history[field] = []

    with pytest.raises(ValueError, match="序列长度不一致"):
        score_fn([{}], [history], [[10, 20]])


@pytest.mark.parametrize("max_history_length", [1, 3])
def test_teacher_score_fn_rejects_empty_strict_history(max_history_length):
    score_fn = make_teacher_score_fn(
        RecordingScorer(torch.zeros((1, 2))),
        max_history_length=max_history_length,
    )

    with pytest.raises(ValueError, match="至少一个严格历史事件"):
        score_fn([{}], [make_history_row([], [], [])], [[10, 20]])


@pytest.mark.parametrize(
    ("candidate_rows", "expected_message"),
    [
        pytest.param([[]], "候选不能为空", id="empty"),
        pytest.param([[10, 20], [30]], "候选数量不一致", id="different-count"),
        pytest.param([[10], [20, 30]], "候选数量不一致", id="different-count-reverse"),
    ],
)
def test_teacher_score_fn_rejects_invalid_candidate_rows(candidate_rows, expected_message):
    score_fn = make_teacher_score_fn(
        RecordingScorer(torch.zeros((1, 1))),
        max_history_length=2,
    )
    histories = [make_history_row() for _ in candidate_rows]

    with pytest.raises(ValueError, match=expected_message):
        score_fn([{} for _ in candidate_rows], histories, candidate_rows)


@pytest.mark.parametrize("logits_shape", [(1, 2), (2, 1), (2, 3)])
def test_teacher_score_fn_rejects_wrong_logits_shape(logits_shape):
    scorer = RecordingScorer(torch.zeros(logits_shape))
    score_fn = make_teacher_score_fn(scorer, max_history_length=2)
    histories = [make_history_row(), make_history_row()]

    with pytest.raises(ValueError, match="教师评分形状错误"):
        score_fn([{}, {}], histories, [[10, 20], [30, 40]])


@pytest.mark.parametrize(
    "history",
    [
        make_history_row(item_ids=["1", "2"], event_times=["3", "4"], labels=["0", "1"]),
        make_history_row(item_ids=[1.0, 2.0], event_times=[3.0, 4.0], labels=[0, 1]),
    ],
)
def test_teacher_score_fn_normalizes_history_scalar_types(history):
    scorer = RecordingScorer(torch.tensor([[0.5, 0.6]]))
    score_fn = make_teacher_score_fn(scorer, max_history_length=2)

    result = score_fn([{}], [history], [[10, 20]])

    assert scorer.history.item_ids.tolist() == [[1, 2]]
    assert scorer.history.event_times.tolist() == [[3, 4]]
    assert scorer.history.labels.tolist() == [[0.0, 1.0]]
    assert result[0][0] == pytest.approx(0.5)
    assert result[0][1] == pytest.approx(0.6)
