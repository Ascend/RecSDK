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
# ==============================================================================
"""SGD dynamic embedding optimizer update tests."""

import pytest
import torch

from optimizer_update_test_utils import (
    run_sgd_fused_hybrid_test,
    run_sgd_fused_test,
    run_sgd_pointer_hybrid_test,
    run_sgd_pointer_test,
    run_sgd_table_test,
)

# ---------------------------------------------------------------------------
# SGD parametrization
# ---------------------------------------------------------------------------
_SGD_POINTER_BATCH = [1, 1024, 4096, 8192, 10240, 102400]
_SGD_POINTER_DIM = [1, 2, 8, 64, 128, 256, 512, 1024, 31, 1023]
_SGD_TABLE_BATCH = [1, 1024, 4096, 102400]
_SGD_TABLE_DIM = [1, 2, 8, 64, 128, 31, 1023]
_SGD_FUSED_BATCH = [1, 1024, 4096, 8192]
_SGD_FUSED_DIM = [1, 2, 8, 64, 128, 256, 31, 1023]
_SGD_LR = [0.001, 0.01, 0.1]
_SGD_LR_TABLE = [0.001, 0.01]
_SGD_ITER = [10, 100]
_SGD_ALL_DTYPES = [torch.float32, torch.float16, torch.bfloat16]


@pytest.mark.parametrize("device", [0])
@pytest.mark.parametrize("batch_size", _SGD_POINTER_BATCH)
@pytest.mark.parametrize("embedding_dim", _SGD_POINTER_DIM)
@pytest.mark.parametrize("lr", _SGD_LR)
@pytest.mark.parametrize("iter_num", _SGD_ITER)
@pytest.mark.parametrize("grad_type", _SGD_ALL_DTYPES)
def test_dynamic_emb_sgd_with_pointer(device, batch_size, embedding_dim, lr, iter_num, grad_type):
    run_sgd_pointer_test(device, batch_size, embedding_dim, lr, iter_num, grad_type)


@pytest.mark.parametrize("device", [0])
@pytest.mark.parametrize("batch_size", _SGD_TABLE_BATCH)
@pytest.mark.parametrize("embedding_dim", _SGD_TABLE_DIM)
@pytest.mark.parametrize("lr", _SGD_LR_TABLE)
@pytest.mark.parametrize("iter_num", _SGD_ITER)
@pytest.mark.parametrize("grad_type", _SGD_ALL_DTYPES)
def test_dynamic_emb_sgd_with_table(device, batch_size, embedding_dim, lr, iter_num, grad_type):
    run_sgd_table_test(device, batch_size, embedding_dim, lr, iter_num, grad_type)


@pytest.mark.parametrize("device", [0])
@pytest.mark.parametrize("batch_size", _SGD_FUSED_BATCH)
@pytest.mark.parametrize("embedding_dim", _SGD_FUSED_DIM)
@pytest.mark.parametrize("lr", _SGD_LR)
@pytest.mark.parametrize("iter_num", _SGD_ITER)
@pytest.mark.parametrize("grad_type", _SGD_ALL_DTYPES)
def test_dynamic_emb_sgd_fused(device, batch_size, embedding_dim, lr, iter_num, grad_type):
    run_sgd_fused_test(device, batch_size, embedding_dim, lr, iter_num, grad_type)


@pytest.mark.parametrize("device", [0])
@pytest.mark.parametrize("batch_size", _SGD_POINTER_BATCH)
@pytest.mark.parametrize("embedding_dim", _SGD_POINTER_DIM)
@pytest.mark.parametrize("lr", _SGD_LR)
@pytest.mark.parametrize("iter_num", _SGD_ITER)
@pytest.mark.parametrize("grad_type", _SGD_ALL_DTYPES)
def test_dynamic_emb_sgd_with_pointer_hybrid(device, batch_size, embedding_dim, lr, iter_num, grad_type):
    run_sgd_pointer_hybrid_test(device, batch_size, embedding_dim, lr, iter_num, grad_type)


@pytest.mark.parametrize("device", [0])
@pytest.mark.parametrize(("batch_size", "num_hit_rows"), [(6, 3)])
@pytest.mark.parametrize("embedding_dim", [128])
@pytest.mark.parametrize("lr", [0.25])
@pytest.mark.parametrize("iter_num", [1])
@pytest.mark.parametrize("grad_type", [torch.float32])
def test_dynamic_emb_sgd_with_pointer_hybrid_skips_null_rows(
    device, batch_size, embedding_dim, lr, iter_num, grad_type, num_hit_rows
):
    run_sgd_pointer_hybrid_test(device, batch_size, embedding_dim, lr, iter_num, grad_type, num_hit_rows=num_hit_rows)


@pytest.mark.parametrize("device", [0])
@pytest.mark.parametrize("batch_size", _SGD_FUSED_BATCH)
@pytest.mark.parametrize("embedding_dim", _SGD_FUSED_DIM)
@pytest.mark.parametrize("lr", _SGD_LR)
@pytest.mark.parametrize("iter_num", _SGD_ITER)
@pytest.mark.parametrize("grad_type", _SGD_ALL_DTYPES)
def test_dynamic_emb_sgd_fused_hybrid(device, batch_size, embedding_dim, lr, iter_num, grad_type):
    run_sgd_fused_hybrid_test(device, batch_size, embedding_dim, lr, iter_num, grad_type)
