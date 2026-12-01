#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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

# pylint: disable=duplicate-code,redefined-outer-name,unexpected-keyword-arg

import os
import random

import pytest
import torch
import torch.distributed as dist
import torchrec
from fbgemm_gpu.split_embedding_configs import EmbOptimType, SparseType
from torchrec.distributed.model_parallel import DistributedModelParallel
from torchrec.distributed.planner import Topology
from torchrec.distributed.types import ParameterSharding, ShardingType

from dynamic_emb.distributed.dynamicemb_config import (
    DynamicEmbCheckMode,
    DynamicEmbInitializerArgs,
    DynamicEmbInitializerMode,
    DynamicEmbTableOptions,
)
from dynamic_emb.distributed.embedding import DynamicEmbeddingCollectionSharder
from dynamic_emb.distributed.planner.enumerators import DynamicEmbeddingEnumerator
from dynamic_emb.distributed.planner.planners import (
    DynamicEmbParameterSharding,
    DynamicEmbeddingShardingPlanner,
)
from dynamic_emb.distributed.planner.types import DynamicEmbParameterConstraints


def _setup_single_npu_dist_env() -> None:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29513")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")


@pytest.fixture(scope="module")
def backend_session():
    if not torch.npu.is_available():
        pytest.skip("NPU not available")
    was_initialized = dist.is_initialized()
    if not was_initialized:
        _setup_single_npu_dist_env()
        dist.init_process_group(backend="hccl")
        torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    yield
    if not was_initialized and dist.is_initialized():
        import gc

        gc.collect()
        torch.npu.synchronize()
        dist.destroy_process_group()


def _generate_sparse_feature(
    feature_names,
    num_embeddings,
    batch_size,
    device,
    seed=0,
):
    generator = random.Random(seed)
    indices = []
    lengths = []
    for feature_idx in range(len(feature_names)):
        for _ in range(batch_size):
            bag_size = generator.randint(1, 3)
            lengths.append(bag_size)
            for _ in range(bag_size):
                if feature_idx == 0:
                    indices.append(generator.randint(0, (1 << 40) - 1))
                else:
                    indices.append(generator.randint(0, num_embeddings[feature_idx] - 1))
    return torchrec.KeyedJaggedTensor(
        keys=feature_names,
        values=torch.tensor(indices, dtype=torch.int64, device=device),
        lengths=torch.tensor(lengths, dtype=torch.int64, device=device),
    )


def _find_sharding(table_plans, table_name):
    for name, sharding in table_plans.items():
        if name == table_name or name.endswith("." + table_name):
            return sharding
    raise KeyError(f"sharding for table {table_name} not found in {list(table_plans)}")


def test_mixed_use_dynamicemb_false_fw_bw(backend_session):
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    device = torch.device(f"npu:{local_rank}")

    dim = 8
    batch_size = 16
    num_embeddings = [1024, 1024]
    table_names = ["t_0", "t_1"]
    feature_names = ["f_0", "f_1"]
    eb_configs = [
        torchrec.EmbeddingConfig(
            name=table_names[i],
            embedding_dim=dim,
            num_embeddings=num_embeddings[i],
            feature_names=[feature_names[i]],
        )
        for i in range(len(table_names))
    ]
    ec = torchrec.EmbeddingCollection(device=torch.device("meta"), tables=eb_configs)

    constraints = {
        "t_0": DynamicEmbParameterConstraints(
            sharding_types=[ShardingType.ROW_WISE.value],
            compute_kernels=["fused"],
            use_dynamicemb=True,
            dynamicemb_options=DynamicEmbTableOptions(
                global_hbm_for_values=1024**3,
                initializer_args=DynamicEmbInitializerArgs(mode=DynamicEmbInitializerMode.DEBUG),
                safe_check_mode=DynamicEmbCheckMode.WARNING,
            ),
        ),
        "t_1": DynamicEmbParameterConstraints(
            sharding_types=[ShardingType.ROW_WISE.value],
            compute_kernels=["fused"],
            use_dynamicemb=False,
        ),
    }

    topology = Topology(world_size=world_size, compute_device="npu")
    enumerator = DynamicEmbeddingEnumerator(topology=topology, constraints=constraints)
    planner = DynamicEmbeddingShardingPlanner(
        eb_configs=eb_configs,
        topology=topology,
        constraints=constraints,
        batch_size=batch_size,
        enumerator=enumerator,
        debug=True,
    )
    fused_params = {
        "output_dtype": SparseType.FP32,
        "prefetch_pipeline": False,
        "optimizer": EmbOptimType.EXACT_SGD,
        "learning_rate": 0.01,
    }
    sharder = DynamicEmbeddingCollectionSharder(fused_params=fused_params, use_index_dedup=False)
    plan = planner.collective_plan(ec, [sharder], dist.GroupMember.WORLD)

    table_plans = {}
    for _, module_plan in plan.plan.items():
        table_plans.update(module_plan)
    dynamic_sharding = _find_sharding(table_plans, "t_0")
    standard_sharding = _find_sharding(table_plans, "t_1")
    assert isinstance(dynamic_sharding, DynamicEmbParameterSharding)
    assert isinstance(standard_sharding, ParameterSharding)
    assert not isinstance(standard_sharding, DynamicEmbParameterSharding)
    assert standard_sharding.compute_kernel == "fused"

    model = DistributedModelParallel(
        module=ec,
        device=device,
        sharders=[sharder],
        plan=plan,
    )
    features = _generate_sparse_feature(feature_names, num_embeddings, batch_size, device)
    out = model(features)
    assert set(out.keys()) == set(feature_names)
    for name in feature_names:
        values = out[name].values()
        assert values.shape[1] == dim
        assert values.device.type == "npu"

    loss = torch.cat([out[name].values().float() for name in feature_names], dim=0).sum()
    loss.backward()
    torch.npu.synchronize()
