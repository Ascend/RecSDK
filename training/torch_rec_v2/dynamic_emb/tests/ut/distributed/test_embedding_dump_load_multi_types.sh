#!/usr/bin/env bash
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"

NUM_EMBEDDING_COLLECTIONS=4
NUM_EMBEDDINGS=1000,1000,1000,1000,1000,1000
MULTI_HOT_SIZES=10,10,10,10,10,10
NUM_GPUS=(1)
OPTIMIZER_TYPE=("adam" "sgd" "adagrad" "rowwise_adagrad")
INCLUDE_OPTIM=("True" "False")
SCORE_STRATEGY=("timestamp" "lfu" "step")

for num_gpus in ${NUM_GPUS[@]}; do
  for optimizer_type in ${OPTIMIZER_TYPE[@]}; do
    for include_optim in ${INCLUDE_OPTIM[@]}; do
      for score_strategy in ${SCORE_STRATEGY[@]}; do
        echo "num_gpus: $num_gpus, optimizer_type: $optimizer_type, include_optim: $include_optim, score_strategy: $score_strategy"
        torchrun \
          --nnodes 1 \
          --nproc_per_node $num_gpus \
          "${SCRIPT_DIR}/test_embedding_dump_load_multi_types.py" \
          --optimizer-type ${optimizer_type} \
          --score-strategy ${score_strategy} \
          --mode "dump" \
          --optim ${include_optim} \
          --save-path "debug_weight_${optimizer_type}_${num_gpus}_${include_optim}_${score_strategy}" \
          --num-embedding-collections $NUM_EMBEDDING_COLLECTIONS \
          --num-embeddings $NUM_EMBEDDINGS \
          --multi-hot-sizes $MULTI_HOT_SIZES \
          --embedding-dim 16 || exit 1
      done
    done
  done
done

for num_load_gpus in ${NUM_GPUS[@]}; do
  for num_dump_gpus in ${NUM_GPUS[@]}; do
    for optimizer_type in ${OPTIMIZER_TYPE[@]}; do
      for include_optim in ${INCLUDE_OPTIM[@]}; do
        for score_strategy in ${SCORE_STRATEGY[@]}; do
          echo "num_load_gpus: $num_load_gpus, num_dump_gpus: $num_dump_gpus, optimizer_type: $optimizer_type, include_optim: $include_optim, score_strategy: $score_strategy"
          torchrun \
            --nnodes 1 \
            --nproc_per_node $num_load_gpus \
            "${SCRIPT_DIR}/test_embedding_dump_load_multi_types.py" \
            --optimizer-type ${optimizer_type} \
            --score-strategy ${score_strategy} \
            --mode "load" \
            --optim ${include_optim} \
            --save-path "debug_weight_${optimizer_type}_${num_dump_gpus}_${include_optim}_${score_strategy}" \
            --num-embedding-collections $NUM_EMBEDDING_COLLECTIONS \
            --num-embeddings $NUM_EMBEDDINGS \
            --multi-hot-sizes $MULTI_HOT_SIZES \
            --embedding-dim 16 || exit 1
        done
      done
    done
  done
done
