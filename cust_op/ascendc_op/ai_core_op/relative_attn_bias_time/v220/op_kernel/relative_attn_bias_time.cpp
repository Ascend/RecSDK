/*
 * Copyright 2025 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kernel_operator.h"
#include "rab_common.h"
#include "relative_attn_bias_time.h"

extern "C" __global__ __aicore__ void relative_attn_bias_time(GM_ADDR timestamps, GM_ADDR timestampsWeights,
                                                              GM_ADDR rabTimeOut, GM_ADDR bucketTimestampsOut,
                                                              GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    Args args{timestamps, timestampsWeights, rabTimeOut, bucketTimestampsOut, workspace, tiling};
    if (tilingData.tswType == static_cast<int>(DataType::FP32)) {
        RelativeAttnBiasTime<float> kernel;
        kernel.Compute(args);
    } else if (tilingData.tswType == static_cast<int>(DataType::FP16)) {
        RelativeAttnBiasTime<half> kernel;
        kernel.Compute(args);
    }
}
