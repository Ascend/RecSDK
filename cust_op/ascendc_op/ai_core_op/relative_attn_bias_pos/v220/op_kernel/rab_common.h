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

#ifndef MXREC_ADD_ONS_RAB_COMMON_H
#define MXREC_ADD_ONS_RAB_COMMON_H

#include "kernel_operator.h"
constexpr int DATA_ALIGN_BYTES = 32;
constexpr int MAX_BATCH_SIZE = 512;
constexpr int NUM_BUFFER = 2;

enum class DataType {
    FP32 = 0,
    FP16 = 1,
    INT32 = 3,
    INT64 = 9
};

struct Args {
    // pos_bias
    GM_ADDR positionBias;
    GM_ADDR identity;
    // out
    GM_ADDR rabPosOut;

    GM_ADDR workspace;
    GM_ADDR tiling;
};
#endif  // MXREC_ADD_ONS_RAB_COMMON_H
