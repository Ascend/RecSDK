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

#ifndef DISENTANGLE_ATTENTION_TILING_H
#define DISENTANGLE_ATTENTION_TILING_H

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(DisentangleAttentionTilingData)
TILING_DATA_FIELD_DEF(uint32_t, batchSize);
TILING_DATA_FIELD_DEF(uint32_t, headNum);
TILING_DATA_FIELD_DEF(uint32_t, seqLen);
TILING_DATA_FIELD_DEF(uint32_t, headDim);
TILING_DATA_FIELD_DEF(uint32_t, useCoreNum);  // 实际使用的aiv corenum
TILING_DATA_FIELD_DEF(uint32_t, aivCoreNum);  // 最大可使用的aiv corenum
TILING_DATA_FIELD_DEF(uint32_t, splitNextCoreAccSN);
TILING_DATA_FIELD_DEF(uint32_t, splitPrevCoreAccSN);
TILING_DATA_FIELD_DEF(uint32_t, splitCoreIdx);
TILING_DATA_FIELD_DEF(uint32_t, accS);  // 基本加速块的大小
TILING_DATA_FIELD_DEF(float, scoreScale);
TILING_DATA_FIELD_DEF_STRUCT(SoftMaxTiling, SFT);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, QK_MM);  // 矩阵乘 [acc_s, d] * [acc_s ,d](transpose)
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, MM);     // 矩阵乘 [acc_s, d] * [d, 2 * acc_s]
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, SV_MM);  // 矩阵乘 [acc_s, acc_s] * [acc_s, d]
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(DisentangleAttention, DisentangleAttentionTilingData)
}  // namespace optiling

#endif
