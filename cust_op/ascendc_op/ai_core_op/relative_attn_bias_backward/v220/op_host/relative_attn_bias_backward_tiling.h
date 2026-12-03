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

#ifndef MXREC_ADD_ONS_RELATIVE_ATTN_BIAS_TILING_H
#define MXREC_ADD_ONS_RELATIVE_ATTN_BIAS_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RelativeAttnBiasBackwardTilingData)
TILING_DATA_FIELD_DEF(int64_t, s);
TILING_DATA_FIELD_DEF(int64_t, bs);
TILING_DATA_FIELD_DEF(int64_t, timeStride);

TILING_DATA_FIELD_DEF(float, bucketDivisor);
TILING_DATA_FIELD_DEF(int64_t, numBuckets);
TILING_DATA_FIELD_DEF(int64_t, numLayer);

TILING_DATA_FIELD_DEF(int, gradDataType);
TILING_DATA_FIELD_DEF(int, indexDataType);

END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(RelativeAttnBiasBackward, RelativeAttnBiasBackwardTilingData)
}  // namespace optiling
#endif  // MXREC_ADD_ONS_RELATIVE_ATTN_BIAS_TILING_H
