/*
 * Copyright 2025-2026 Huawei Technologies Co., Ltd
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
#include "disentangle_attention.h"

template <typename T>
__aicore__ inline void InvokeImpl(const KernelArgs& kernel_args)
{
    TPipe t_pipe;
    T kernel;
    GET_TILING_DATA(tiling_data, kernel_args.tiling);
    REGIST_MATMUL_OBJ(&t_pipe, GetSysWorkSpacePtr(), kernel.P2C_MM, &tiling_data.MM, kernel.C2P_MM, &tiling_data.MM,
                      kernel.QK_MM, &tiling_data.QK_MM, kernel.SV_MM, &tiling_data.SV_MM);

    kernel.init(kernel_args, tiling_data, &t_pipe);
    kernel.process();
}

extern "C" __global__ __aicore__ void disentangle_attention(GM_ADDR query_layer, GM_ADDR key_layer, GM_ADDR value_layer,
                                                            GM_ADDR pos_key_layer, GM_ADDR pos_query_layer,
                                                            GM_ADDR relative_pos, GM_ADDR atten_mask,
                                                            GM_ADDR atten_outputs,  // output 0
                                                            GM_ADDR atten_probs,    // output 1
                                                            GM_ADDR atten_weights,  // output 2
                                                            GM_ADDR workspace, GM_ADDR tiling)
{
    KernelArgs kernel_args = {query_layer, key_layer,     value_layer, pos_key_layer, pos_query_layer, relative_pos,
                              atten_mask,  atten_outputs, atten_probs, atten_weights, workspace,       tiling};

    if (TILING_KEY_IS(0)) {  // only c2p mode
        InvokeImpl<DisentangleAttention<DTYPE_QUERY_LAYER, true, false>>(kernel_args);
    } else if (TILING_KEY_IS(1)) {  // only p2c mode
        InvokeImpl<DisentangleAttention<DTYPE_QUERY_LAYER, false, true>>(kernel_args);
    } else if (TILING_KEY_IS(2)) {  // c2p + p2c mode
        InvokeImpl<DisentangleAttention<DTYPE_QUERY_LAYER, true, true>>(kernel_args);
    }
}
