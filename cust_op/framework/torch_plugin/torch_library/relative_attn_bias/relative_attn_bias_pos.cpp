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
#include <string>
#include <algorithm>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>

#include "../common/pytorch_npu_helper.hpp"
#include "../common/common_utils.h"
using torch::autograd::AutogradContext;
using torch::autograd::Function;
using namespace at;
using namespace std;

Tensor relative_attn_bias_pos_forward(const Tensor& relPosBias, const Tensor& identity,
                                      const at::IntArrayRef pastValidLens)
{
    auto relPosBiasConti = relPosBias.contiguous();
    auto identityConti = identity.contiguous();

    check_tensor_non_empty(relPosBias, "relPosBias");
    check_tensor_non_empty(identity, "identity");

    // 检查NPU设备且设备ID一致
    std::vector<Tensor> tensors = {relPosBias, identity};
    std::vector<std::string> names = {"relPosBias", "identity"};
    check_tensor_npu_device(tensors, names);

    const int64_t bs = pastValidLens.size();
    const int64_t sx2 = relPosBias.size(0);  // relPosBias(2s, 2s)

    at::Tensor rabPosOut = at::zeros({bs, sx2, sx2}, relPosBiasConti.options());

    EXEC_NPU_CMD(aclnnRelativeAttnBiasPos, relPosBiasConti, identityConti, pastValidLens, rabPosOut);
    return rabPosOut;
}

TORCH_LIBRARY_FRAGMENT(mxrec, m)
{
    m.def("relative_attn_bias_pos(Tensor rel_pos_bias, "
          "                       Tensor identity, "
          "                       int[] past_valid_lens"
          "                       ) -> Tensor");
}

TORCH_LIBRARY_IMPL(mxrec, PrivateUse1, m)
{
    m.impl("relative_attn_bias_pos", &relative_attn_bias_pos_forward);
}
