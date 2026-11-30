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

#include "graph/operator.h"
#include "register/register.h"
#include "json.hpp"

using namespace ge;
using json = nlohmann::json;

namespace domi {
Status ParseOnnxParamsHstuDenseForwardFuxi(const ge::Operator& op_src, ge::Operator& op_dest)
{
    // trans op_src to op_dest
    AscendString attrs_string;
    float siluScale = 1.0;
    int32_t maxSeqLen = 768;
    int32_t maskType = 3;
    if (ge::GRAPH_SUCCESS == op_src.GetAttr("attribute", attrs_string)) {
        json attrs = json::parse(attrs_string.GetString());
        for (json attr : attrs["attribute"]) {
            if (attr["name"] == "maxSeqLen" || attr["name"] == "max_seq_len") {
                maxSeqLen = attr["i"];
            } else if (attr["name"] == "siluScale" || attr["name"] == "silu_scale") {
                siluScale = attr["f"];
            }
        }
    }

    op_dest.SetAttr("maskType", maskType);
    op_dest.SetAttr("max_seq_len", maxSeqLen);
    op_dest.SetAttr("silu_scale", siluScale);
    op_dest.SetAttr("layout", "normal");
    return SUCCESS;
}

REGISTER_CUSTOM_OP("HstuDenseForwardFuxi")
    .FrameworkType(ONNX)
    .OriginOpType(
        {ge::AscendString("ai.onnx::9::HstuDenseForwardFuxi"), ge::AscendString("ai.onnx::10::HstuDenseForwardFuxi"),
         ge::AscendString("ai.onnx::11::HstuDenseForwardFuxi"), ge::AscendString("ai.onnx::12::HstuDenseForwardFuxi"),
         ge::AscendString("ai.onnx::13::HstuDenseForwardFuxi"), ge::AscendString("ai.onnx::14::HstuDenseForwardFuxi"),
         ge::AscendString("ai.onnx::15::HstuDenseForwardFuxi"), ge::AscendString("ai.onnx::17::HstuDenseForwardFuxi")})
    .ParseParamsByOperatorFn(ParseOnnxParamsHstuDenseForwardFuxi)
    .ImplyType(ImplyType::TVM);
}  // namespace domi
