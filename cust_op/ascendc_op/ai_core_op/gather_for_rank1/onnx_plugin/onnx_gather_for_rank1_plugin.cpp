/*
 * Copyright 2025 Huawei Technologies Co., Ltd.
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
Status ParseOnnxParamsGatherForRank1(const ge::Operator& op_src, ge::Operator& op_dest)
{
    return SUCCESS;
}

REGISTER_CUSTOM_OP("GatherForRank1")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::9::GatherForRank1"), ge::AscendString("ai.onnx::10::GatherForRank1"),
                   ge::AscendString("ai.onnx::11::GatherForRank1"), ge::AscendString("ai.onnx::12::GatherForRank1"),
                   ge::AscendString("ai.onnx::13::GatherForRank1"), ge::AscendString("ai.onnx::14::GatherForRank1"),
                   ge::AscendString("ai.onnx::15::GatherForRank1"), ge::AscendString("ai.onnx::17::GatherForRank1")})
    .ParseParamsByOperatorFn(ParseOnnxParamsGatherForRank1)
    .ImplyType(ImplyType::TVM);
}  // namespace domi
