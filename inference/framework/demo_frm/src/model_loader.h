/*
 * Copyright 2026 Huawei Technologies Co., Ltd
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

#pragma once

#include <memory>
#include <string>
#include <vector>

// libtorch（torch 2.10.0+cpu）
#include <torch/torch.h>

// AOTI C++ 加载器（Python aoti_load_package 的底层实现，位于 libtorch_cpu.so）
// 注：头文件路径在实现阶段于容器内最终确认（见 README「环境确认」）
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

namespace dlrm_infer {

// NPU 版 AOTI 模型句柄
struct AOTIModel {
    std::unique_ptr<torch::inductor::AOTIModelPackageLoader> loader;
    std::string device_str;  // "npu:<id>"
    int64_t device_id = 0;
};

class ModelLoader {
public:
    // 加载 NPU 版 .pt2；device_id 非法抛 std::invalid_argument，加载失败抛
    // std::runtime_error（含明确信息）
    static std::unique_ptr<AOTIModel> Load(const std::string& package_path, int64_t device_id);
};

}  // namespace dlrm_infer
