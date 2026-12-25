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

#include <cstdint>
#include <string>
#include <vector>

namespace dlrm_infer {

// 服务配置（命令行参数 → 结构体）
struct Config {
    std::string model_path = "models/dlrm_meta/dlrm/dlrm_aoti_npu.pt2";
    std::string golden_bin_dir = "testdata/golden/bin";
    int64_t device_id = 0;  // 逻辑卡号（相对 ASCEND_RT_VISIBLE_DEVICES）
    float diff_threshold = 1e-4f;
    std::vector<std::string> batches = {"B1", "B32", "B128"};
    bool check_input_range = true;  // 是否校验 indices 范围
    bool run_warmup = true;
    bool run_verify = true;       // 对拍并输出报告
    bool verify_metric = true;    // 端到端指标（10 万条）验证
    int64_t metric_batch = 1024;  // 端到端验证的分批大小
    std::string metric_dir = "testdata/golden/metric";
    std::string counts_path =  // 索引范围校验用（可选）
        "models/dlrm_meta/dlrm/input/train_fea_count.npz";
};

// 命令行解析结果
enum class ParseStatus {
    kOk,     // 解析完成
    kHelp,   // 命中 -h/--help，帮助已打印，调用方应正常退出（0）
    kError,  // 参数错误，错误信息已输出到 stderr，调用方应报错退出（2）
};

// 解析 CLI；kError 时错误已输出到 stderr，kHelp 时帮助已输出到 stdout
ParseStatus ParseArgs(int argc, char** argv, Config& cfg);

}  // namespace dlrm_infer
