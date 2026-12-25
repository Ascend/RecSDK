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
#include <memory>
#include <string>
#include <vector>

#include "config.h"
#include "golden_io.h"
#include "model_loader.h"

namespace dlrm_infer {

// 一次推理结果
struct InferResult {
    std::vector<float> pred;  // [B,1] 行优先
    double elapsed_ms = 0.0;
};

// 一档对拍报告
struct BatchReport {
    std::string name;
    int64_t B = 0;
    double max_diff = -1.0;
    float threshold = 1e-4f;
    bool pass = false;
    double elapsed_ms = 0.0;
};

// 端到端指标报告（10 万条）
struct MetricReport {
    int64_t n = 0;
    double accuracy = 0.0;
    double auc = 0.0;
    double ref_accuracy = 0.0;
    double ref_auc = 0.0;
    double max_pred_diff = -1.0;
    double threshold_acc = 1e-3;
    double threshold_auc = 1e-3;
    double threshold_pred = 1e-4;
    bool pass_acc = false;  // 逐项判定（打印与总结论同源）
    bool pass_auc = false;
    bool pass_pred = false;
    bool pass = false;  // pass_acc && pass_auc && pass_pred
    double elapsed_ms = 0.0;
};

// 推理服务（C++ / NPU）：
//   构造（加载模型）→ WarmUp → Infer / VerifyGolden
class InferenceService {
public:
    // 加载 NPU 版模型（失败抛异常）
    explicit InferenceService(const Config& cfg);

    // warm_up：B=1 golden 输入 forward + 自检（shape/dtype/精度）
    // threshold<0 时使用 manifest 中的阈值（缺省 cfg_.diff_threshold）；
    // 返回自检报告；cfg.run_warmup=false 时跳过并返回 ok=false
    BatchReport WarmUp(float threshold = -1.0f);

    // 推理：输入为行优先主机内存（dense_x [B,13] f32 / offsets [26,B] i64 /
    // indices [26,B] i64），输出 pred [B,1]；输入非法抛 std::invalid_argument
    InferResult Infer(const std::vector<float>& dense_x, const std::vector<int64_t>& offsets,
                      const std::vector<int64_t>& indices);

    // 各档 golden 对拍；threshold<0 时使用 cfg_.diff_threshold。
    // 返回每档报告（阈值与判定均使用同一 threshold）
    std::vector<BatchReport> VerifyGolden(const std::vector<GoldenBatch>& goldens, float threshold = -1.0f);

    // 端到端指标验证（10 万条）：分批推理 → accuracy/AUC + 与参考对比
    MetricReport VerifyMetric(const MetricData& metric);

    // 全部通过？
    static bool AllPass(const std::vector<BatchReport>& reports);

private:
    Config cfg_;
    std::unique_ptr<AOTIModel> model_;
};

}  // namespace dlrm_infer
