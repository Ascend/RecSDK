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

#include "precision_check.h"

#include <cmath>
#include <iomanip>
#include <iostream>

namespace dlrm_infer {

namespace {

const char* PassText(bool pass)
{
    return pass ? "PASS" : "FAIL";
}

}  // namespace

bool PrintReports(const std::vector<BatchReport>& reports)
{
    std::cout << "\n==================== 精度对拍报告 ====================\n"
              << std::left << std::setw(8) << "档位" << std::setw(8) << "B" << std::setw(16) << "max|diff|"
              << std::setw(12) << "阈值" << std::setw(6) << "耗时(ms)"
              << "结果\n";
    bool all = true;
    for (const auto& r : reports) {
        std::cout << std::left << std::setw(8) << r.name << std::setw(8) << r.B << std::scientific
                  << std::setprecision(3) << std::setw(16) << r.max_diff << std::setprecision(1) << std::setw(12)
                  << r.threshold << std::fixed << std::setprecision(2) << std::setw(6) << r.elapsed_ms
                  << PassText(r.pass) << '\n';
        all = all && r.pass;
    }
    std::cout << "======================================================\n"
              << "总体结果: " << (all ? "全部通过 ✓" : "存在失败 ✗") << '\n';
    return all;
}

bool PrintMetricReport(const MetricReport& r)
{
    std::cout << "\n============= 端到端指标报告（10 万条）=============\n"
              << "样本数      : " << r.n << '\n';
    std::cout << "accuracy    : " << std::fixed << std::setprecision(5) << r.accuracy << "（参考 " << r.ref_accuracy
              << "，阈值 " << std::scientific << std::setprecision(1) << r.threshold_acc << "）" << PassText(r.pass_acc)
              << '\n';
    std::cout << "AUC         : " << std::fixed << std::setprecision(5) << r.auc << "（参考 " << r.ref_auc << "，阈值 "
              << std::scientific << std::setprecision(1) << r.threshold_auc << "）" << PassText(r.pass_auc) << '\n';
    std::cout << "max|pred-ref|: " << std::scientific << std::setprecision(3) << r.max_pred_diff << "（阈值 "
              << std::setprecision(1) << r.threshold_pred << "）" << PassText(r.pass_pred) << '\n';
    std::cout << "耗时        : " << std::fixed << std::setprecision(1) << r.elapsed_ms << " ms\n"
              << "端到端结果  : " << (r.pass ? "全部通过 ✓" : "存在失败 ✗") << '\n';
    return r.pass;
}

}  // namespace dlrm_infer
