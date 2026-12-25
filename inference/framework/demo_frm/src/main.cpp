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

// dlrm_infer_service — DLRM AOTI 推理服务（C++ / NPU）
// 流程：模型加载 → warm_up → golden 输入 → forward 推理 → 结果 + 精度校验
#include <Python.h>  // torch_npu AOTI 运行时依赖（见 main() 说明）

#include <exception>
#include <iomanip>
#include <iostream>

#include "config.h"
#include "golden_io.h"
#include "inference_service.h"
#include "model_loader.h"
#include "precision_check.h"

int main(int argc, char** argv)
{
    using namespace dlrm_infer;

    // torch_npu 2.10 的 AOTI 运行时（加载权重常量 → from_blob → PyGILState_Ensure）
    // 要求进程内存在已初始化的 Python 解释器。这里仅做解释器引导（Py_Initialize），
    // 随后立即释放 GIL（PyEval_SaveThread）——本服务不运行任何 Python 代码，
    // 推理逻辑 100% 在 C++ 侧；解释器只作为 torch_npu 运行时的环境依赖。
    Py_Initialize();
    if (!Py_IsInitialized()) {
        std::cerr << "Python 解释器初始化失败（torch_npu AOTI 运行时依赖）\n";
        return 1;
    }
    PyEval_SaveThread();

    Config cfg;
    switch (ParseArgs(argc, argv, cfg)) {
        case ParseStatus::kHelp:
            return 0;
        case ParseStatus::kError:
            return 2;
        case ParseStatus::kOk:
            break;
    }

    try {
        std::cout << "==== DLRM AOTI 推理服务（NPU）====\n"
                  << "模型: " << cfg.model_path << "\n设备: npu:" << cfg.device_id << '\n';

        // ① 模型加载
        InferenceService service(cfg);

        // ③ 黄金用例输入（二进制；manifest 的 threshold 回写到本地变量，
        // 后续 warm_up / 对拍判定与显示均使用该值，保证同源）
        float threshold = cfg.diff_threshold;
        std::vector<GoldenBatch> goldens = LoadGoldenBatches(cfg.golden_bin_dir, &threshold);
        std::cout << "golden 已加载: " << goldens.size() << " 档（阈值 " << std::scientific << std::setprecision(1)
                  << threshold << "）" << std::defaultfloat << '\n';

        // ② warm_up（B=1 golden 输入自检；阈值同源）
        BatchReport warm = service.WarmUp(threshold);

        // ④⑤ forward 推理 + 精度校验
        bool ok = true;
        if (cfg.run_verify) {
            std::vector<BatchReport> reports = service.VerifyGolden(goldens, threshold);
            if (reports.empty()) {
                std::cerr << "没有可校验的档位（--batches 配置与 golden 不匹配？）\n";
                return 2;
            }
            ok = PrintReports(reports);
        } else {
            std::cout << "--no-verify：跳过对拍与报告（只推理）\n";
        }
        if (cfg.run_warmup && !warm.pass) {
            std::cerr << "warm_up 自检未通过（max|diff|=" << std::scientific << std::setprecision(3) << warm.max_diff
                      << std::defaultfloat << "）\n";
            ok = false;
        }

        // ⑥ 端到端指标验证（10 万条）
        if (cfg.verify_metric) {
            MetricData metric = LoadMetricData(cfg.metric_dir);
            MetricReport mrep = service.VerifyMetric(metric);
            if (!PrintMetricReport(mrep))
                ok = false;
        }
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "服务异常终止: " << e.what() << '\n';
        return 1;
    }
}
