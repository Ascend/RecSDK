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

// test_dlrm_infer — DT 用例（TC-01 ~ TC-09），C++ 断言式
// 运行：test_dlrm_infer <model.pt2> <golden_bin_dir> [device_id]
// 全部通过返回 0，任一失败返回 1。
#include <Python.h>  // 与 dlrm_infer_service 相同：torch_npu AOTI 运行时需解释器引导

#include <charconv>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "config.h"
#include "golden_io.h"
#include "inference_service.h"

using namespace dlrm_infer;

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                             \
    do {                                             \
        if (!(cond)) {                               \
            std::cout << "  [FAIL] " << msg << '\n'; \
            ++g_fail;                                \
        } else {                                     \
            std::cout << "  [PASS] " << msg << '\n'; \
        }                                            \
    } while (0)

void RunAll(const std::string& model, const std::string& bin_dir, int device)
{
    Config cfg;
    cfg.model_path = model;
    cfg.golden_bin_dir = bin_dir;
    cfg.device_id = device;

    std::cout << "\n---- TC-01 模型加载 ----\n";
    std::unique_ptr<InferenceService> svc;
    try {
        svc = std::make_unique<InferenceService>(cfg);
        CHECK(true, "加载 NPU 版 .pt2 成功");
    } catch (const std::exception& e) {
        CHECK(false, (std::string("加载失败: ") + e.what()).c_str());
        return;  // 模型加载失败，后续用例无意义
    }

    std::cout << "\n---- TC-02 非法路径 ----\n";
    {
        Config bad = cfg;
        bad.model_path = "/不存在/xx.pt2";
        bool threw = false;
        try {
            InferenceService s(bad);
        } catch (...) {
            threw = true;
        }
        CHECK(threw, "非法模型路径抛异常");
    }

    std::vector<GoldenBatch> goldens;
    try {
        goldens = LoadGoldenBatches(bin_dir, nullptr);
    } catch (const std::exception& e) {
        CHECK(false, (std::string("golden 加载失败: ") + e.what()).c_str());
        return;
    }
    // 恒真断言改为校验档位数（检视意见 P3：CHECK(true) 无观测量）
    CHECK(goldens.size() == 3, ("golden 档位数应为 3, 实际 " + std::to_string(goldens.size())).c_str());

    std::cout << "\n---- TC-03 warm_up ----\n";
    BatchReport warm;
    try {
        warm = svc->WarmUp();
        CHECK(warm.pass, "warm_up（B=1 golden）自检通过");
    } catch (const std::exception& e) {
        CHECK(false, (std::string("warm_up 异常: ") + e.what()).c_str());
    }

    std::cout << "\n---- TC-04~06 三档 golden 对拍 ----\n";
    std::vector<BatchReport> reps;
    try {
        reps = svc->VerifyGolden(goldens);
    } catch (const std::exception& e) {
        CHECK(false, (std::string("对拍异常: ") + e.what()).c_str());
    }
    // 空对拍结果必须判失败（检视意见 P3：reps 为空时聚合断言空过）
    CHECK(reps.size() == 3, ("应校验 3 个档位, 实际 " + std::to_string(reps.size())).c_str());
    for (const auto& r : reps) {
        CHECK(r.pass, (r.name + " 对拍 max|diff|=" + std::to_string(r.max_diff) + " < 阈值").c_str());
    }

    std::cout << "\n---- TC-07 非法输入 ----\n";
    {
        bool threw = false;
        try {
            svc->Infer(std::vector<float>(10), std::vector<int64_t>(2), std::vector<int64_t>(2));
        } catch (const std::invalid_argument&) {
            threw = true;
        } catch (...) {
            CHECK(false, "抛出了非 invalid_argument 类型");
        }
        CHECK(threw, "dense_x 长度非法抛 invalid_argument");

        threw = false;
        if (goldens.empty()) {
            CHECK(false, "golden 列表为空，无法执行非法输入用例");
        } else {
            try {
                const auto& g = goldens.front();
                svc->Infer(g.dense_x, std::vector<int64_t>(7), g.indices);
            } catch (const std::invalid_argument&) {
                threw = true;
            } catch (...) {
                CHECK(false, "抛出了非 invalid_argument 类型");
            }
            CHECK(threw, "offsets 长度非法抛 invalid_argument");
        }
    }

    std::cout << "\n---- TC-08 全量回归 ----\n";
    // warm_up 失败必须传播到聚合结果（检视意见：if(warm.pass) 守卫是死逻辑）
    bool all = !reps.empty();
    for (const auto& r : reps)
        all = all && r.pass;
    all = all && warm.pass;
    CHECK(all, "三档 + warm_up 全通过");

    std::cout << "\n---- TC-09 端到端指标（10 万条）----\n";
    try {
        MetricData md = LoadMetricData(bin_dir + "/../metric");
        MetricReport mr = svc->VerifyMetric(md);
        CHECK(mr.pass, "端到端 accuracy/AUC/max|pred-ref| 对拍通过");
    } catch (const std::exception& e) {
        CHECK(false, (std::string("端到端验证异常: ") + e.what()).c_str());
    }
    std::cout << "\n用例失败数: " << g_fail << '\n';
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 3) {
        std::cerr << "用法: " << argv[0] << " <model.pt2> <golden_bin_dir> [device_id=0]\n";
        return 2;
    }
    Py_Initialize();  // torch_npu AOTI 运行时需要（仅解释器引导）
    if (!Py_IsInitialized()) {
        std::cerr << "Python 解释器初始化失败\n";
        return 1;
    }
    PyEval_SaveThread();
    int device = 0;
    if (argc >= 4) {
        const std::string_view dv = argv[3];
        std::from_chars(dv.data(), dv.data() + dv.size(), device);  // 解析失败保持默认 0
    }
    try {
        RunAll(argv[1], argv[2], device);
    } catch (const std::exception& e) {
        std::cout << "  [FAIL] 测试执行异常: " << e.what() << '\n';
        ++g_fail;
    }
    return g_fail == 0 ? 0 : 1;
}
