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
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace dlrm_infer {

// DLRM 输入规格常量：dense_x [B,13]、offsets/indices [26,B]（避免散落硬编码）
constexpr int kDenseDim = 13;
constexpr int kCatDim = 26;

// 一档 golden 数据（主机内存，行优先）
struct GoldenBatch {
    std::string name;  // B1 / B32 / B128
    int64_t B = 0;
    std::vector<float> dense_x;    // [B,13] f32
    std::vector<int64_t> offsets;  // [26,B] i64
    std::vector<int64_t> indices;  // [26,B] i64
    std::vector<float> pred_ref;   // [B,1] f32 参考输出
    std::vector<int64_t> label;    // [B]
};

// 从 golden 二进制目录加载所有档位（manifest.json + *.bin）
// 目录不存在/解析失败抛 std::runtime_error。
// threshold_out 可为 nullptr；非空时回写 manifest 中的 threshold
// （缺省 1e-4，调用方据此保证显示/判定阈值同源）。
std::vector<GoldenBatch> LoadGoldenBatches(const std::string& bin_dir, float* threshold_out);

// 端到端指标数据（10 万条）
struct MetricData {
    int64_t n = 0;
    int64_t batch = 1024;
    std::vector<float> dense_x;    // [n,13]
    std::vector<int64_t> offsets;  // [26,n]
    std::vector<int64_t> indices;  // [26,n]
    std::vector<int64_t> label;    // [n]
    std::vector<float> pred_ref;   // [n] 参考输出
    double ref_accuracy = 0.0;
    double ref_auc = 0.0;
    double threshold_acc = 1e-3;
    double threshold_auc = 1e-3;
    double threshold_pred = 1e-4;
};

// 从 metric 目录（manifest.json + *.bin）加载端到端指标数据
MetricData LoadMetricData(const std::string& metric_dir);

// 通用二进制读取（小端行优先）
template <typename T>
std::vector<T> ReadBin(const std::string& path, size_t count)
{
    std::vector<T> v(count);
    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("无法打开: " + path);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(count * sizeof(T)));
    if (!f) {
        throw std::runtime_error("文件尺寸不符: " + path + " (期望 " + std::to_string(count * sizeof(T)) + " 字节)");
    }
    return v;
}

}  // namespace dlrm_infer
