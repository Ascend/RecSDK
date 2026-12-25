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

#include "golden_io.h"

#include <fstream>
#include <limits>
#include <stdexcept>

namespace dlrm_infer {

namespace {

std::string ReadFile(const std::string& path)
{
    std::ifstream f(path);
    if (!f)
        throw std::runtime_error("无法打开 manifest: " + path);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// 提取 JSON 字符串字段 "key": "value"；from 为搜索起点。
// 每一步 find 均判 npos，避免 npos+1 回绕后从文件开头重新搜索
std::string JsonStr(const std::string& s, const std::string& key, size_t from)
{
    const std::string pat = "\"" + key + "\"";
    size_t p = s.find(pat, from);
    if (p == std::string::npos)
        throw std::runtime_error("manifest 缺字段: " + key);
    p = s.find(':', p);
    if (p == std::string::npos)
        throw std::runtime_error("manifest 字段格式错误: " + key);
    p = s.find('"', p);
    if (p == std::string::npos)
        throw std::runtime_error("manifest 字段格式错误: " + key);
    const size_t q = s.find('"', p + 1);
    if (q == std::string::npos)
        throw std::runtime_error("manifest 字段格式错误: " + key);
    return s.substr(p + 1, q - p - 1);
}

// 提取 JSON 数值字段 "key": 123 / 0.123（stod 的 invalid_argument /
// out_of_range 统一转成 runtime_error，保持接口契约）
double JsonNum(const std::string& s, const std::string& key, size_t from)
{
    const std::string pat = "\"" + key + "\"";
    const size_t p = s.find(pat, from);
    if (p == std::string::npos) {
        throw std::runtime_error("manifest 缺数值字段: " + key);
    }
    const size_t colon = s.find(':', p);
    if (colon == std::string::npos) {
        throw std::runtime_error("manifest 数值字段格式错误: " + key);
    }
    try {
        return std::stod(s.substr(colon + 1));
    } catch (const std::exception&) {
        throw std::runtime_error("manifest 数值解析失败: " + key);
    }
}

// 档位 B：外部输入必须 > 0，且不使 n*13 / n*26 溢出
int64_t ParseBatchSize(const std::string& bstr, const std::string& name)
{
    long long b = 0;
    try {
        b = std::stoll(bstr);
    } catch (const std::exception&) {
        throw std::runtime_error("manifest B 解析失败: " + bstr + "（档位 " + name + "）");
    }
    if (b <= 0) {
        throw std::runtime_error("manifest B 非法（必须 > 0）: " + bstr + "（档位 " + name + "）");
    }
    const size_t n = static_cast<size_t>(b);
    const size_t max_n = std::numeric_limits<size_t>::max();
    if (n > max_n / static_cast<size_t>(kDenseDim) || n > max_n / static_cast<size_t>(kCatDim)) {
        throw std::runtime_error("manifest B 过大: " + bstr + "（档位 " + name + "）");
    }
    return static_cast<int64_t>(b);
}

}  // namespace

std::vector<GoldenBatch> LoadGoldenBatches(const std::string& bin_dir, float* threshold_out)
{
    const std::string js = ReadFile(bin_dir + "/manifest.json");

    if (threshold_out) {
        *threshold_out = 1e-4f;
        try {
            *threshold_out = std::stof(JsonStr(js, "threshold", 0));
        } catch (...) { /* 缺 threshold 用默认 */
        }
    }

    std::vector<GoldenBatch> out;
    size_t pos = 0;
    for (;;) {
        const size_t name_at = js.find("\"name\"", pos);
        if (name_at == std::string::npos)
            break;
        // 本档记录区间 = [name_at, 下一档 "name")，避免跨档命中同名字段；缺字段时抛错
        const size_t next_name = js.find("\"name\"", name_at + 6);
        const std::string rec =
            js.substr(name_at, next_name == std::string::npos ? std::string::npos : next_name - name_at);

        const std::string name = JsonStr(rec, "name", 0);
        if (rec.find("\"B\"") == std::string::npos) {
            throw std::runtime_error("manifest 档位缺 B 字段: " + name);
        }
        const std::string bstr = JsonStr(rec, "B", 0);

        GoldenBatch g;
        g.name = name;
        g.B = ParseBatchSize(bstr, name);
        const size_t n = static_cast<size_t>(g.B);

        auto file_of = [&](const std::string& fld) {
            const size_t p = rec.find("\"" + fld + "\"");
            if (p == std::string::npos)
                throw std::runtime_error("manifest 缺文件: " + fld);
            return bin_dir + "/" + JsonStr(rec, "path", p);
        };
        g.dense_x = ReadBin<float>(file_of("dense_x"), n * static_cast<size_t>(kDenseDim));
        g.offsets = ReadBin<int64_t>(file_of("offsets"), static_cast<size_t>(kCatDim) * n);
        g.indices = ReadBin<int64_t>(file_of("indices"), static_cast<size_t>(kCatDim) * n);
        g.pred_ref = ReadBin<float>(file_of("pred"), n);

        out.push_back(std::move(g));
        if (next_name == std::string::npos)
            break;
        pos = next_name;
    }
    if (out.empty())
        throw std::runtime_error("manifest 未解析到任何档位");
    return out;
}

MetricData LoadMetricData(const std::string& metric_dir)
{
    const std::string js = ReadFile(metric_dir + "/manifest.json");
    MetricData m;
    m.n = static_cast<int64_t>(JsonNum(js, "n", 0));
    m.batch = static_cast<int64_t>(JsonNum(js, "batch", 0));
    m.ref_accuracy = JsonNum(js, "ref_accuracy", 0);
    m.ref_auc = JsonNum(js, "ref_auc", 0);
    m.threshold_acc = JsonNum(js, "threshold_acc", 0);
    m.threshold_auc = JsonNum(js, "threshold_auc", 0);
    m.threshold_pred = JsonNum(js, "threshold_pred", 0);
    if (m.n <= 0)
        throw std::runtime_error("metric manifest n 非法: " + std::to_string(m.n));
    if (m.batch <= 0) {
        throw std::runtime_error("metric manifest batch 非法: " + std::to_string(m.batch));
    }

    auto file_of = [&](const std::string& fld) {
        size_t p = js.find("\"" + fld + "\"", 0);
        if (p == std::string::npos)
            throw std::runtime_error("metric manifest 缺文件: " + fld);
        return metric_dir + "/" + JsonStr(js, "path", p);
    };
    const size_t n = static_cast<size_t>(m.n);
    m.dense_x = ReadBin<float>(file_of("dense_x"), n * static_cast<size_t>(kDenseDim));
    m.offsets = ReadBin<int64_t>(file_of("offsets"), static_cast<size_t>(kCatDim) * n);
    m.indices = ReadBin<int64_t>(file_of("indices"), static_cast<size_t>(kCatDim) * n);
    m.label = ReadBin<int64_t>(file_of("label"), n);
    m.pred_ref = ReadBin<float>(file_of("pred_ref"), n);
    return m;
}

}  // namespace dlrm_infer
