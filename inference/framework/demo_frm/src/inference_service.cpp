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

#include "inference_service.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace dlrm_infer {

namespace {

double NowMs()
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ROC-AUC（与 sklearn 口径一致：按 pred 升序、并列取平均秩）
// pred 含 NaN/Inf 时 std::sort 的比较器不满足严格弱序（行为未定义），
// 因此先拒绝非有限值，避免 NaN 破坏排序比较器的严格弱序。
double ComputeAuc(const std::vector<float>& pred, const std::vector<int64_t>& label)
{
    const size_t n = pred.size();
    if (n == 0 || pred.size() != label.size())
        return 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(pred[i])) {
            throw std::runtime_error("预测输出含非有限值（NaN/Inf），无法计算 AUC");
        }
    }
    std::vector<size_t> idx(n);
    for (size_t i = 0; i < n; ++i)
        idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return pred[a] < pred[b]; });
    double sum_rank_pos = 0.0;
    long long n_pos = 0;
    size_t i = 0;
    while (i < n) {
        size_t j = i;
        while (j + 1 < n && pred[idx[j + 1]] == pred[idx[i]])
            ++j;  // 并列
        const double avg_rank = (static_cast<double>(i) + static_cast<double>(j)) / 2.0 + 1.0;
        for (size_t k = i; k <= j; ++k) {
            if (label[idx[k]] == 1) {
                sum_rank_pos += avg_rank;
                ++n_pos;
            }
        }
        i = j + 1;
    }
    const long long n_neg = static_cast<long long>(n) - n_pos;
    if (n_pos == 0 || n_neg == 0)
        return 0.5;
    return (sum_rank_pos - static_cast<double>(n_pos) * (n_pos + 1) / 2.0) /
           (static_cast<double>(n_pos) * static_cast<double>(n_neg));
}

// 主机内存 → NPU 张量
at::Tensor ToNpuTensor(const void* data, const std::vector<int64_t>& shape, at::ScalarType dtype, const at::Device& dev)
{
    at::Tensor cpu = at::from_blob(const_cast<void*>(data), shape, at::TensorOptions().dtype(dtype).device(at::kCPU));
    return cpu.to(dev);
}

}  // namespace

InferenceService::InferenceService(const Config& cfg) : cfg_(cfg)
{
    model_ = ModelLoader::Load(cfg_.model_path, cfg_.device_id);
}

InferResult InferenceService::Infer(const std::vector<float>& dense_x, const std::vector<int64_t>& offsets,
                                    const std::vector<int64_t>& indices)
{
    if (dense_x.empty() || dense_x.size() % kDenseDim != 0) {
        throw std::invalid_argument("dense_x 长度必须是 B*" + std::to_string(kDenseDim) + "（当前 " +
                                    std::to_string(dense_x.size()) + "）");
    }
    const int64_t B = static_cast<int64_t>(dense_x.size()) / kDenseDim;
    if (offsets.size() != static_cast<size_t>(kCatDim) * static_cast<size_t>(B) ||
        indices.size() != static_cast<size_t>(kCatDim) * static_cast<size_t>(B)) {
        throw std::invalid_argument("offsets/indices 长度必须是 " + std::to_string(kCatDim) +
                                    "*B（B=" + std::to_string(B) + "，实际 " + std::to_string(offsets.size()) + "/" +
                                    std::to_string(indices.size()) + "）");
    }
    if (B <= 0)
        throw std::invalid_argument("batch 必须 > 0");

    const at::Device dev(model_->device_str);
    at::Tensor t_dense = ToNpuTensor(dense_x.data(), {B, kDenseDim}, at::kFloat, dev);
    at::Tensor t_offs = ToNpuTensor(offsets.data(), {kCatDim, B}, at::kLong, dev);
    at::Tensor t_ind = ToNpuTensor(indices.data(), {kCatDim, B}, at::kLong, dev);

    const double t0 = NowMs();
    std::vector<at::Tensor> outs;
    try {
        outs = model_->loader->boxed_run({t_dense, t_offs, t_ind}, nullptr);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("AOTI boxed_run 失败: ") + e.what());
    }
    const double t1 = NowMs();
    if (outs.empty())
        throw std::runtime_error("AOTI 返回空输出");

    // 输出拷回主机 [B,1]（模型已含 sigmoid）
    at::Tensor out = outs[0].to(at::kCPU).contiguous();
    if (out.dim() == 2 && out.size(0) == B && out.size(1) == 1) {
        // ok
    } else if (out.numel() == B) {
        out = out.view({B, 1});
    } else {
        throw std::runtime_error("AOTI 输出形状不符: numel=" + std::to_string(out.numel()));
    }
    out = out.to(at::kFloat);

    InferResult r;
    r.pred.assign(out.data_ptr<float>(), out.data_ptr<float>() + B);
    r.elapsed_ms = t1 - t0;
    return r;
}

BatchReport InferenceService::WarmUp(float threshold)
{
    BatchReport rep;
    rep.name = "warm_up";
    if (!cfg_.run_warmup)
        return rep;

    // 阈值来源统一：优先调用方显式传入；否则用 manifest 中的 threshold。
    // 判定与报告都使用同一个 thr，保证显示阈值与判定阈值同源。
    float manifest_thr = cfg_.diff_threshold;
    std::vector<GoldenBatch> b1s = LoadGoldenBatches(cfg_.golden_bin_dir, &manifest_thr);
    const float thr = threshold >= 0.0f ? threshold : manifest_thr;
    rep.threshold = thr;
    const GoldenBatch* b1 = nullptr;
    for (const auto& g : b1s)
        if (g.name == "B1")
            b1 = &g;
    if (!b1)
        throw std::runtime_error("golden 中缺少 B1 档（warm_up 需要）");

    InferResult r = Infer(b1->dense_x, b1->offsets, b1->indices);
    rep.B = b1->B;
    rep.elapsed_ms = r.elapsed_ms;

    double max_diff = 0.0;
    for (size_t i = 0; i < r.pred.size() && i < b1->pred_ref.size(); ++i) {
        const double d = std::fabs(double(r.pred[i]) - b1->pred_ref[i]);
        // NaN 粘滞传播：NaN 与任何值比较均为 false，若写成 `if (!(d <= max_diff))`
        // 中间位置的 NaN 会被后续有限值覆盖（误判 PASS），故显式 isnan 检查。
        if (std::isnan(d) || max_diff < d)
            max_diff = d;
    }
    rep.max_diff = max_diff;
    rep.pass = (r.pred.size() == b1->pred_ref.size()) && (max_diff < thr);
    std::cout << "[WarmUp] B=1 forward OK, elapsed=" << rep.elapsed_ms << " ms, max|diff|=" << rep.max_diff << ' '
              << (rep.pass ? "PASS" : "FAIL") << '\n';
    return rep;
}

std::vector<BatchReport> InferenceService::VerifyGolden(const std::vector<GoldenBatch>& goldens, float threshold)
{
    std::vector<BatchReport> reports;
    // 显示阈值与判定阈值同源（manifest 阈值参与判定）。
    const float thr = threshold >= 0.0f ? threshold : cfg_.diff_threshold;
    for (const auto& g : goldens) {
        // 只跑配置中列出的档位
        bool wanted = std::find_if(cfg_.batches.begin(), cfg_.batches.end(),
                                   [&](const std::string& b) { return b == g.name; }) != cfg_.batches.end();
        if (!wanted)
            continue;

        BatchReport rep;
        rep.name = g.name;
        rep.B = g.B;
        rep.threshold = thr;
        InferResult r = Infer(g.dense_x, g.offsets, g.indices);
        rep.elapsed_ms = r.elapsed_ms;

        double max_diff = 0.0;
        bool size_ok = (r.pred.size() == g.pred_ref.size());
        if (size_ok) {
            for (size_t i = 0; i < r.pred.size(); ++i) {
                const double d = std::fabs(double(r.pred[i]) - g.pred_ref[i]);
                // 同上：NaN 粘滞（显式 isnan，避免中间 NaN 被后续有限值覆盖）
                if (std::isnan(d) || max_diff < d)
                    max_diff = d;
            }
        }
        rep.max_diff = size_ok ? max_diff : -1.0;
        rep.pass = size_ok && (max_diff < thr);
        std::cout << "[Verify] " << g.name << " B=" << g.B << " max|diff|=" << rep.max_diff << " (阈值 "
                  << rep.threshold << ") " << (rep.pass ? "PASS" : "FAIL") << "  " << rep.elapsed_ms << " ms\n";
        reports.push_back(rep);
    }
    return reports;
}

bool InferenceService::AllPass(const std::vector<BatchReport>& reports)
{
    if (reports.empty())
        return false;
    return std::all_of(reports.begin(), reports.end(), [](const BatchReport& r) { return r.pass; });
}

MetricReport InferenceService::VerifyMetric(const MetricData& metric)
{
    MetricReport rep;
    rep.n = metric.n;
    rep.ref_accuracy = metric.ref_accuracy;
    rep.ref_auc = metric.ref_auc;
    rep.threshold_acc = metric.threshold_acc;
    rep.threshold_auc = metric.threshold_auc;
    rep.threshold_pred = metric.threshold_pred;
    if (rep.n <= 0)
        throw std::runtime_error("metric 数据为空");

    const size_t n = static_cast<size_t>(rep.n);
    // 长度校验：n 为外部文件输入，直接按 n 做切片/下标访问前必须核对其与各数组
    // 长度一致（n 为外部输入，不符则按 n 切片/下标访问即越界）。
    const size_t max_n = std::numeric_limits<size_t>::max();
    if (n > max_n / static_cast<size_t>(kDenseDim) || n > max_n / static_cast<size_t>(kCatDim)) {
        throw std::runtime_error("metric n 过大: " + std::to_string(rep.n));
    }
    if (metric.dense_x.size() < n * static_cast<size_t>(kDenseDim) ||
        metric.offsets.size() < n * static_cast<size_t>(kCatDim) ||
        metric.indices.size() < n * static_cast<size_t>(kCatDim) || metric.label.size() < n ||
        metric.pred_ref.size() < n) {
        throw std::runtime_error("metric 数据长度与 n 不一致（n=" + std::to_string(rep.n) + "）");
    }

    const size_t bs = static_cast<size_t>(metric.batch <= 0 ? 1024 : metric.batch);
    std::vector<float> preds(n);
    double max_pred_diff = 0.0;

    const double t0 = NowMs();
    for (size_t s = 0; s < n; s += bs) {
        const size_t e = std::min(s + bs, n);
        const size_t b = e - s;
        // dense_x [n,13] 行连续：直接切片
        std::vector<float> dense(metric.dense_x.data() + s * kDenseDim,
                                 metric.dense_x.data() + s * kDenseDim + b * kDenseDim);
        // offsets/indices 为 [26,n] 布局（每特征 n 个连续）：逐特征拷贝成 [26,b]
        std::vector<int64_t> offs_b(static_cast<size_t>(kCatDim) * b), inds_b(static_cast<size_t>(kCatDim) * b);
        for (size_t c = 0; c < static_cast<size_t>(kCatDim); ++c) {
            std::copy(metric.offsets.data() + c * n + s, metric.offsets.data() + c * n + s + b, offs_b.begin() + c * b);
            std::copy(metric.indices.data() + c * n + s, metric.indices.data() + c * n + s + b, inds_b.begin() + c * b);
        }
        InferResult r = Infer(dense, offs_b, inds_b);
        for (size_t k = 0; k < b; ++k) {
            preds[s + k] = r.pred[k];
            const double d = std::fabs(double(r.pred[k]) - metric.pred_ref[s + k]);
            // 同上：NaN 粘滞（max|pred-ref| 一旦含 NaN 即保留并判 FAIL）
            if (std::isnan(d) || max_pred_diff < d)
                max_pred_diff = d;
        }
    }
    const double t1 = NowMs();
    rep.elapsed_ms = t1 - t0;
    rep.max_pred_diff = max_pred_diff;

    long long correct = 0;
    for (size_t k = 0; k < n; ++k) {
        if ((preds[k] >= 0.5f) == (metric.label[k] == 1))
            ++correct;
    }
    rep.accuracy = static_cast<double>(correct) / static_cast<double>(n);
    rep.auc = ComputeAuc(preds, metric.label);

    // 逐项判定集中在此处计算，打印与总结论共用同一来源（避免两处表达式漂移）。
    rep.pass_acc = std::fabs(rep.accuracy - rep.ref_accuracy) < rep.threshold_acc;
    rep.pass_auc = std::fabs(rep.auc - rep.ref_auc) < rep.threshold_auc;
    rep.pass_pred = rep.max_pred_diff < rep.threshold_pred;
    rep.pass = rep.pass_acc && rep.pass_auc && rep.pass_pred;
    std::cout << "[VerifyMetric] n=" << rep.n << " accuracy=" << rep.accuracy << " (ref " << rep.ref_accuracy
              << ") auc=" << rep.auc << " (ref " << rep.ref_auc << ") max|pred-ref|=" << rep.max_pred_diff << ' '
              << (rep.pass ? "PASS" : "FAIL") << "  " << rep.elapsed_ms << " ms\n";
    return rep;
}

}  // namespace dlrm_infer
