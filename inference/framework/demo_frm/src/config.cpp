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

#include "config.h"

#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace dlrm_infer {

namespace {

// 逗号连接档位列表（帮助文本用，保证与实际默认值同源）
std::string JoinBatches(const std::vector<std::string>& batches)
{
    std::string s;
    for (size_t i = 0; i < batches.size(); ++i) {
        if (i != 0)
            s += ',';
        s += batches[i];
    }
    return s;
}

void PrintUsage(std::string_view prog)
{
    const Config defaults;
    std::cout << "用法: " << prog << " [选项]\n"
              << "  --model <path>             NPU 版 AOTI 模型 .pt2（默认 " << defaults.model_path << "）\n"
              << "  --golden-bin-dir <dir>     golden 二进制目录（默认 " << defaults.golden_bin_dir << "）\n"
              << "  --device <id>              逻辑卡号，默认 " << defaults.device_id
              << "（配合 ASCEND_RT_VISIBLE_DEVICES）\n"
              << "  --threshold <float>        精度阈值，默认 " << defaults.diff_threshold << "\n"
              << "  --batches <B1,B32,B128>    对拍档位，默认 " << JoinBatches(defaults.batches) << "\n"
              << "  --metric-dir <dir>          端到端指标目录，默认 " << defaults.metric_dir << "\n"
              << "  --metric-batch <n>          端到端分批大小，默认 " << defaults.metric_batch << "\n"
              << "  --no-verify-metric          跳过端到端指标验证\n"
              << "  --no-warmup                跳过 warm_up\n"
              << "  --no-verify                只推理不比对（跳过对拍与报告）\n"
              << "  --counts <path>            索引范围校验用 counts npz（可选）\n"
              << "  -h, --help                 显示本帮助\n";
}

// 表驱动解析的上下文：当前配置、程序名，以及 handler 可回写的结果
struct ParseContext {
    Config& cfg;
    std::string_view prog;
    ParseStatus result = ParseStatus::kOk;
};

using Handler = std::function<void(ParseContext&, std::string_view)>;

struct OptionSpec {
    std::string_view name;
    bool takes_value;
    Handler apply;
};

// 整数值解析：整串消费 + 异常转 kError（stoll/stof 失败时抛异常）
bool ParseInt64(std::string_view v, int64_t& out)
{
    const std::string s{v};
    size_t pos = 0;
    try {
        const long long val = std::stoll(s, &pos);
        if (pos != s.size())
            return false;
        out = static_cast<int64_t>(val);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool ParseFloat(std::string_view v, float& out)
{
    const std::string s{v};
    size_t pos = 0;
    try {
        const float val = std::stof(s, &pos);
        if (pos != s.size() || !std::isfinite(val))
            return false;
        out = val;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

// 每个选项一行：name / 是否带参 / handler。新增选项只改这张表。
const std::array<OptionSpec, 13> kOptions{{
    {"--model", true,
     [](ParseContext& c, std::string_view v) {
         c.cfg.model_path = std::string{v};
     }},
    {"--golden-bin-dir", true,
     [](ParseContext& c, std::string_view v) {
         c.cfg.golden_bin_dir = std::string{v};
     }},
    {"--device", true,
     [](ParseContext& c, std::string_view v) {
         int64_t dev = 0;
         if (!ParseInt64(v, dev)) {
             std::cerr << "参数值非法: --device " << v << '\n';
             c.result = ParseStatus::kError;
             return;
         }
         c.cfg.device_id = dev;
     }},
    {"--threshold", true,
     [](ParseContext& c, std::string_view v) {
         float th = 0.0f;
         if (!ParseFloat(v, th) || th < 0.0f) {
             std::cerr << "参数值非法: --threshold " << v << '\n';
             c.result = ParseStatus::kError;
             return;
         }
         c.cfg.diff_threshold = th;
     }},
    {"--counts", true,
     [](ParseContext& c, std::string_view v) {
         c.cfg.counts_path = std::string{v};
     }},
    {"--batches", true,
     [](ParseContext& c, std::string_view v) {
         c.cfg.batches.clear();
         std::istringstream iss{std::string{v}};
         for (std::string item; std::getline(iss, item, ',');) {
             if (!item.empty())
                 c.cfg.batches.push_back(std::move(item));
         }
         if (c.cfg.batches.empty()) {
             std::cerr << "参数值非法: --batches 为空\n";
             c.result = ParseStatus::kError;
         }
     }},
    {"--metric-dir", true,
     [](ParseContext& c, std::string_view v) {
         c.cfg.metric_dir = std::string{v};
     }},
    {"--metric-batch", true,
     [](ParseContext& c, std::string_view v) {
         int64_t n = 0;
         if (!ParseInt64(v, n) || n <= 0) {
             std::cerr << "参数值非法: --metric-batch " << v << '\n';
             c.result = ParseStatus::kError;
             return;
         }
         c.cfg.metric_batch = n;
     }},
    {"--no-warmup", false,
     [](ParseContext& c, std::string_view) {
         c.cfg.run_warmup = false;
     }},
    {"--no-verify", false,
     [](ParseContext& c, std::string_view) {
         c.cfg.run_verify = false;
     }},
    {"--no-verify-metric", false,
     [](ParseContext& c, std::string_view) {
         c.cfg.verify_metric = false;
     }},
    {"--help", false,
     [](ParseContext& c, std::string_view) {
         PrintUsage(c.prog);
         c.result = ParseStatus::kHelp;
     }},
    {"-h", false,
     [](ParseContext& c, std::string_view) {
         PrintUsage(c.prog);
         c.result = ParseStatus::kHelp;
     }},
}};

const OptionSpec* FindOption(std::string_view name)
{
    for (const auto& opt : kOptions) {
        if (opt.name == name)
            return &opt;
    }
    return nullptr;
}

}  // namespace

ParseStatus ParseArgs(int argc, char** argv, Config& cfg)
{
    if (argc <= 0 || argv == nullptr)
        return ParseStatus::kError;
    ParseContext ctx{cfg, argv[0] ? argv[0] : ""};
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        const OptionSpec* opt = FindOption(arg);
        if (opt == nullptr) {  // 未知参数
            std::cerr << "未知参数: " << arg << '\n';
            PrintUsage(ctx.prog);
            return ParseStatus::kError;
        }
        std::string_view value;
        if (opt->takes_value) {
            if (i + 1 >= argc) {  // 缺参数值
                std::cerr << "缺少参数值: " << arg << '\n';
                return ParseStatus::kError;
            }
            value = argv[++i];
            // 下一个 token 若是选项名，说明本选项缺参数值，避免把选项名当参数值消费
            if (FindOption(value) != nullptr) {
                std::cerr << "缺少参数值: " << arg << '\n';
                return ParseStatus::kError;
            }
        }
        opt->apply(ctx, value);
        if (ctx.result != ParseStatus::kOk)
            return ctx.result;  // 如 --help / 非法值
    }
    return ParseStatus::kOk;
}

}  // namespace dlrm_infer
