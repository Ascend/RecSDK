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

/*
 * This file is for config list helpers and serialization.
 */

#include "config.h"
#include "config_internal.h"

#include <charconv>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace ascend_prof {
namespace internal {

bool IsValidIntItem(const std::string& item, int64_t* out)
{
    const auto result = std::from_chars(item.data(), item.data() + item.size(), *out);
    return result.ec == std::errc() && result.ptr == item.data() + item.size() && *out >= 0 &&
           *out <= static_cast<int64_t>(std::numeric_limits<int>::max());
}

std::string JoinInts(const std::vector<int>& items)
{
    std::string joined;
    for (size_t i = 0; i < items.size(); ++i) {
        joined += (i == 0 ? "" : ",") + std::to_string(items[i]);
    }
    return joined;
}

std::string JoinStrings(const std::vector<std::string>& items)
{
    std::string joined;
    for (size_t i = 0; i < items.size(); ++i) {
        joined += (i == 0 ? "" : ",") + items[i];
    }
    return joined;
}

std::string PostFlags(const Config& cfg)
{
    std::string result;
    if (cfg.postTimeline) {
        result += result.empty() ? "timeline" : ",timeline";
    }
    if (cfg.postSummary) {
        result += result.empty() ? "summary" : ",summary";
    }
    return result.empty() ? "none" : result;
}

}  // namespace internal

std::vector<std::string> SplitList(const std::string& value)
{
    std::vector<std::string> result;
    std::string current;
    for (const char c : value) {
        if (c == ',') {
            const std::string token = internal::Trim(current);
            if (!token.empty()) {
                result.push_back(token);
            }
            current.clear();
            continue;
        }
        current.push_back(c);
    }
    const std::string token = internal::Trim(current);
    if (!token.empty()) {
        result.push_back(token);
    }
    return result;
}

std::vector<int> ParseIntList(const std::string& value, std::vector<std::string>* warnings)
{
    std::vector<int> result;
    for (const std::string& item : SplitList(value)) {
        int64_t parsed = 0;
        if (!internal::IsValidIntItem(item, &parsed)) {
            internal::Warn(warnings, "invalid device id '" + item + "', ignored");
            continue;
        }
        result.push_back(static_cast<int>(parsed));
    }
    return result;
}

std::string ToString(const Config& cfg)
{
    std::ostringstream out;
    out << "enable=" << (cfg.enable ? "on" : "off")
        << " mode=" << (cfg.mode == Config::Mode::automatic ? "auto" : "on-demand") << " output_dir=" << cfg.outputDir
        << " device_ids=" << internal::JoinInts(cfg.deviceIds) << " data_types=" << internal::JoinStrings(cfg.dataTypes)
        << " aic_metrics=" << cfg.aicMetrics;
    if (!cfg.hostSysTypes.empty()) {
        out << " host_sys=" << internal::JoinStrings(cfg.hostSysTypes) << "@" << cfg.hostSysFreq << "Hz";
    }
    if (cfg.cpuEnable) {
        out << " cpu_perf=" << cfg.cpuFreq << "Hz/" << cfg.cpuCallgraph;
    }
    out << " storage_limit_mb=" << cfg.storageLimitMb << " post=" << internal::PostFlags(cfg);
    return out.str();
}

}  // namespace ascend_prof
