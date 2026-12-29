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
 * This file is for basic config parsing helpers.
 */

#include "config.h"
#include "config_internal.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdlib>

namespace ascend_prof {
namespace internal {

std::string GetEnv(const char* name)
{
    const char* value = std::getenv(name);
    return value == nullptr ? std::string() : std::string(value);
}

std::string Trim(const std::string& value)
{
    const auto begin = value.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) {
        return std::string();
    }
    const auto end = value.find_last_not_of(" \t\r\n");
    return value.substr(begin, end - begin + 1);
}

std::string ToLower(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

void Warn(std::vector<std::string>* warnings, const std::string& message)
{
    if (warnings != nullptr) {
        warnings->push_back(message);
    }
}

bool IsOneOf(const std::string& value, const std::vector<std::string>& allowed)
{
    return std::find(allowed.begin(), allowed.end(), value) != allowed.end();
}

bool ParseBool(const std::string& name, const std::string& raw, bool fallback, std::vector<std::string>* warnings)
{
    const std::string value = ToLower(Trim(raw));
    if (IsOneOf(value, {"on", "true", "1"})) {
        return true;
    }
    if (IsOneOf(value, {"off", "false", "0"})) {
        return false;
    }
    Warn(warnings, name + ": invalid value '" + raw + "', use default " + (fallback ? "on" : "off"));
    return fallback;
}

bool ParseInt64(const std::string& name, const std::string& raw, int64_t fallback, int64_t* out,
                std::vector<std::string>* warnings)
{
    const std::string value = Trim(raw);
    if (value.empty()) {
        *out = fallback;
        return true;
    }
    int64_t parsed = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (result.ec != std::errc() || result.ptr != value.data() + value.size()) {
        Warn(warnings, name + ": invalid integer '" + raw + "', use default " + std::to_string(fallback));
        *out = fallback;
        return false;
    }
    *out = parsed;
    return true;
}

int64_t ClampInt64(const std::string& name, int64_t value, int64_t low, int64_t high,
                   std::vector<std::string>* warnings)
{
    if (value < low || value > high) {
        const int64_t clamped = std::clamp(value, low, high);
        Warn(warnings, name + ": " + std::to_string(value) + " out of range [" + std::to_string(low) + ", " +
                           std::to_string(high) + "], clamp to " + std::to_string(clamped));
        return clamped;
    }
    return value;
}

std::vector<std::string> ParseNameList(const std::string& name, const std::string& raw,
                                       const std::vector<std::string>& allowed, std::vector<std::string>* warnings)
{
    std::vector<std::string> result;
    for (const std::string& item : ascend_prof::SplitList(raw)) {
        const std::string token = ToLower(item);
        if (IsOneOf(token, allowed)) {
            result.push_back(token);
        } else {
            Warn(warnings, name + ": unknown value '" + item + "', ignored");
        }
    }
    return result;
}

}  // namespace internal
}  // namespace ascend_prof
