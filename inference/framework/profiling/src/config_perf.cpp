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
 * This file is for CPU perf extra args whitelist filtering.
 */

#include "config_internal.h"

#include <sstream>
#include <string>
#include <vector>

namespace ascend_prof {
namespace internal {

const std::vector<std::string>& AllowedPerfFlags()
{
    static const std::vector<std::string> flags = {
        "-F", "--freq", "--freq=", "-g", "--call-graph", "--call-graph=", "--no-inherit", "-p",
    };
    return flags;
}

bool HasShellMeta(const std::string& token)
{
    return token.find_first_of(";&|<>$`\"'(){}*?") != std::string::npos;
}

bool IsFlagValuePrefix(const std::string& flag, const std::string& token)
{
    if (flag.back() != '=') {
        return false;
    }
    return token.compare(0, flag.size(), flag) == 0;
}

bool IsAllowedPerfFlag(const std::string& token)
{
    for (const std::string& flag : AllowedPerfFlags()) {
        if (token == flag) {
            return true;
        }
        if (IsFlagValuePrefix(flag, token)) {
            return true;
        }
    }
    return false;
}

bool PerfFlagTakesValue(const std::string& token)
{
    if (token.find('=') != std::string::npos) {
        return false;
    }
    return token == "-F" || token == "--freq" || token == "--call-graph";
}

bool FilterPerfToken(const std::string& token, bool expectValue, std::vector<std::string>* kept,
                     std::vector<std::string>* warnings)
{
    if (HasShellMeta(token)) {
        Warn(warnings, std::string(ENV_CPU_EXTRA_ARGS) + ": unsafe perf arg '" + token + "' rejected");
        return false;
    }
    if (IsAllowedPerfFlag(token)) {
        kept->push_back(token);
        return PerfFlagTakesValue(token);
    }
    if (expectValue) {
        kept->push_back(token);
        return false;
    }
    Warn(warnings, std::string(ENV_CPU_EXTRA_ARGS) + ": non-whitelisted perf arg '" + token + "' rejected");
    return false;
}

std::string JoinList(const std::vector<std::string>& items)
{
    std::string joined;
    for (size_t i = 0; i < items.size(); ++i) {
        joined += (i == 0 ? "" : " ") + items[i];
    }
    return joined;
}

std::string FilterPerfArgs(const std::string& raw, std::vector<std::string>* warnings)
{
    std::vector<std::string> kept;
    std::istringstream iss(raw);
    std::string token;
    bool expectValue = false;
    while (iss >> token) {
        expectValue = FilterPerfToken(token, expectValue, &kept, warnings);
    }
    return JoinList(kept);
}

}  // namespace internal
}  // namespace ascend_prof
