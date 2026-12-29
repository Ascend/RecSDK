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
 * This file is for env config field parsing and main entry.
 */

#include "config.h"
#include "config_internal.h"

#include <string>
#include <vector>

namespace ascend_prof {
namespace internal {

void ParsePostProcessItem(const std::string& token, bool* timeline, bool* summary, bool* recognized,
                          std::vector<std::string>* warnings)
{
    if (token == "timeline") {
        *timeline = true;
        *recognized = true;
    } else if (token == "summary") {
        *summary = true;
        *recognized = true;
    } else {
        Warn(warnings, std::string(ENV_POST_PROCESS) + ": unknown value '" + token + "', ignored");
    }
}

void ParsePostProcess(const std::string& raw, Config* cfg, std::vector<std::string>* warnings)
{
    const std::string value = ToLower(Trim(raw));
    if (value.empty()) {
        return;
    }
    if (value == "none") {
        cfg->postTimeline = false;
        cfg->postSummary = false;
        return;
    }
    bool timeline = false;
    bool summary = false;
    bool recognized = false;
    for (const std::string& item : ascend_prof::SplitList(value)) {
        ParsePostProcessItem(ToLower(item), &timeline, &summary, &recognized, warnings);
    }
    if (recognized) {
        cfg->postTimeline = timeline;
        cfg->postSummary = summary;
    }
}

void ParseEnable(Config* cfg, std::vector<std::string>* warnings)
{
    const std::string enable = GetEnv(ENV_ENABLE);
    if (!enable.empty()) {
        cfg->enable = ParseBool(ENV_ENABLE, enable, cfg->enable, warnings);
    }
}

Config::Mode ParseModeValue(const std::string& mode)
{
    if (mode == "auto") {
        return Config::Mode::automatic;
    }
    if (mode == "on-demand" || mode == "on_demand") {
        return Config::Mode::onDemand;
    }
    return Config::Mode::onDemand;
}

void ParseMode(Config* cfg, std::vector<std::string>* warnings)
{
    const std::string mode = ToLower(Trim(GetEnv(ENV_MODE)));
    if (mode.empty()) {
        return;
    }
    if (mode == "auto" || mode == "on-demand" || mode == "on_demand") {
        cfg->mode = ParseModeValue(mode);
    } else {
        Warn(warnings, std::string(ENV_MODE) + ": unknown value '" + mode + "', use default on-demand");
    }
}

void ParseOutputDir(Config* cfg)
{
    const std::string outputDir = Trim(GetEnv(ENV_OUTPUT_DIR));
    if (!outputDir.empty()) {
        cfg->outputDir = outputDir;
    }
}

void ParseDeviceIds(Config* cfg, std::vector<std::string>* warnings)
{
    const std::string deviceIdsRaw = GetEnv(ENV_DEVICE_IDS);
    if (deviceIdsRaw.empty()) {
        return;
    }
    const std::vector<int> parsed = ascend_prof::ParseIntList(deviceIdsRaw, warnings);
    if (!parsed.empty()) {
        cfg->deviceIds = parsed;
    } else {
        Warn(warnings, std::string(ENV_DEVICE_IDS) + ": empty after parsing, use default {0}");
    }
}

void ParseDataTypes(Config* cfg, std::vector<std::string>* warnings)
{
    const std::string dataTypesRaw = GetEnv(ENV_DATA_TYPES);
    if (dataTypesRaw.empty()) {
        return;
    }
    static const std::vector<std::string> allowed = {"task_time",   "aicore_metrics", "acl_api",   "hccl",
                                                     "aicpu",       "ge_api_l0",      "ge_api_l1", "runtime_api",
                                                     "task_memory", "l2cache",        "msproftx"};
    const std::vector<std::string> parsed = ParseNameList(ENV_DATA_TYPES, dataTypesRaw, allowed, warnings);
    if (!parsed.empty()) {
        cfg->dataTypes = parsed;
    } else {
        Warn(warnings,
             std::string(ENV_DATA_TYPES) + ": empty after parsing, use default {task_time, aicore_metrics, acl_api}");
    }
}

void ParseAicMetrics(Config* cfg, std::vector<std::string>* warnings)
{
    const std::string aicMetrics = ToLower(Trim(GetEnv(ENV_AIC_METRICS)));
    if (aicMetrics.empty()) {
        return;
    }
    static const std::vector<std::string> allowed = {"arithmetic_utilization",
                                                     "pipe_utilization",
                                                     "memory_bandwidth",
                                                     "l0b_and_width",
                                                     "resource_conflict_ratio",
                                                     "memory_ub",
                                                     "l2_cache",
                                                     "pipe_execute_utilization",
                                                     "memory_access",
                                                     "none"};
    if (IsOneOf(aicMetrics, allowed)) {
        cfg->aicMetrics = aicMetrics;
    } else {
        Warn(warnings,
             std::string(ENV_AIC_METRICS) + ": unknown value '" + aicMetrics + "', use default pipe_utilization");
    }
}

void ParseHostSysFreq(Config* cfg, std::vector<std::string>* warnings)
{
    int64_t freq = cfg->hostSysFreq;
    if (ParseInt64(ENV_HOST_SYS_FREQ, GetEnv(ENV_HOST_SYS_FREQ), cfg->hostSysFreq, &freq, warnings)) {
        cfg->hostSysFreq = static_cast<int>(ClampInt64(ENV_HOST_SYS_FREQ, freq, 1, 50, warnings));
    }
}

void ParseHostSys(Config* cfg, std::vector<std::string>* warnings)
{
    const std::string hostSys = GetEnv(ENV_HOST_SYS);
    if (hostSys.empty()) {
        return;
    }
    static const std::vector<std::string> allowed = {"cpu", "mem", "disk", "network", "osrt", "numa"};
    cfg->hostSysTypes = ParseNameList(ENV_HOST_SYS, hostSys, allowed, warnings);
    if (!cfg->hostSysTypes.empty()) {
        ParseHostSysFreq(cfg, warnings);
    }
}

void ParseCpuFreq(Config* cfg, std::vector<std::string>* warnings)
{
    int64_t freq = cfg->cpuFreq;
    if (ParseInt64(ENV_CPU_FREQ, GetEnv(ENV_CPU_FREQ), cfg->cpuFreq, &freq, warnings)) {
        cfg->cpuFreq = static_cast<int>(ClampInt64(ENV_CPU_FREQ, freq, 1, 1000, warnings));
    }
}

void ParseCpuCallgraph(Config* cfg, std::vector<std::string>* warnings)
{
    const std::string callgraph = ToLower(Trim(GetEnv(ENV_CPU_CALLGRAPH)));
    if (callgraph.empty()) {
        return;
    }
    if (callgraph == "dwarf" || callgraph == "fp" || callgraph == "none") {
        cfg->cpuCallgraph = callgraph;
    } else {
        Warn(warnings, std::string(ENV_CPU_CALLGRAPH) + ": unknown value '" + callgraph + "', use default dwarf");
    }
}

void ParseCpu(Config* cfg, std::vector<std::string>* warnings)
{
    const std::string cpuEnable = GetEnv(ENV_CPU_ENABLE);
    if (!cpuEnable.empty()) {
        cfg->cpuEnable = ParseBool(ENV_CPU_ENABLE, cpuEnable, cfg->cpuEnable, warnings);
    }
    if (!cfg->cpuEnable) {
        return;
    }
    ParseCpuFreq(cfg, warnings);
    ParseCpuCallgraph(cfg, warnings);
    cfg->cpuExtraArgs = FilterPerfArgs(GetEnv(ENV_CPU_EXTRA_ARGS), warnings);
}

void ParseAutoDuration(Config* cfg, std::vector<std::string>* warnings)
{
    int64_t duration = cfg->autoDurationSeconds;
    if (ParseInt64(ENV_AUTO_DURATION, GetEnv(ENV_AUTO_DURATION), cfg->autoDurationSeconds, &duration, warnings)) {
        cfg->autoDurationSeconds = static_cast<int>(ClampInt64(ENV_AUTO_DURATION, duration, 1, 86400, warnings));
    }
}

void ParseAutoDelay(Config* cfg, std::vector<std::string>* warnings)
{
    int64_t delay = cfg->autoDelaySeconds;
    if (ParseInt64(ENV_AUTO_DELAY, GetEnv(ENV_AUTO_DELAY), cfg->autoDelaySeconds, &delay, warnings)) {
        cfg->autoDelaySeconds = static_cast<int>(ClampInt64(ENV_AUTO_DELAY, delay, 0, 86400, warnings));
    }
}

void ParseAutoWindow(Config* cfg, std::vector<std::string>* warnings)
{
    if (cfg->mode != Config::Mode::automatic) {
        return;
    }
    ParseAutoDuration(cfg, warnings);
    ParseAutoDelay(cfg, warnings);
}

void ParseStorageLimit(Config* cfg, std::vector<std::string>* warnings)
{
    int64_t storageLimit = static_cast<int64_t>(cfg->storageLimitMb);
    if (ParseInt64(ENV_STORAGE_LIMIT, GetEnv(ENV_STORAGE_LIMIT), static_cast<int64_t>(cfg->storageLimitMb),
                   &storageLimit, warnings)) {
        if (storageLimit <= 0) {
            Warn(warnings, std::string(ENV_STORAGE_LIMIT) + ": must be positive, use default 10240");
        } else {
            cfg->storageLimitMb = static_cast<uint64_t>(storageLimit);
        }
    }
}

void ParseSocketTool(Config* cfg)
{
    cfg->socketPath = Trim(GetEnv(ENV_SOCKET));
    cfg->toolPath = Trim(GetEnv(ENV_TOOL_PATH));
}

}  // namespace internal

Config ParseConfigFromEnv(std::vector<std::string>* warnings)
{
    Config cfg;

    internal::ParseEnable(&cfg, warnings);
    internal::ParseMode(&cfg, warnings);
    internal::ParseOutputDir(&cfg);
    internal::ParseDeviceIds(&cfg, warnings);
    internal::ParseDataTypes(&cfg, warnings);
    internal::ParseAicMetrics(&cfg, warnings);
    internal::ParseHostSys(&cfg, warnings);
    internal::ParseCpu(&cfg, warnings);
    internal::ParseAutoWindow(&cfg, warnings);
    internal::ParseStorageLimit(&cfg, warnings);
    internal::ParsePostProcess(internal::GetEnv(internal::ENV_POST_PROCESS), &cfg, warnings);
    internal::ParseSocketTool(&cfg);

    return cfg;
}

}  // namespace ascend_prof
