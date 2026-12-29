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
 * This file is for ascend profiler config definition and env parsing interface.
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ascend_prof {

// 插件配置：全部来源于环境变量，非法值回退默认并记告警。
struct Config {
    bool enable = false;  // ASCEND_PROF_ENABLE（总开关）
    enum class Mode {
        automatic,  // 自动窗口
        onDemand,   // 按需窗口
    };
    Mode mode = Mode::onDemand;                      // ASCEND_PROF_MODE
    std::string outputDir = "/var/log/ascend_prof";  // ASCEND_PROF_OUTPUT_DIR
    std::vector<int> deviceIds = {0};                // ASCEND_PROF_DEVICE_IDS（逗号分隔）
    // 采集模块（dataTypes → acl_prof.h 位掩码，映射在 AclProfilingBackend）
    std::vector<std::string> dataTypes = {"task_time", "aicore_metrics", "acl_api"};
    std::string aicMetrics = "pipe_utilization";  // ASCEND_PROF_AIC_METRICS
    // Host 系统级采样（CPU 利用率/频率/内存；经 aclprofSetConfig）
    std::vector<std::string> hostSysTypes;  // ASCEND_PROF_HOST_SYS（如 "cpu,mem"；空 = 关）
    int hostSysFreq = 50;                   // ASCEND_PROF_HOST_SYS_FREQ（1~50 Hz）
    // CPU 函数级热点（Linux perf，可选）
    bool cpuEnable = false;              // ASCEND_PROF_CPU_ENABLE
    int cpuFreq = 99;                    // ASCEND_PROF_CPU_FREQ（perf -F）
    std::string cpuCallgraph = "dwarf";  // ASCEND_PROF_CPU_CALLGRAPH（dwarf | fp | none）
    std::string cpuExtraArgs;  // ASCEND_PROF_CPU_EXTRA_ARGS（仅白名单内 perf 选项可透传，其余拒绝并告警）
    int autoDurationSeconds = 60;     // ASCEND_PROF_AUTO_DURATION
    int autoDelaySeconds = 0;         // ASCEND_PROF_AUTO_DELAY（覆盖模型加载+warmup）
    uint64_t storageLimitMb = 10240;  // ASCEND_PROF_STORAGE_LIMIT_MB
    bool postTimeline = true;         // ASCEND_PROF_POST_PROCESS 含 timeline
    bool postSummary = true;          // 含 summary
    std::string socketPath;           // ASCEND_PROF_SOCKET（空 = /tmp/ascend_prof_<pid>.sock）
    std::string toolPath;             // ASCEND_PROF_TOOL_PATH（空 = 自动探测）
};

// 解析环境变量为 Config；warnings 非空时收集所有「非法值回退默认」告警。
Config ParseConfigFromEnv(std::vector<std::string>* warnings = nullptr);

// 逗号分隔字符串 → 列表（去除空白；空输入返回空列表）
std::vector<std::string> SplitList(const std::string& value);

// 逗号分隔十进制整数列表 → 列表（非法项跳过并在 warnings 记告警）
std::vector<int> ParseIntList(const std::string& value, std::vector<std::string>* warnings);

// 便于日志/单测输出
std::string ToString(const Config& cfg);

}  // namespace ascend_prof
