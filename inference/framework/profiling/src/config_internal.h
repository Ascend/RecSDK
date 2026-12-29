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
 * This file is for internal helpers shared by config parsing units.
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ascend_prof {
namespace internal {

constexpr char ENV_ENABLE[] = "ASCEND_PROF_ENABLE";                   // 总开关：on/off
constexpr char ENV_MODE[] = "ASCEND_PROF_MODE";                       // auto | on-demand
constexpr char ENV_OUTPUT_DIR[] = "ASCEND_PROF_OUTPUT_DIR";           // 输出目录
constexpr char ENV_DEVICE_IDS[] = "ASCEND_PROF_DEVICE_IDS";           // 设备号列表，逗号分隔
constexpr char ENV_DATA_TYPES[] = "ASCEND_PROF_DATATYPE";             // 采集模块类型列表
constexpr char ENV_AIC_METRICS[] = "ASCEND_PROF_AIC_METRICS";         // AIC 指标
constexpr char ENV_HOST_SYS[] = "ASCEND_PROF_HOST_SYS";               // Host 系统采样项列表
constexpr char ENV_HOST_SYS_FREQ[] = "ASCEND_PROF_HOST_SYS_FREQ";     // Host 采样频率（Hz）
constexpr char ENV_CPU_ENABLE[] = "ASCEND_PROF_CPU_ENABLE";           // CPU perf 总开关
constexpr char ENV_CPU_FREQ[] = "ASCEND_PROF_CPU_FREQ";               // CPU perf 采样频率（Hz）
constexpr char ENV_CPU_CALLGRAPH[] = "ASCEND_PROF_CPU_CALLGRAPH";     // dwarf | fp | none
constexpr char ENV_CPU_EXTRA_ARGS[] = "ASCEND_PROF_CPU_EXTRA_ARGS";   // 透传 perf 白名单参数
constexpr char ENV_AUTO_DURATION[] = "ASCEND_PROF_AUTO_DURATION";     // auto 模式采集时长（秒）
constexpr char ENV_AUTO_DELAY[] = "ASCEND_PROF_AUTO_DELAY";           // auto 模式启动延迟（秒）
constexpr char ENV_STORAGE_LIMIT[] = "ASCEND_PROF_STORAGE_LIMIT_MB";  // 存储上限（MB）
constexpr char ENV_POST_PROCESS[] = "ASCEND_PROF_POST_PROCESS";       // timeline | summary | none
constexpr char ENV_SOCKET[] = "ASCEND_PROF_SOCKET";                   // socket 路径
constexpr char ENV_TOOL_PATH[] = "ASCEND_PROF_TOOL_PATH";             // 采集工具路径

// 读取环境变量，未设置时返回空串
std::string GetEnv(const char* name);

// 去掉字符串首尾空白
std::string Trim(const std::string& value);

// 转小写
std::string ToLower(std::string value);

// 追加一条告警文本（warnings 为空时静默）
void Warn(std::vector<std::string>* warnings, const std::string& message);

// 判断字符串是否在允许列表中
bool IsOneOf(const std::string& value, const std::vector<std::string>& allowed);

// 解析布尔值，非法回退默认并告警
bool ParseBool(const std::string& name, const std::string& raw, bool fallback, std::vector<std::string>* warnings);

// 解析 64 位整数，非法回退默认并告警
bool ParseInt64(const std::string& name, const std::string& raw, int64_t fallback, int64_t* out,
                std::vector<std::string>* warnings);

// 数值越界钳位到 [low, high] 并告警
int64_t ClampInt64(const std::string& name, int64_t value, int64_t low, int64_t high,
                   std::vector<std::string>* warnings);

// 逗号分隔串逐项按白名单过滤，非法项告警忽略
std::vector<std::string> ParseNameList(const std::string& name, const std::string& raw,
                                       const std::vector<std::string>& allowed, std::vector<std::string>* warnings);

// 过滤 CPU perf 透传参数，拒绝含 shell 元字符或非白名单项
std::string FilterPerfArgs(const std::string& raw, std::vector<std::string>* warnings);

}  // namespace internal
}  // namespace ascend_prof
