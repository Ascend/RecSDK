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

// test_config — 配置解析单测（googletest，无需 NPU，宿主机可运行）
// 覆盖：默认值、非法布尔/整数/白名单回退默认并告警、列表解析、ToString。
#include <cstdlib>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "config.h"

using namespace ascend_prof;

namespace {

// 全部 ASCEND_PROF_* 环境变量名（测试用）
const char* const ALL_VARS[] = {
    "ASCEND_PROF_ENABLE",        "ASCEND_PROF_MODE",          "ASCEND_PROF_OUTPUT_DIR",
    "ASCEND_PROF_DEVICE_IDS",    "ASCEND_PROF_DATATYPE",      "ASCEND_PROF_AIC_METRICS",
    "ASCEND_PROF_HOST_SYS",      "ASCEND_PROF_HOST_SYS_FREQ", "ASCEND_PROF_CPU_ENABLE",
    "ASCEND_PROF_CPU_FREQ",      "ASCEND_PROF_CPU_CALLGRAPH", "ASCEND_PROF_CPU_EXTRA_ARGS",
    "ASCEND_PROF_AUTO_DURATION", "ASCEND_PROF_AUTO_DELAY",    "ASCEND_PROF_STORAGE_LIMIT_MB",
    "ASCEND_PROF_POST_PROCESS",  "ASCEND_PROF_SOCKET",        "ASCEND_PROF_TOOL_PATH",
};

void ResetAllEnv()
{
    for (const char* var : ALL_VARS) {
        unsetenv(var);
    }
}

}  // namespace

TEST(ConfigTest, Defaults)
{
    ResetAllEnv();
    std::vector<std::string> warnings;
    const Config cfg = ParseConfigFromEnv(&warnings);
    EXPECT_FALSE(cfg.enable);
    EXPECT_EQ(cfg.mode, Config::Mode::onDemand);
    EXPECT_EQ(cfg.outputDir, "/var/log/ascend_prof");
    ASSERT_EQ(cfg.deviceIds.size(), 1u);
    EXPECT_EQ(cfg.deviceIds[0], 0);
    ASSERT_EQ(cfg.dataTypes.size(), 3u);
    EXPECT_EQ(cfg.dataTypes[0], "task_time");
    EXPECT_EQ(cfg.aicMetrics, "pipe_utilization");
    EXPECT_TRUE(cfg.hostSysTypes.empty());
    EXPECT_FALSE(cfg.cpuEnable);
    EXPECT_EQ(cfg.storageLimitMb, 10240u);
    EXPECT_TRUE(cfg.postTimeline && cfg.postSummary);
    EXPECT_TRUE(cfg.socketPath.empty() && cfg.toolPath.empty());
    EXPECT_TRUE(warnings.empty());
}

TEST(ConfigTest, EnableAndMode)
{
    ResetAllEnv();
    setenv("ASCEND_PROF_ENABLE", "on", 1);
    std::vector<std::string> warnings;
    EXPECT_TRUE(ParseConfigFromEnv(&warnings).enable);
    EXPECT_TRUE(warnings.empty());

    ResetAllEnv();
    setenv("ASCEND_PROF_MODE", "auto", 1);
    EXPECT_EQ(ParseConfigFromEnv(&warnings).mode, Config::Mode::automatic);

    ResetAllEnv();
    setenv("ASCEND_PROF_MODE", "bogus", 1);
    warnings.clear();
    const Config bogus = ParseConfigFromEnv(&warnings);
    EXPECT_EQ(bogus.mode, Config::Mode::onDemand);
    EXPECT_FALSE(warnings.empty());
}

TEST(ConfigTest, InvalidBoolFallsBack)
{
    ResetAllEnv();
    setenv("ASCEND_PROF_ENABLE", "maybe", 1);
    std::vector<std::string> warnings;
    const Config cfg = ParseConfigFromEnv(&warnings);
    EXPECT_FALSE(cfg.enable);
    EXPECT_FALSE(warnings.empty());
}

TEST(ConfigTest, DeviceIds)
{
    ResetAllEnv();
    setenv("ASCEND_PROF_DEVICE_IDS", "0,3,5", 1);
    std::vector<std::string> warnings;
    const Config cfg = ParseConfigFromEnv(&warnings);
    ASSERT_EQ(cfg.deviceIds.size(), 3u);
    EXPECT_EQ(cfg.deviceIds[1], 3);
    EXPECT_EQ(cfg.deviceIds[2], 5);

    ResetAllEnv();
    setenv("ASCEND_PROF_DEVICE_IDS", "0,x,5", 1);
    warnings.clear();
    const Config filtered = ParseConfigFromEnv(&warnings);
    ASSERT_EQ(filtered.deviceIds.size(), 2u);
    EXPECT_EQ(filtered.deviceIds[1], 5);
    EXPECT_FALSE(warnings.empty());
}

TEST(ConfigTest, DataTypesFilterUnknown)
{
    ResetAllEnv();
    setenv("ASCEND_PROF_DATATYPE", "task_time,hccl,foo", 1);
    std::vector<std::string> warnings;
    const Config cfg = ParseConfigFromEnv(&warnings);
    ASSERT_EQ(cfg.dataTypes.size(), 2u);
    EXPECT_EQ(cfg.dataTypes[0], "task_time");
    EXPECT_EQ(cfg.dataTypes[1], "hccl");
    EXPECT_FALSE(warnings.empty());
}

TEST(ConfigTest, HostSysAndFreqClamp)
{
    ResetAllEnv();
    setenv("ASCEND_PROF_HOST_SYS", "cpu,mem", 1);
    setenv("ASCEND_PROF_HOST_SYS_FREQ", "30", 1);
    std::vector<std::string> warnings;
    const Config cfg = ParseConfigFromEnv(&warnings);
    ASSERT_EQ(cfg.hostSysTypes.size(), 2u);
    EXPECT_EQ(cfg.hostSysTypes[0], "cpu");
    EXPECT_EQ(cfg.hostSysFreq, 30);

    ResetAllEnv();
    setenv("ASCEND_PROF_HOST_SYS", "cpu", 1);
    setenv("ASCEND_PROF_HOST_SYS_FREQ", "999", 1);
    warnings.clear();
    const Config clamped = ParseConfigFromEnv(&warnings);
    EXPECT_EQ(clamped.hostSysFreq, 50);
    EXPECT_FALSE(warnings.empty());
}

TEST(ConfigTest, CpuPerfFreqAndCallgraph)
{
    ResetAllEnv();
    setenv("ASCEND_PROF_CPU_ENABLE", "on", 1);
    setenv("ASCEND_PROF_CPU_FREQ", "500", 1);
    std::vector<std::string> warnings;
    const Config cfg = ParseConfigFromEnv(&warnings);
    EXPECT_TRUE(cfg.cpuEnable);
    EXPECT_EQ(cfg.cpuFreq, 500);

    ResetAllEnv();
    setenv("ASCEND_PROF_CPU_ENABLE", "on", 1);
    setenv("ASCEND_PROF_CPU_CALLGRAPH", "bogus", 1);
    warnings.clear();
    const Config bad = ParseConfigFromEnv(&warnings);
    EXPECT_EQ(bad.cpuCallgraph, "dwarf");
    EXPECT_FALSE(warnings.empty());
}

TEST(ConfigTest, StorageLimit)
{
    ResetAllEnv();
    setenv("ASCEND_PROF_STORAGE_LIMIT_MB", "2048", 1);
    std::vector<std::string> warnings;
    EXPECT_EQ(ParseConfigFromEnv(&warnings).storageLimitMb, 2048u);

    ResetAllEnv();
    setenv("ASCEND_PROF_STORAGE_LIMIT_MB", "abc", 1);
    warnings.clear();
    EXPECT_EQ(ParseConfigFromEnv(&warnings).storageLimitMb, 10240u);
    EXPECT_FALSE(warnings.empty());

    ResetAllEnv();
    setenv("ASCEND_PROF_STORAGE_LIMIT_MB", "0", 1);
    warnings.clear();
    EXPECT_EQ(ParseConfigFromEnv(&warnings).storageLimitMb, 10240u);
}

TEST(ConfigTest, PostProcess)
{
    ResetAllEnv();
    setenv("ASCEND_PROF_POST_PROCESS", "none", 1);
    std::vector<std::string> warnings;
    const Config none = ParseConfigFromEnv(&warnings);
    EXPECT_FALSE(none.postTimeline && none.postSummary);

    ResetAllEnv();
    setenv("ASCEND_PROF_POST_PROCESS", "timeline", 1);
    const Config tl = ParseConfigFromEnv(&warnings);
    EXPECT_TRUE(tl.postTimeline);
    EXPECT_FALSE(tl.postSummary);

    // 全非法值：不识别任何项，回退保持默认（timeline+summary 均开）并记告警。
    ResetAllEnv();
    setenv("ASCEND_PROF_POST_PROCESS", "bogus", 1);
    warnings.clear();
    const Config bad = ParseConfigFromEnv(&warnings);
    EXPECT_TRUE(bad.postTimeline && bad.postSummary);
    EXPECT_FALSE(warnings.empty());
}

TEST(ConfigTest, AicMetricsFilterUnknown)
{
    ResetAllEnv();
    setenv("ASCEND_PROF_AIC_METRICS", "memory_bandwidth", 1);
    std::vector<std::string> warnings;
    const Config valid = ParseConfigFromEnv(&warnings);
    EXPECT_EQ(valid.aicMetrics, "memory_bandwidth");
    EXPECT_TRUE(warnings.empty());

    ResetAllEnv();
    setenv("ASCEND_PROF_AIC_METRICS", "bogus", 1);
    warnings.clear();
    const Config invalid = ParseConfigFromEnv(&warnings);
    EXPECT_EQ(invalid.aicMetrics, "pipe_utilization");
    EXPECT_FALSE(warnings.empty());
}

TEST(ConfigTest, AutoWindowClamp)
{
    ResetAllEnv();
    setenv("ASCEND_PROF_MODE", "auto", 1);
    setenv("ASCEND_PROF_AUTO_DURATION", "10", 1);
    setenv("ASCEND_PROF_AUTO_DELAY", "5", 1);
    std::vector<std::string> warnings;
    const Config valid = ParseConfigFromEnv(&warnings);
    EXPECT_EQ(valid.autoDurationSeconds, 10);
    EXPECT_EQ(valid.autoDelaySeconds, 5);
    EXPECT_TRUE(warnings.empty());

    ResetAllEnv();
    setenv("ASCEND_PROF_MODE", "auto", 1);
    setenv("ASCEND_PROF_AUTO_DURATION", "999999999", 1);
    setenv("ASCEND_PROF_AUTO_DELAY", "-3", 1);
    warnings.clear();
    const Config clamped = ParseConfigFromEnv(&warnings);
    EXPECT_EQ(clamped.autoDurationSeconds, 86400);  // 越上界钳位
    EXPECT_EQ(clamped.autoDelaySeconds, 0);         // 越下界钳位
    EXPECT_FALSE(warnings.empty());
}

TEST(ConfigTest, OutputDirSocketTool)
{
    ResetAllEnv();
    setenv("ASCEND_PROF_OUTPUT_DIR", "/tmp/prof_out", 1);
    setenv("ASCEND_PROF_SOCKET", "/tmp/prof.sock", 1);
    setenv("ASCEND_PROF_TOOL_PATH", "/usr/bin/msprof", 1);
    std::vector<std::string> warnings;
    const Config cfg = ParseConfigFromEnv(&warnings);
    EXPECT_EQ(cfg.outputDir, "/tmp/prof_out");
    EXPECT_EQ(cfg.socketPath, "/tmp/prof.sock");
    EXPECT_EQ(cfg.toolPath, "/usr/bin/msprof");
    EXPECT_TRUE(warnings.empty());
}

TEST(ConfigTest, HostSysAllInvalidFallsBack)
{
    ResetAllEnv();
    setenv("ASCEND_PROF_HOST_SYS", "bogus1,bogus2", 1);
    std::vector<std::string> warnings;
    const Config cfg = ParseConfigFromEnv(&warnings);
    // 全部非法项被过滤后为空，Host 采样保持关闭（不再继续解析频率）。
    EXPECT_TRUE(cfg.hostSysTypes.empty());
    EXPECT_FALSE(warnings.empty());
    EXPECT_EQ(cfg.hostSysFreq, 50);
}
