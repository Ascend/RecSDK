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

// test_logger — 插件日志单测（无需 NPU，宿主机可运行）
// 覆盖：Open 前走 stderr、Open 后落文件、格式、Close、线程安全冒烟。
#include <cstdio>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "logger.h"

using namespace ascend_prof;

namespace {

std::string ReadFile(const std::string& path)
{
    std::ifstream in(path);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

class LoggerTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        Logger::Instance().Close();
        const std::string base = ::testing::TempDir();
        dir_ = base + "ascend_prof_logger_test/";
        // 清理历史残留
        std::remove((dir_ + "ascend_prof.log").c_str());
    }
    void TearDown() override
    {
        Logger::Instance().Close();
    }
    std::string dir_;
};

TEST_F(LoggerTest, BeforeOpenGoesToStderr)
{
    // Open 前日志走 stderr，不落文件、IsFileOpen 为 false。
    Logger& log = Logger::Instance();
    EXPECT_FALSE(log.IsFileOpen());
    EXPECT_TRUE(log.Path().empty());

    testing::internal::CaptureStderr();
    log.Log(LogLevel::info, "pre-open message");
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_FALSE(err.empty());
    EXPECT_NE(err.find("pre-open message"), std::string::npos);
    // 未 Open 时不产生文件
    std::ifstream f(dir_ + "ascend_prof.log");
    EXPECT_FALSE(f.good());
}

TEST_F(LoggerTest, OpenWritesFileWithFormat)
{
    Logger& log = Logger::Instance();
    log.Open(dir_);
    EXPECT_TRUE(log.IsFileOpen());
    EXPECT_EQ(log.Path(), dir_ + "ascend_prof.log");

    log.Log(LogLevel::info, "hello profiling");
    log.Log(LogLevel::warn, "a warning");
    log.Close();
    EXPECT_FALSE(log.IsFileOpen());

    const std::string content = ReadFile(dir_ + "ascend_prof.log");
    EXPECT_NE(content.find("hello profiling"), std::string::npos);
    EXPECT_NE(content.find("a warning"), std::string::npos);
    // 格式 [YYYY-MM-DD HH:MM:SS.mmm][INFO]
    EXPECT_NE(content.find("[INFO]"), std::string::npos);
    EXPECT_NE(content.find("[WARN]"), std::string::npos);
    EXPECT_NE(content.find('['), std::string::npos);
    EXPECT_NE(content.find("][INFO]"), std::string::npos);
    EXPECT_NE(content.find("][WARN]"), std::string::npos);
}

TEST_F(LoggerTest, OpenIdempotentAndReopen)
{
    Logger& log = Logger::Instance();
    log.Open(dir_);
    log.Open(dir_);  // 重复 Open 不崩溃、不重复拼接路径
    EXPECT_TRUE(log.IsFileOpen());
    EXPECT_EQ(log.Path(), dir_ + "ascend_prof.log");
    log.Close();
    log.Open(dir_ + "nested/subdir/");
    EXPECT_TRUE(log.IsFileOpen());
    EXPECT_EQ(log.Path(), dir_ + "nested/subdir/ascend_prof.log");
    log.Close();
}

TEST_F(LoggerTest, ThreadSafetySmoke)
{
    Logger& log = Logger::Instance();
    log.Open(dir_);
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&log, t]() {
            for (int i = 0; i < 200; ++i) {
                log.Log(LogLevel::debug, "thread " + std::to_string(t) + " iter " + std::to_string(i));
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    log.Close();
    const std::string content = ReadFile(dir_ + "ascend_prof.log");
    // 8 * 200 行都写入（无丢失/串行化）
    size_t count = 0;
    size_t pos = 0;
    while ((pos = content.find("[DEBUG]", pos)) != std::string::npos) {
        ++count;
        ++pos;
    }
    EXPECT_EQ(count, 1600u);
}

}  // namespace
