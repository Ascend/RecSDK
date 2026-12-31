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
 * 本文件用于控制通道（ControlServer）单测。
 */

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <gtest/gtest.h>

#include "control_server.h"
#include "fake_profiling_backend.h"
#include "profiler_manager.h"

using namespace ascend_prof;

namespace {

Config MakeConfig()
{
    Config cfg;
    cfg.enable = true;
    return cfg;
}

class ControlServerTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        ProfilerManager::Instance().ResetForTest();
    }
    void TearDown() override
    {
        ProfilerManager::Instance().ResetForTest();
    }

    void InitReady(Config* cfg = nullptr)
    {
        auto fake = std::make_shared<FakeProfilingBackend>();
        ProfilerManager::Instance().SetBackendForTest(fake);
        Config c = cfg != nullptr ? *cfg : MakeConfig();
        ASSERT_TRUE(ProfilerManager::Instance().Initialize(c));
    }
};

}  // namespace

TEST_F(ControlServerTest, StatusShowsState)
{
    InitReady();
    ControlServer server(ProfilerManager::Instance());
    const std::string resp = server.HandleCommand("status");
    EXPECT_NE(resp.find("OK state="), std::string::npos);
    EXPECT_NE(resp.find("READY"), std::string::npos);
    EXPECT_NE(resp.find("last_window="), std::string::npos);
}

TEST_F(ControlServerTest, StartStopSequence)
{
    InitReady();
    ControlServer server(ProfilerManager::Instance());
    const std::string start = server.HandleCommand("start 30");
    EXPECT_NE(start.find("OK STARTED"), std::string::npos);
    EXPECT_EQ(ProfilerManager::Instance().State(), WindowState::collecting);

    const std::string stop = server.HandleCommand("stop");
    EXPECT_NE(stop.find("OK STOPPED"), std::string::npos);
    EXPECT_EQ(ProfilerManager::Instance().State(), WindowState::ready);
}

TEST_F(ControlServerTest, StartWhenDisabledErrNoInit)
{
    ControlServer server(ProfilerManager::Instance());
    const std::string resp = server.HandleCommand("start");
    EXPECT_NE(resp.find("ERR ERR_NO_INIT"), std::string::npos);
    EXPECT_EQ(ProfilerManager::Instance().State(), WindowState::disabled);
}

TEST_F(ControlServerTest, StartWhileCollectingErrBusy)
{
    InitReady();
    ControlServer server(ProfilerManager::Instance());
    EXPECT_NE(server.HandleCommand("start 30").find("OK STARTED"), std::string::npos);
    const std::string resp = server.HandleCommand("start 10");
    EXPECT_NE(resp.find("ERR ERR_BUSY"), std::string::npos);
    EXPECT_EQ(ProfilerManager::Instance().State(), WindowState::collecting);
}

TEST_F(ControlServerTest, StopWhenReadyErrBusy)
{
    InitReady();
    ControlServer server(ProfilerManager::Instance());
    const std::string resp = server.HandleCommand("stop");
    EXPECT_NE(resp.find("ERR ERR_BUSY"), std::string::npos);
    EXPECT_EQ(ProfilerManager::Instance().State(), WindowState::ready);
}

TEST_F(ControlServerTest, InvalidCommandErrInvalidArg)
{
    InitReady();
    ControlServer server(ProfilerManager::Instance());
    EXPECT_NE(server.HandleCommand("frobnicate").find("ERR ERR_INVALID_ARG"), std::string::npos);
    EXPECT_NE(server.HandleCommand("").find("ERR ERR_INVALID_ARG"), std::string::npos);
    const std::string longLine(300, 'a');
    EXPECT_NE(server.HandleCommand(longLine).find("ERR ERR_INVALID_ARG"), std::string::npos);
}

TEST_F(ControlServerTest, SetDurationValidAndInvalid)
{
    InitReady();
    ControlServer server(ProfilerManager::Instance());
    EXPECT_EQ(server.HandleCommand("set duration=120"), "OK");
    EXPECT_EQ(ProfilerManager::Instance().config().autoDurationSeconds, 120);
    EXPECT_NE(server.HandleCommand("set duration=abc").find("ERR ERR_INVALID_ARG"), std::string::npos);
    EXPECT_NE(server.HandleCommand("set duration=-5").find("ERR ERR_INVALID_ARG"), std::string::npos);
}

TEST_F(ControlServerTest, HelpListsCommands)
{
    InitReady();
    ControlServer server(ProfilerManager::Instance());
    const std::string resp = server.HandleCommand("help");
    EXPECT_NE(resp.find("start"), std::string::npos);
    EXPECT_NE(resp.find("stop"), std::string::npos);
    EXPECT_NE(resp.find("status"), std::string::npos);
}

TEST_F(ControlServerTest, SocketOccupiedUsesSuffix)
{
    InitReady();
    const std::string base = ::testing::TempDir() + "ascend_prof_sock_test/";
    Config cfg = MakeConfig();
    cfg.socketPath = base + "occupy.sock";
    std::filesystem::create_directories(base);

    unlink(cfg.socketPath.c_str());
    const int preFd = socket(AF_UNIX, SOCK_STREAM, 0);
    ASSERT_GE(preFd, 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", cfg.socketPath.c_str());
    ASSERT_EQ(bind(preFd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);

    {
        ControlServer server(ProfilerManager::Instance());
        ASSERT_TRUE(server.Start(cfg));
        EXPECT_NE(server.SocketPath(), cfg.socketPath);
        EXPECT_EQ(server.SocketPath().find(cfg.socketPath), 0u);
        server.Stop();
    }
    close(preFd);
}

TEST_F(ControlServerTest, Sigusr2TogglesWindow)
{
    InitReady();
    const std::string base = ::testing::TempDir() + "ascend_prof_sig_test/";
    Config cfg = MakeConfig();
    cfg.socketPath = base + "sig.sock";
    ControlServer server(ProfilerManager::Instance());
    ASSERT_TRUE(server.Start(cfg));

    raise(SIGUSR2);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (ProfilerManager::Instance().State() != WindowState::collecting &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    EXPECT_EQ(ProfilerManager::Instance().State(), WindowState::collecting);

    raise(SIGUSR2);
    const auto deadline2 = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (ProfilerManager::Instance().State() != WindowState::ready && std::chrono::steady_clock::now() < deadline2) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    EXPECT_EQ(ProfilerManager::Instance().State(), WindowState::ready);

    server.Stop();
}
