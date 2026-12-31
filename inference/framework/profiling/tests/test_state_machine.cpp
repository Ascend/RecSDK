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

// test_state_machine — 状态机 + WindowController 单测（FakeBackend，无需 NPU）
// 覆盖：READY→COLLECTING→STOPPING→READY；非法状态拒绝；init/stop 失败降级 DISABLED；
//       落盘失败（目录为空）仍回 READY；State/LastWindow 查询。
#include <memory>
#include <thread>
#include <chrono>

#include <gtest/gtest.h>

#include "profiler_manager.h"
#include "window_controller.h"
#include "fake_profiling_backend.h"

using namespace ascend_prof;

namespace {

Config MakeConfig(bool enable = true)
{
    Config cfg;
    cfg.enable = enable;
    return cfg;
}

class StateMachineTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        reset();
    }
    void TearDown() override
    {
        reset();
    }

    void reset()
    {
        ProfilerManager::Instance().ResetForTest();
    }
};

}  // namespace

TEST_F(StateMachineTest, InitSuccessGoesReady)
{
    ProfilerManager& pm = ProfilerManager::Instance();
    auto fake = std::make_shared<FakeProfilingBackend>();
    pm.SetBackendForTest(fake);
    EXPECT_TRUE(pm.Initialize(MakeConfig()));
    EXPECT_EQ(pm.State(), WindowState::ready);
    EXPECT_EQ(fake->init_calls, 1);
}

TEST_F(StateMachineTest, InitFailureGoesDisabled)
{
    ProfilerManager& pm = ProfilerManager::Instance();
    auto fake = std::make_shared<FakeProfilingBackend>();
    fake->init_result = false;
    pm.SetBackendForTest(fake);
    EXPECT_FALSE(pm.Initialize(MakeConfig()));
    EXPECT_EQ(pm.State(), WindowState::disabled);
}

TEST_F(StateMachineTest, DisabledWhenNotEnabled)
{
    ProfilerManager& pm = ProfilerManager::Instance();
    auto fake = std::make_shared<FakeProfilingBackend>();
    pm.SetBackendForTest(fake);
    EXPECT_FALSE(pm.Initialize(MakeConfig(false)));
    EXPECT_EQ(pm.State(), WindowState::disabled);
    EXPECT_EQ(fake->init_calls, 0);  // enable=off：不触碰后端
}

TEST_F(StateMachineTest, StartBeforeInitRejected)
{
    ProfilerManager& pm = ProfilerManager::Instance();
    // 未 init（DISABLED）
    EXPECT_FALSE(pm.StartWindow(10));
    EXPECT_EQ(pm.State(), WindowState::disabled);
}

TEST_F(StateMachineTest, HappyPathReadyCollectingStoppingReady)
{
    ProfilerManager& pm = ProfilerManager::Instance();
    auto fake = std::make_shared<FakeProfilingBackend>();
    pm.SetBackendForTest(fake);
    ASSERT_TRUE(pm.Initialize(MakeConfig()));

    EXPECT_TRUE(pm.StartWindow(10));
    EXPECT_EQ(pm.State(), WindowState::collecting);
    EXPECT_EQ(fake->start_calls, 1);

    EXPECT_TRUE(pm.StopWindow());
    EXPECT_EQ(pm.State(), WindowState::ready);
    EXPECT_EQ(fake->stop_calls, 1);
    EXPECT_EQ(pm.LastWindow().profDir, fake->stop_dir);
}

TEST_F(StateMachineTest, StartWhileCollectingRejected)
{
    ProfilerManager& pm = ProfilerManager::Instance();
    auto fake = std::make_shared<FakeProfilingBackend>();
    pm.SetBackendForTest(fake);
    ASSERT_TRUE(pm.Initialize(MakeConfig()));
    ASSERT_TRUE(pm.StartWindow(10));
    // COLLECTING 中再次 start → false，状态不变
    EXPECT_FALSE(pm.StartWindow(5));
    EXPECT_EQ(pm.State(), WindowState::collecting);
    EXPECT_EQ(fake->start_calls, 1);
}

TEST_F(StateMachineTest, StopBackendFailureGoesDisabled)
{
    ProfilerManager& pm = ProfilerManager::Instance();
    auto fake = std::make_shared<FakeProfilingBackend>();
    fake->stop_result = false;
    pm.SetBackendForTest(fake);
    ASSERT_TRUE(pm.Initialize(MakeConfig()));
    ASSERT_TRUE(pm.StartWindow(10));
    EXPECT_FALSE(pm.StopWindow());
    EXPECT_EQ(pm.State(), WindowState::disabled);  // aclprofStop 失败 → 降级不重试
}

TEST_F(StateMachineTest, DiskFailStillReady)
{
    ProfilerManager& pm = ProfilerManager::Instance();
    auto fake = std::make_shared<FakeProfilingBackend>();
    fake->stop_dir = "";  // 落盘产物目录为空（落盘异常）
    pm.SetBackendForTest(fake);
    ASSERT_TRUE(pm.Initialize(MakeConfig()));
    ASSERT_TRUE(pm.StartWindow(10));
    // 后端 stop 成功但落盘异常 → 状态回 READY（可继续采集）
    EXPECT_TRUE(pm.StopWindow());
    EXPECT_EQ(pm.State(), WindowState::ready);
}

TEST_F(StateMachineTest, StopWhenNotCollectingRejected)
{
    ProfilerManager& pm = ProfilerManager::Instance();
    auto fake = std::make_shared<FakeProfilingBackend>();
    pm.SetBackendForTest(fake);
    ASSERT_TRUE(pm.Initialize(MakeConfig()));
    // READY 状态 stop → false
    EXPECT_FALSE(pm.StopWindow());
    EXPECT_EQ(pm.State(), WindowState::ready);
    EXPECT_EQ(fake->stop_calls, 0);
}

TEST_F(StateMachineTest, OnDeadlineReachedStops)
{
    ProfilerManager& pm = ProfilerManager::Instance();
    auto fake = std::make_shared<FakeProfilingBackend>();
    pm.SetBackendForTest(fake);
    ASSERT_TRUE(pm.Initialize(MakeConfig()));
    ASSERT_TRUE(pm.StartWindow(10));
    pm.OnDeadlineReached();
    EXPECT_EQ(pm.State(), WindowState::ready);
    EXPECT_EQ(fake->stop_calls, 1);
}

TEST_F(StateMachineTest, LastWindowAndConfigQuery)
{
    ProfilerManager& pm = ProfilerManager::Instance();
    auto fake = std::make_shared<FakeProfilingBackend>();
    fake->stop_dir = "PROF_0_123_456";
    pm.SetBackendForTest(fake);
    const Config cfg = MakeConfig();
    ASSERT_TRUE(pm.Initialize(cfg));
    ASSERT_TRUE(pm.StartWindow(10));
    ASSERT_TRUE(pm.StopWindow());
    const WindowStats stats = pm.LastWindow();
    EXPECT_EQ(stats.profDir, "PROF_0_123_456");
    EXPECT_GT(stats.startMs, 0);
    EXPECT_GE(stats.stopMs, stats.startMs);
    EXPECT_TRUE(pm.config().enable);
    EXPECT_FALSE(stats.exported);
}

TEST_F(StateMachineTest, WindowControllerArmExpireDisarm)
{
    WindowController wc;
    EXPECT_FALSE(wc.Expired());
    wc.Arm(0);  // 手动模式：不设 deadline
    EXPECT_FALSE(wc.Expired());
    wc.Arm(1);
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    EXPECT_TRUE(wc.Expired());
    wc.Disarm();
    EXPECT_FALSE(wc.Expired());
}
