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

// profiler_manager.cpp — 状态机与窗口编排

#include "profiler_manager.h"

#include <chrono>

#include "logger.h"

namespace ascend_prof {
namespace {

int64_t NowMs()
{
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

void LogState(const std::string& msg)
{
    Logger::Instance().Log(LogLevel::info, "[manager] " + msg);
}

}  // namespace

ProfilerManager& ProfilerManager::Instance()
{
    static ProfilerManager instance;
    return instance;
}

bool ProfilerManager::Initialize(const Config& cfg)
{
    std::lock_guard<std::mutex> lock(mu_);
    config_ = cfg;
    if (!cfg.enable) {
        state_ = WindowState::disabled;
        LogState("disabled: enable=off");
        return false;
    }
    if (backend_ == nullptr) {
        state_ = WindowState::disabled;
        LogState("disabled: no backend");
        return false;
    }
    if (!backend_->Init(cfg.outputDir)) {
        state_ = WindowState::disabled;
        LogState("disabled: backend init failed: " + backend_->LastError());
        return false;
    }
    state_ = WindowState::ready;
    LogState("ready");
    return true;
}

bool ProfilerManager::StartWindow(int duration_seconds)
{
    std::lock_guard<std::mutex> lock(mu_);
    if (state_ != WindowState::ready) {
        LogState("start rejected: state not ready");
        return false;
    }
    if (!backend_->StartWindow(config_)) {
        // 设备冲突类（可恢复）：告警回 READY，下次可重试
        LogState("start failed (recoverable): " + backend_->LastError());
        state_ = WindowState::ready;
        return false;
    }
    state_ = WindowState::collecting;
    last_window_ = WindowStats();
    last_window_.startMs = NowMs();
    // duration<=0 时使用已配置的自动时长（`set duration=`），与 SetAutoDuration 配合。
    window_.Arm(duration_seconds > 0 ? duration_seconds : config_.autoDurationSeconds);
    LogState("collecting started");
    return true;
}

bool ProfilerManager::StopWindow()
{
    std::lock_guard<std::mutex> lock(mu_);
    if (state_ != WindowState::collecting && state_ != WindowState::stopping) {
        LogState("stop rejected: state not collecting");
        return false;
    }
    state_ = WindowState::stopping;
    std::string profDir;
    if (!backend_->StopWindow(&profDir)) {
        // aclprofStop 失败 → 后端不可信，降级 DISABLED 不重试
        LogState("stop failed -> disabled: " + backend_->LastError());
        state_ = WindowState::disabled;
        window_.Disarm();
        return false;
    }
    window_.Disarm();
    last_window_.stopMs = NowMs();
    last_window_.profDir = profDir;
    state_ = WindowState::ready;
    LogState("ready (window closed)");
    return true;
}

WindowState ProfilerManager::State() const
{
    return state_.load();
}

WindowStats ProfilerManager::LastWindow() const
{
    std::lock_guard<std::mutex> lock(mu_);
    return last_window_;
}

Config ProfilerManager::config() const
{
    std::lock_guard<std::mutex> lock(mu_);
    return config_;
}

void ProfilerManager::OnDeadlineReached()
{
    StopWindow();
}

bool ProfilerManager::SetAutoDuration(int duration_seconds)
{
    std::lock_guard<std::mutex> lock(mu_);
    if (state_ != WindowState::ready) {
        return false;  // 仅 READY 时生效（窗口未启动）
    }
    if (duration_seconds <= 0) {
        return false;
    }
    config_.autoDurationSeconds = duration_seconds;
    return true;
}

bool ProfilerManager::WindowExpired() const
{
    std::lock_guard<std::mutex> lock(mu_);
    // 仅在采集状态按 deadline 判定，避免降级/未启动时管理线程反复触发。
    return state_ == WindowState::collecting && window_.Expired();
}

void ProfilerManager::SetBackendForTest(std::shared_ptr<ProfilingBackend> backend)
{
    std::lock_guard<std::mutex> lock(mu_);
    backend_ = std::move(backend);
}

void ProfilerManager::ResetForTest()
{
    std::lock_guard<std::mutex> lock(mu_);
    backend_.reset();
    state_ = WindowState::disabled;
    last_window_ = WindowStats();
    config_ = Config();
    window_.Disarm();
}

}  // namespace ascend_prof
