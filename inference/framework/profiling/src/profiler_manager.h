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

#pragma once

#include <atomic>
#include <memory>
#include <mutex>

#include "ascend_prof.h"
#include "config.h"
#include "profiling_backend.h"
#include "window_controller.h"

namespace ascend_prof {

// 采集插件状态机与窗口编排（单实例）
class ProfilerManager {
public:
    static ProfilerManager& Instance();

    // 初始化后端；enable=off 或后端 Init 失败时保持禁用。
    bool Initialize(const Config& cfg);
    // 开始采集窗口（仅 READY 状态允许）。
    bool StartWindow(int duration_seconds = 0);
    // 结束采集窗口（仅采集/落盘状态允许）。
    bool StopWindow();

    WindowState State() const;
    WindowStats LastWindow() const;
    Config config() const;

    // 窗口自动停止期限到达。
    void OnDeadlineReached();

    // 设置 auto 窗口默认时长（`set duration=` 命令）。仅 READY 且 >0 时生效。
    bool SetAutoDuration(int duration_seconds);
    // 当前窗口是否已到 deadline（ControlServer 管理线程轮询）。
    bool WindowExpired() const;

    // ---- 单测注入 ----
    void SetBackendForTest(std::shared_ptr<ProfilingBackend> backend);
    void ResetForTest();

private:
    ProfilerManager() = default;

    mutable std::mutex mu_;
    std::atomic<WindowState> state_{WindowState::disabled};
    std::shared_ptr<ProfilingBackend> backend_;
    Config config_;
    WindowStats last_window_;
    WindowController window_;
};

}  // namespace ascend_prof
