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
 * This file is for ascend profiler public interfaces.
 */

#pragma once

#include <cstdint>
#include <string>

namespace ascend_prof {

// 窗口状态（插件内部状态机；ProfilerManager 维护）
enum class WindowState {
    disabled,    // 配置关闭或初始化失败
    ready,       // aclprofInit 完成，可开始窗口
    collecting,  // 窗口进行中
    stopping,    // 落盘中
};

struct WindowStats {
    std::string profDir;  // 最近一次窗口的 PROF 目录
    int64_t startMs = 0;  // 窗口开始（Unix 毫秒）
    int64_t stopMs = 0;
    uint64_t timelineEvents = 0;  // 时间线事件数（导出后回填）
    bool exported = false;        // 时间线/汇总是否已导出
};

// 可选手动控制入口（默认插件自管；实现由 ProfilerManager 提供）
class ProfilingControl {
public:
    static ProfilingControl& Instance();
    bool StartWindow(int durationSeconds = 0);  // 0 = 手动 stop
    bool StopWindow();
    WindowState State() const;
    WindowStats LastWindow() const;

    ProfilingControl(const ProfilingControl&) = delete;
    ProfilingControl& operator=(const ProfilingControl&) = delete;

private:
    ProfilingControl() = default;
};

}  // namespace ascend_prof
