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

// profiling_control.cpp — 公共控制入口，委托 ProfilerManager。

#include "ascend_prof.h"

#include "profiler_manager.h"

namespace ascend_prof {

ProfilingControl& ProfilingControl::Instance()
{
    static ProfilingControl instance;
    return instance;
}

bool ProfilingControl::StartWindow(int duration_seconds)
{
    return ProfilerManager::Instance().StartWindow(duration_seconds);
}

bool ProfilingControl::StopWindow()
{
    return ProfilerManager::Instance().StopWindow();
}

WindowState ProfilingControl::State() const
{
    return ProfilerManager::Instance().State();
}

WindowStats ProfilingControl::LastWindow() const
{
    return ProfilerManager::Instance().LastWindow();
}

}  // namespace ascend_prof
