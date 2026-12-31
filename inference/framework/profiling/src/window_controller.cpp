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

// window_controller.cpp — 窗口 deadline

#include "window_controller.h"

namespace ascend_prof {

void WindowController::Arm(int duration_seconds)
{
    if (duration_seconds <= 0) {
        armed_ = false;  // 手动模式
        return;
    }
    deadline_ = std::chrono::steady_clock::now() + std::chrono::seconds(duration_seconds);
    armed_ = true;
}

bool WindowController::Expired() const
{
    return armed_ && std::chrono::steady_clock::now() >= deadline_;
}

void WindowController::Disarm()
{
    armed_ = false;
}

}  // namespace ascend_prof
