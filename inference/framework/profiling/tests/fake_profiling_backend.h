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

#include <string>

#include "profiling_backend.h"

namespace ascend_prof {

// 单测用假后端：各调用结果可配置，无需 NPU。
class FakeProfilingBackend : public ProfilingBackend {
public:
    bool init_result = true;
    bool start_result = true;
    bool stop_result = true;
    std::string stop_dir = "PROF_test_dir";
    std::string last_error_ = "fake error";

    int init_calls = 0;
    int start_calls = 0;
    int stop_calls = 0;
    int finalize_calls = 0;

    bool Init(const std::string& outputDir) override
    {
        (void)outputDir;
        ++init_calls;
        return init_result;
    }
    void Finalize() override
    {
        ++finalize_calls;
    }
    bool StartWindow(const Config& cfg) override
    {
        (void)cfg;
        ++start_calls;
        return start_result;
    }
    bool StopWindow(std::string* profDir) override
    {
        ++stop_calls;
        if (profDir != nullptr) {
            *profDir = stop_dir;
        }
        return stop_result;
    }
    std::string LastError() const override
    {
        return last_error_;
    }
};

}  // namespace ascend_prof
