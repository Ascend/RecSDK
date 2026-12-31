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

#include "config.h"

namespace ascend_prof {

// 采集后端抽象接口
class ProfilingBackend {
public:
    virtual ~ProfilingBackend() = default;
    virtual bool Init(const std::string& outputDir) = 0;  // aclprofInit
    virtual void Finalize() = 0;                          // aclprofFinalize
    virtual bool StartWindow(const Config& cfg) = 0;      // CreateConfig + Start
    virtual bool StopWindow(std::string* profDir) = 0;    // Stop + Destroy
    virtual std::string LastError() const = 0;
};

}  // namespace ascend_prof
