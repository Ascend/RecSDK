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

#include <fstream>
#include <mutex>
#include <string>

namespace ascend_prof {

// 日志级别
enum class LogLevel {
    debug,
    info,
    warn,
    error,
};

// 插件日志
class Logger {
public:
    static Logger& Instance();

    // 打开日志文件（自动创建目录）。重复 Open 幂等；已打开时先关闭再重开。
    void Open(const std::string& dir);
    void Close();
    void Log(LogLevel level, const std::string& message);

    bool IsFileOpen() const;
    std::string Path() const;

private:
    Logger() = default;

    mutable std::mutex mu_;
    std::ofstream file_;
    std::string path_;
};

}  // namespace ascend_prof
