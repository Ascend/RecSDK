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

// logger.cpp — 插件日志

#include "logger.h"

#include <chrono>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace ascend_prof {
namespace {

std::string LevelName(LogLevel level)
{
    switch (level) {
        case LogLevel::debug:
            return "DEBUG";
        case LogLevel::info:
            return "INFO";
        case LogLevel::warn:
            return "WARN";
        case LogLevel::error:
            return "ERROR";
    }
    return "INFO";
}

std::string FormatTimestamp()
{
    using namespace std::chrono;
    const auto now = system_clock::now();
    const std::time_t secs = system_clock::to_time_t(now);
    const auto ms = duration_cast<milliseconds>(now.time_since_epoch()) % 1000;
    std::tm tmv{};
    localtime_r(&secs, &tmv);
    std::ostringstream out;
    out << std::put_time(&tmv, "%Y-%m-%d %H:%M:%S") << '.' << std::setw(3) << std::setfill('0')
        << static_cast<int>(ms.count());
    return out.str();
}

}  // namespace

Logger& Logger::Instance()
{
    static Logger instance;
    return instance;
}

void Logger::Open(const std::string& dir)
{
    std::lock_guard<std::mutex> lock(mu_);
    if (file_.is_open()) {
        file_.close();
    }
    path_.clear();
    if (dir.empty()) {
        return;  // 空目录视为未 Open，继续走 stderr
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        std::cerr << "ascend_prof: create dir failed: " << ec.message() << '\n';
        return;  // 目录创建失败：保持未 Open，日志继续走 stderr
    }
    const std::string path = (std::filesystem::path(dir) / "ascend_prof.log").string();
    file_.open(path, std::ios::out | std::ios::app);
    if (file_.is_open()) {
        path_ = path;
    } else {
        std::cerr << "ascend_prof: open log file failed: " << path << '\n';
    }
}

void Logger::Close()
{
    std::lock_guard<std::mutex> lock(mu_);
    if (file_.is_open()) {
        file_.close();
    }
    path_.clear();
}

void Logger::Log(LogLevel level, const std::string& message)
{
    const std::string line = "[" + FormatTimestamp() + "][" + LevelName(level) + "] " + message;
    std::lock_guard<std::mutex> lock(mu_);
    if (file_.is_open()) {
        file_ << line << '\n';
        file_.flush();
    } else {
        std::cerr << line << '\n';
    }
}

bool Logger::IsFileOpen() const
{
    std::lock_guard<std::mutex> lock(mu_);
    return file_.is_open();
}

std::string Logger::Path() const
{
    std::lock_guard<std::mutex> lock(mu_);
    return path_;
}

}  // namespace ascend_prof
