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
 * 本文件用于 UNIX socket + SIGUSR2 控制通道（ControlServer）声明。
 */

#pragma once

#include <atomic>
#include <csignal>
#include <string>
#include <thread>
#include <vector>

#include "config.h"
#include "profiler_manager.h"

namespace ascend_prof {

// 控制通道：UNIX domain socket + SIGUSR2 信号。
// 管理线程 poll(listen_fd, self-pipe, deadline)，串行执行窗口命令；
// 信号 handler 只写自管 pipe（async-signal-safe），业务处理在管理线程。
class ControlServer {
public:
    explicit ControlServer(ProfilerManager& manager);
    ~ControlServer();

    // 解析配置建 socket + 安装信号 handler + 启动管理线程。成功返回 true。
    bool Start(const Config& cfg);
    // 停止管理线程、关闭 fd、恢复原信号 handler（幂等）。
    void Stop();

    // 纯命令处理（单测直接调用；socket 路径为空时也用于解析校验）。
    // 返回响应文本，如 "OK STARTED window=..." / "ERR ERR_BUSY window in progress"。
    std::string HandleCommand(const std::string& line);

    // 实际绑定的 socket 路径（Start 成功后有效）。
    std::string SocketPath() const;

private:
    // 返回成功绑定的 socket 路径；被占用时自动加后缀重试并告警。
    std::string BindSocket(const Config& cfg);
    // 单次尝试绑定：失败返回空串，成功返回绑定的路径并保存 fd。
    std::string TryBindPath(const std::string& base, int attempt);
    void ThreadLoop(const std::string& sock_path);
    void OnSignalByte();
    static void SignalHandler(int signum);

    // 命令分发（按首词拆分到子函数，控制圈复杂度）。
    std::string DispatchCommand(const std::string& cmd, const std::vector<std::string>& args);
    std::string HandleStatus();
    std::string HandleStart(const std::vector<std::string>& args);
    std::string HandleStop();
    std::string HandleSet(const std::vector<std::string>& args);
    std::string SetDuration(const std::string& value);
    bool IsWindowBusy() const;

    // 管理线程事件分发。
    void HandleSignalFd();
    void HandleClientFd();
    void HandleClient(int client);

    ProfilerManager& manager_;
    std::atomic<bool> running_{false};
    std::thread thread_;
    int listen_fd_ = -1;
    int signal_pipe_[2] = {-1, -1};
    std::string socket_path_;
    // 自管 pipe 读端 + 信号字节缓冲（管理线程用）
    int signal_read_fd_ = -1;
    struct sigaction old_sigaction_ {};
    bool handler_installed_ = false;
};

}  // namespace ascend_prof
