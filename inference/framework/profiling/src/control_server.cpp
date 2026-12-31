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
 * 本文件用于 UNIX socket + SIGUSR2 控制通道（ControlServer）实现。
 */

#include "control_server.h"

#include <cerrno>
#include <climits>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <sstream>
#include <vector>

#include "logger.h"

namespace ascend_prof {
namespace {

constexpr size_t MAX_LINE = 256;

// 单条连接读等待上限（ms）：避免慢客户端永久阻塞管理线程的 deadline 检查。
constexpr int CLIENT_POLL_TIMEOUT_MS = 1000;

// SIGUSR2 handler 写端（async-signal-safe 只写一个字节；全局供静态 handler 使用）。
int g_signalWriteFd = -1;

std::string StateName(WindowState s)
{
    switch (s) {
        case WindowState::disabled:
            return "DISABLED";
        case WindowState::ready:
            return "READY";
        case WindowState::collecting:
            return "COLLECTING";
        case WindowState::stopping:
            return "STOPPING";
    }
    return "UNKNOWN";
}

bool IsTrimChar(char c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

std::string TrimLine(const std::string& raw)
{
    size_t begin = 0;
    while (begin < raw.size() && IsTrimChar(raw[begin])) {
        ++begin;
    }
    size_t end = raw.size();
    while (end > begin && IsTrimChar(raw[end - 1])) {
        --end;
    }
    return raw.substr(begin, end - begin);
}

std::vector<std::string> SplitArgs(const std::string& line)
{
    std::vector<std::string> parts;
    std::istringstream in(line);
    std::string tok;
    while (in >> tok) {
        parts.push_back(tok);
    }
    return parts;
}

// 计算 socket 基础路径：优先配置项，其次 XDG_RUNTIME_DIR，最后输出目录。
std::string BuildSocketBase(const Config& cfg)
{
    if (!cfg.socketPath.empty()) {
        return cfg.socketPath;
    }
    const char* xdg = std::getenv("XDG_RUNTIME_DIR");
    const std::string dir = (xdg != nullptr && *xdg != '\0') ? std::string(xdg) : cfg.outputDir;
    return dir + "/ascend_prof_" + std::to_string(static_cast<long long>(getpid())) + ".sock";
}

// 尝试探测 addr 对应路径是否已被其他进程占用。
bool IsSocketOccupied(sockaddr_un& addr)
{
    const int probe = socket(AF_UNIX, SOCK_STREAM, 0);
    bool occupied = false;
    if (probe >= 0) {
        occupied = connect(probe, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0;
        close(probe);
    }
    return occupied;
}

// 生成第 attempt 次尝试的 socket 路径并填充 addr；路径超长返回 false。
bool PrepareSocketAddr(const std::string& base, int attempt, sockaddr_un* addr, std::string* path)
{
    *path = base;
    if (attempt > 0) {
        *path += "_" + std::to_string(static_cast<long long>(getpid())) + "_" + std::to_string(attempt);
    }
    if (path->size() >= sizeof(addr->sun_path)) {
        return false;
    }
    const std::string parent = std::filesystem::path(*path).parent_path().string();
    std::error_code ec;
    std::filesystem::create_directories(parent, ec);
    addr->sun_family = AF_UNIX;
    snprintf(addr->sun_path, sizeof(addr->sun_path), "%s", path->c_str());
    return true;
}

// 解析正整数秒时长；越界/非法返回 false，合法值经 out 返回。
bool ParseDuration(const std::string& raw, int* out)
{
    if (raw.empty()) {
        return false;
    }
    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(raw.c_str(), &end, 10);
    if (*end != '\0' || errno == ERANGE || parsed <= 0 || parsed > INT_MAX) {
        return false;
    }
    *out = static_cast<int>(parsed);
    return true;
}

}  // namespace

void ControlServer::SignalHandler(int signum)
{
    if (signum == SIGUSR2 && g_signalWriteFd >= 0) {
        const char byte = 'S';
        ssize_t ignored = write(g_signalWriteFd, &byte, 1);
        (void)ignored;
    }
}

ControlServer::ControlServer(ProfilerManager& manager) : manager_(manager) {}

ControlServer::~ControlServer()
{
    Stop();
}

std::string ControlServer::BindSocket(const Config& cfg)
{
    const std::string base = BuildSocketBase(cfg);
    for (int attempt = 0; attempt < 10; ++attempt) {
        const std::string path = TryBindPath(base, attempt);
        if (!path.empty()) {
            Logger::Instance().Log(LogLevel::info, "[control] socket bound at " + path);
            return path;
        }
    }
    return std::string();
}

// 单次尝试绑定：失败（占用/超长/绑定失败）返回空串，成功返回绑定的路径。
std::string ControlServer::TryBindPath(const std::string& base, int attempt)
{
    const int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        Logger::Instance().Log(LogLevel::warn, "[control] socket() failed");
        return std::string();
    }
    sockaddr_un addr{};
    std::string path;
    if (!PrepareSocketAddr(base, attempt, &addr, &path)) {
        close(fd);
        return std::string();
    }
    if (IsSocketOccupied(addr)) {
        Logger::Instance().Log(LogLevel::warn, "[control] " + path + " occupied, retry suffix");
        close(fd);
        return std::string();
    }
    if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(fd, 4) != 0) {
        Logger::Instance().Log(LogLevel::warn, "[control] bind failed on " + path + ", retry suffix");
        close(fd);
        return std::string();
    }
    listen_fd_ = fd;
    socket_path_ = path;
    return path;
}

bool ControlServer::Start(const Config& cfg)
{
    if (running_.load()) {
        return true;
    }
    if (pipe(signal_pipe_) != 0) {
        return false;
    }
    signal_read_fd_ = signal_pipe_[0];
    g_signalWriteFd = signal_pipe_[1];

    if (BindSocket(cfg).empty()) {
        close(signal_pipe_[0]);
        close(signal_pipe_[1]);
        signal_read_fd_ = -1;
        g_signalWriteFd = -1;
        return false;
    }

    struct sigaction sa {};
    sa.sa_handler = SignalHandler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    if (sigaction(SIGUSR2, &sa, &old_sigaction_) == 0) {
        handler_installed_ = true;
    }

    running_ = true;
    thread_ = std::thread([this]() { ThreadLoop(socket_path_); });
    return true;
}

void ControlServer::ThreadLoop(const std::string& sock_path)
{
    (void)sock_path;
    while (running_.load()) {
        pollfd fds[2];
        fds[0].fd = listen_fd_;
        fds[0].events = POLLIN;
        fds[0].revents = 0;
        fds[1].fd = signal_read_fd_;
        fds[1].events = POLLIN;
        fds[1].revents = 0;

        const int n = poll(fds, 2, 100);
        if (!running_.load()) {
            break;
        }
        if (n > 0) {
            HandleSignalFd();
            HandleClientFd();
        }
        if (manager_.WindowExpired()) {
            manager_.OnDeadlineReached();
        }
    }
}

void ControlServer::HandleSignalFd()
{
    pollfd sigFd{};
    sigFd.fd = signal_read_fd_;
    sigFd.events = POLLIN;
    if (poll(&sigFd, 1, 0) <= 0 || (sigFd.revents & POLLIN) == 0) {
        return;
    }
    char byte = 0;
    if (read(signal_read_fd_, &byte, 1) > 0) {
        OnSignalByte();
    }
}

void ControlServer::HandleClientFd()
{
    pollfd listenFd{};
    listenFd.fd = listen_fd_;
    listenFd.events = POLLIN;
    if (poll(&listenFd, 1, 0) <= 0 || (listenFd.revents & POLLIN) == 0) {
        return;
    }
    const int client = accept(listen_fd_, nullptr, nullptr);
    if (client >= 0) {
        HandleClient(client);
    }
}

void ControlServer::HandleClient(int client)
{
    pollfd clientFd{};
    clientFd.fd = client;
    clientFd.events = POLLIN;
    const int ready = poll(&clientFd, 1, CLIENT_POLL_TIMEOUT_MS);
    if (ready <= 0 || (clientFd.revents & POLLIN) == 0) {
        close(client);
        return;
    }
    char buf[MAX_LINE + 1];
    const ssize_t r = read(client, buf, MAX_LINE);
    if (r > 0) {
        buf[r] = '\0';
        const std::string resp = HandleCommand(std::string(buf));
        const std::string out = resp + "\n";
        ssize_t ignored = send(client, out.data(), out.size(), MSG_NOSIGNAL);
        (void)ignored;
    }
    close(client);
}

void ControlServer::OnSignalByte()
{
    const WindowState s = manager_.State();
    if (s == WindowState::ready) {
        Logger::Instance().Log(LogLevel::info, "[control] SIGUSR2 start");
        manager_.StartWindow(0);
    } else if (s == WindowState::collecting || s == WindowState::stopping) {
        Logger::Instance().Log(LogLevel::info, "[control] SIGUSR2 stop");
        manager_.StopWindow();
    }
}

std::string ControlServer::HandleCommand(const std::string& raw)
{
    if (raw.size() > MAX_LINE) {
        return "ERR ERR_INVALID_ARG line too long";
    }
    const std::string line = TrimLine(raw);
    if (line.empty()) {
        return "ERR ERR_INVALID_ARG empty command";
    }
    const std::vector<std::string> args = SplitArgs(line);
    if (args.empty()) {
        return "ERR ERR_INVALID_ARG empty command";
    }
    return DispatchCommand(args[0], args);
}

std::string ControlServer::DispatchCommand(const std::string& cmd, const std::vector<std::string>& args)
{
    if (cmd == "help") {
        return "OK commands: start [duration_sec], stop, status, set duration=<sec>, help";
    }
    if (cmd == "status") {
        return HandleStatus();
    }
    if (cmd == "start") {
        return HandleStart(args);
    }
    if (cmd == "stop") {
        return HandleStop();
    }
    if (cmd == "set") {
        return HandleSet(args);
    }
    return "ERR ERR_INVALID_ARG unknown command " + cmd;
}

std::string ControlServer::HandleStatus()
{
    const WindowStats w = manager_.LastWindow();
    std::ostringstream out;
    out << "OK state=" << StateName(manager_.State()) << " last_window=" << w.profDir
        << " exported=" << (w.exported ? 1 : 0) << " events=" << w.timelineEvents;
    return out.str();
}

std::string ControlServer::HandleStart(const std::vector<std::string>& args)
{
    if (manager_.State() == WindowState::disabled) {
        return "ERR ERR_NO_INIT not initialized";
    }
    if (IsWindowBusy()) {
        return "ERR ERR_BUSY window in progress";
    }
    int duration = 0;
    if (args.size() >= 2 && !ParseDuration(args[1], &duration)) {
        return "ERR ERR_INVALID_ARG invalid duration";
    }
    if (!manager_.StartWindow(duration)) {
        return "ERR ERR_PROF backend start failed";
    }
    return "OK STARTED window=" + manager_.LastWindow().profDir;
}

std::string ControlServer::HandleStop()
{
    if (manager_.State() == WindowState::disabled) {
        return "ERR ERR_NO_INIT not initialized";
    }
    if (!IsWindowBusy()) {
        return "ERR ERR_BUSY no window running";
    }
    if (!manager_.StopWindow()) {
        return "ERR ERR_PROF backend stop failed";
    }
    return "OK STOPPED window=" + manager_.LastWindow().profDir;
}

std::string ControlServer::HandleSet(const std::vector<std::string>& args)
{
    if (args.size() < 2) {
        return "ERR ERR_INVALID_ARG missing key=value";
    }
    const std::string& kv = args[1];
    const size_t eq = kv.find('=');
    if (eq == std::string::npos) {
        return "ERR ERR_INVALID_ARG expected key=value";
    }
    const std::string key = kv.substr(0, eq);
    if (key != "duration") {
        return "ERR ERR_INVALID_ARG unknown key " + key;
    }
    return SetDuration(kv.substr(eq + 1));
}

std::string ControlServer::SetDuration(const std::string& value)
{
    int duration = 0;
    if (!ParseDuration(value, &duration)) {
        return "ERR ERR_INVALID_ARG invalid duration";
    }
    if (!manager_.SetAutoDuration(duration)) {
        return "ERR ERR_BUSY only when window not started";
    }
    return "OK";
}

bool ControlServer::IsWindowBusy() const
{
    const WindowState s = manager_.State();
    return s == WindowState::collecting || s == WindowState::stopping;
}

std::string ControlServer::SocketPath() const
{
    return socket_path_;
}

void ControlServer::Stop()
{
    running_ = false;
    if (thread_.joinable()) {
        thread_.join();
    }
    if (listen_fd_ >= 0) {
        close(listen_fd_);
        if (!socket_path_.empty()) {
            unlink(socket_path_.c_str());
        }
        listen_fd_ = -1;
    }
    if (signal_read_fd_ >= 0) {
        close(signal_read_fd_);
        close(signal_pipe_[1]);
        signal_read_fd_ = -1;
        g_signalWriteFd = -1;
    }
    if (handler_installed_) {
        sigaction(SIGUSR2, &old_sigaction_, nullptr);
        handler_installed_ = false;
    }
}

}  // namespace ascend_prof
