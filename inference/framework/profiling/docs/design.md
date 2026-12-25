# C++性能采集插件（msprof ACL C&C++ 接口）— 详细设计文档

> 版本：v2.0
> 日期：2026-12-22
>
> 变更记录：
>
> - v0.1 初稿（背景/总体/详细设计/时序/构建/测试/风险/设计图）；
> - v0.2 按标准格式重构：**设计背景 → 编码原则&约束 → 开发视图设计 → 运行视图设计 → DT 设计**；

---

## 1. 设计背景

### 1.1 需求背景

**功能定位**：本功能是**通用化的 C++ 性能采集功能**——面向所有需要 C++ profiling 性能采集
的**训练 / 推理框架**：以**进程内、纯 C++** 方式，为任意基于 CANN ACL
运行时的 C++ 训练 / 推理进程提供 NPU + CPU 双侧性能采集能力。

**业务需求**：

- C++ 训练 / 推理框架常驻运行，需要**在线、按需**获取性能数据：算子耗时、AI Core 指标、
  Host API 开销、多卡通信、CPU 热点；
- 数据用途：时延/吞吐瓶颈定位、算力利用率分析、多卡通信排查、上线回归；
- 采集期间**不重启服务进程、不改服务主代码**（进程内动态窗口）；
- 产物**可复用现有 msprof 分析链路，且必须包含时间线文件**。

**C++ 化要求（本功能的核心约束）**：

- **采集 C++**：走 CANN ACL C&C++ 接口（`aclprof*`，`libmsprofiler.so` 直接 C++ 链接），
  采集链路 100% C++，无 Python 参与；
- **导出 C++**：C++ PostProcessor 编排导出（时间线/汇总），子进程调用 CANN 自带分析入口
  （引擎为 CANN C++ 代码，python 仅是工具壳，且不进服务进程）；
- **集成 C++**：以 `libascend_prof.so` 动态库经 LD_PRELOAD / DT_NEEDED 注入 C++ 训练 / 推理
  框架，零代码侵入、零构建改动；
- **复用 C++**：独立 C++ 模块（`inference/framework/profiling/`），可被任意 C++ 训练 / 推理
  框架复用（框架泛化，§1.4）。

**技术背景**（本机 CANN 9.2 实测核实）：

- 进程内采集走 **ACL C&C++ 接口（`aclprof*`）**：
  `acl/acl_prof.h` + `-lmsprofiler`（libmsprofiler.so，46 个 aclprof* 导出符号），
  生命周期 `aclprofInit → aclprofCreateConfig → aclprofStart → aclprofStop →
  aclprofDestroyConfig → aclprofFinalize`；
- **导出环节 CANN 无公开纯 C API**（核查：libmsprofiler.so 无导出符号；mspti 无 export 接口；
  msprof_analysis.so 是 CPython 扩展），只能调用 CANN 自带分析入口（msprof 子命令 ① /
  profiler_tool python 壳 ②，引擎均为 CANN C++）；
- **CPU 侧三层能力**：ACL API 调用耗时（`ACL_PROF_ACL_API`）、Host 系统级采样
  （`aclprofSetConfig` 的 HOST_SYS 系，CPU 利用率/频率/内存）、函数级热点（Linux `perf`，可选）。

**现有 CLI 采集 vs 本方案（为什么必须要有本功能）**：

| 维度 | 现有 CLI 采集<br/>（`msprof --application` 包进程） | 本方案<br/>（进程内 C++ 性能采集） |
|---|---|---|
| 采集机制 | 启动时由 msprof 拉起并包装整个进程 | `LD_PRELOAD` 注入，进程内 `aclprof*` API |
| 触发 / 停止 | 进程启动即采到退出，**无运行中启停** | `auto` / `on-demand` 窗口，**可动态启停** |
| 对服务的影响 | **每次采集必须重启服务进程**（`--application` 重新拉起） | **零重启**，服务常驻 |
| 采样范围 | 覆盖整个生命周期（含模型加载/预热噪声） | 窗口**精确覆盖稳定推理段**（on-demand） |
| 在线使用 | 不适用（采集 = 停机） | 适用（`kubectl exec` / 信号触发窗口） |
| 多次采样 | 一次进程生命周期最多一次 | **任意多次窗口**，服务不重启 |
| 服务进程语言 | 无控制面；导出依赖工具手工操作 | 插件全 C++，服务进程零 python |
| 时间线 / 报告 | 停后 msprof 分析 / 导出 | 同一 CANN 分析链路（C++ PostProcessor 编排） |
| CPU 函数级热点 | 无 | 可选 perf（窗口对齐） |

**为什么必须要有本功能**：

1. **在线场景 CLI 不可用**：CLI 采集 = 重启进程 = 业务中断；线上问题 / 高峰期的现场排查，
   必须在**不重启**的前提下采集——这是本功能存在的第一理由；
2. **数据干净**：CLI 采整个生命周期，混入模型加载 / warmup 噪声；本方案 on-demand 窗口只包
   稳定推理段，算子时延 / AI Core 指标统计更可信；
3. **零侵入**：CLI 需要改服务启动方式（用 `msprof --application` 包裹）；本方案 `LD_PRELOAD`
   注入，服务代码与构建零改动，随时可上可退；
4. **C++ 化**：采集与导出编排全部 C++，python 仅存在于导出子进程（工具壳），服务进程零
   python，与"面向 C++ 推理框架的 C++ 采集"定位一致；
5. **并存**：离线 benchmark 继续用 CLI（`reference-tools/perf/msprof.sh`），在线用本插件；
   两者产物同构、分析链路统一（共存约束见 §2.2）。

**术语**：窗口（一次 `aclprofStart→aclprofStop` 的采集区间）；PROF 目录（结果根目录下的
`PROF_<dev>_<ts>_<pid><rand>`）；PostProcessor（C++ 后处理编排器，调 CANN 分析入口导出）；
能力探测（启动时检测导出入口形态 ①/②）。

### 1.2 目标

实现一个**纯 C++17 的进程内性能采集插件** `libascend_prof.so`：以 LD_PRELOAD / DT_NEEDED
方式注入常驻的 C++ 训练 / 推理服务（进程），**不改服务主代码**，通过 ACL C&C++ 接口按需
采集 **NPU 与 CPU 双侧性能数据**，产出：

1. 原始 PROF_xxx 目录（与 msprof CLI 产物同构，可复用现有分析链路）；
2. **时间线文件**（Chrome Trace Event JSON，`mindstudio_profiler_output/msprof_<ts>.json`）；
3. **汇总报告**（op_summary / task_time / api 统计等，JSON/CSV）；
4. 磁盘上限控制与自动清理；
5.（可选）**CPU 函数级热点**（Linux perf：`perf.data` + 文本报告 + 火焰图，默认关）。

**性能覆盖目标（NPU + CPU 双侧）**：

| 侧 | 采集内容 | 手段 |
|---|---|---|
| NPU（Device） | 算子耗时 / AI Core 指标 / AICPU / HCCL 通信 | `aclprof*`（TASK_TIME / AICORE_METRICS / AICPU / HCCL_TRACE） |
| CPU（Host，API 与系统） | ACL API 调用耗时、CPU 利用率/频率、进程内存 | `ACL_PROF_ACL_API` + `aclprofSetConfig` host sys |
| CPU（函数级热点） | 哪段代码/线程烧 CPU、调用栈火焰图 | Linux perf（可选组件，与窗口对齐） |

采集窗口支持两种模式：`auto`（进程启动后定时窗口）与 `on-demand`（运行中通过 UNIX
socket / 信号动态启停）。采集与导出全部由 C++ 实现（导出经 C++ PostProcessor 调用 CANN
分析入口）。

**框架泛化（设计目标）**：采集锚点位于 CANN ACL 运行时层，与上层训练/推理框架解耦——同一份
`libascend_prof.so` 可注入任意「进程内经 CANN ACL 训练/推理」的框架，插件本体零改动，仅部署
配方不同（详见 §1.4）。

**范围**：

| 包含 | 不包含 |
|---|---|
| 采集插件 `libascend_prof.so`（C++17） | 修改推理服务主代码（demo_frm 等，零侵入） |
| aclprof* 采集（Task Time / AI Core 指标 / ACL API / HCCL / AICPU） | sample-based 系统级采样（HBM/LLC 频率采样，仍走 msprof CLI） |
| Host 侧采集：ACL API 耗时 + Host 系统级采样（CPU 利用率/频率/内存，R9 验证） | 函数级 CPU 热点（默认不采；可选 perf 集成） |
| 时间线 / 汇总导出（C++ PostProcessor 编排） | 自研 PROF 解析（方案 B，本期不做） |
| 磁盘轮转、控制通道（socket / 信号）、状态机 | Python 依赖进入服务进程（导出工具子进程内使用 CANN 自带入口，属工具运行时） |

### 1.3 逻辑模型

逻辑模型表达**静态组件划分与依赖方向**（执行顺序见 §4.1，状态迁移见 §4.2）。

```mermaid
flowchart TB
    subgraph ALL["libascend_prof.so — 逻辑组件（静态结构）"]
        direction TB

        subgraph PKG1["基础设施"]
            direction LR
            CFG["Config<br/>环境变量解析"] --- LOG["Logger<br/>文件日志"]
        end

        subgraph PKG2["控制接入"]
            direction LR
            CS["ControlServer<br/>socket / 信号"]
        end

        subgraph PKG3["生命周期与编排"]
            direction LR
            PM["ProfilerManager<br/>状态机 + 窗口编排"] --- WC["WindowController<br/>窗口 deadline"]
        end

        subgraph PKG4["采集后端（抽象：NPU / CPU）"]
            direction LR
            PB["ProfilingBackend<br/>«interface»"]
            NPUB["AclProfilingBackend<br/>NPU 采集（aclprof*）"]
            CPUB["CpuCollectingBackend<br/>CPU 采集（host sys + perf）"]
            IOB["CpuIoBackend<br/>CPU IO 采集（预留）"]
            FB["FakeProfilingBackend<br/>（单测用）"]
            NPUB -.->|"实现"| PB
            CPUB -.->|"实现"| PB
            IOB -.->|"未来扩展"| PB
            FB -.->|"实现"| PB
        end

        subgraph PKG5["存储与后处理"]
            direction LR
            DM["DiskManager<br/>上限 / 轮转"] --- PP["PostProcessor<br/>导出编排"]
        end

        CS -->|"命令 / 信号"| PM
        PM -->|"依赖接口"| PB
        PM -->|"依赖"| WC
        PM -->|"依赖"| CFG
        PM -->|"依赖"| LOG
        PM -->|"依赖"| DM
        PM -->|"依赖"| PP
    end
```

组件与依赖说明：

| 组件 | 职责 | 依赖方向 |
|---|---|---|
| Config / Logger | 配置解析、日志 | 被 ProfilerManager 依赖 |
| ControlServer | 命令/信号接入，管理线程 | 依赖 ProfilerManager（下发命令） |
| ProfilerManager | 状态机与编排（唯一串行调用采集后端） | 依赖 ProfilingBackend / WindowController / Config / Logger / DiskManager / PostProcessor |
| ProfilingBackend | 采集后端抽象接口（按采集对象分族） | 被 NPU / CPU / IO（预留）采集后端实现 |
| AclProfilingBackend | **NPU 采集**：aclprof* 封装（task time / AI Core / HCCL / AICPU / ACL API） | 实现接口；唯一接触 CANN 的组件 |
| CpuCollectingBackend | **CPU 采集**：host sys 采样（CPU 利用率/频率/内存）+ perf 函数级热点（原 CpuProfiler 并入） | 实现接口 |
| CpuIoBackend | **CPU IO 采集**（预留扩展位，本期不实现） | 实现接口（未来） |
| DiskManager | 存储上限与轮转 | 被 ProfilerManager 依赖 |
| PostProcessor | 导出编排（子进程调 CANN 分析入口） | 被 ProfilerManager 依赖 |

> 说明：采集后端抽象确认后，§1.4 ⑦ 扩展层、§3.1 实现模型（类图）与 §4.2 并发模型将随之同步
> （CpuProfiler 并入 CpuCollectingBackend；⑦ 扩展层保留为未来能力位）。

**设计原则**：

| 原则 | 说明 |
|---|---|
| **框架泛化** | 采集锚点在 CANN ACL 运行时层（`aclprof*`），不依赖、不感知上层训练/推理框架 |
| 零侵入 | 仅经 LD_PRELOAD / DT_NEEDED 注入，服务不引用本模块头文件、不改代码 |
| 窗口化 | 只在显式窗口内采集，窗口外零开销（开销控制见 §4.2，实测见 R6） |
| C++17 | 仅标准库 + POSIX 系统边界 + CANN C ABI，不引入 C 语言特性（§2） |
| 降级安全 | 初始化/采集/导出任一失败均降级为 DISABLED 或告警，绝不影响推理主流程（附录 B） |

### 1.4 上下文模型

系统边界与分层（C++ 训练/推理服务进程 + 插件各层 + 外部依赖）：

```mermaid
flowchart TB
    subgraph ALL["C++ 训练/推理服务进程（libascend_prof.so 注入，零侵入）"]
        direction TB

        subgraph L1["① 接入层"]
            direction LR
            SVC["demo_frm / 其他训练·推理框架<br/>不引用插件头文件、不改代码<br/>LD_PRELOAD / DT_NEEDED 注入"]
        end

        subgraph L2["② 控制层"]
            direction LR
            OPS["运维 / 脚本<br/>socat · SIGUSR2"] --> CS["ControlServer<br/>socket + 信号"]
        end

        subgraph L3["③ 编排层"]
            direction LR
            CFG["Config"] -.-> PM["ProfilerManager<br/>状态机 + 窗口编排"]
            PM --- WC["WindowController"]
            PM --- DM["DiskManager"]
            PM --- LOG["Logger"]
        end

        subgraph L4["④ 采集后端层"]
            direction LR
            BK["AclProfilingBackend<br/>aclprof* 封装"] --> MSP["libmsprofiler.so<br/>aclprofInit / Start / Stop"]
        end

        subgraph L5["⑤ 数据层"]
            direction LR
            PROF["PROF_xxx 目录（独立挂载盘）<br/>host / device 数据 + sqlite"]
        end

        subgraph L6["⑥ 分析产出层"]
            direction LR
            PP["PostProcessor<br/>能力探测 + 导出编排"] --> EXP["CANN 分析入口<br/>msprof export"] --> OUT["时间线 JSON<br/>+ 汇总报告"]
        end

        subgraph L7["⑦ 扩展层（可选）"]
            direction LR
            CP["CpuProfiler"] --> PERF["Linux perf record"]
        end

        L1 -. "进程内注入" .-> L3
        L2 --> L3
        L3 --> L4
        L4 --> L5
        L5 --> L6
        L7 -. "cpu_perf/perf.data（可选）" .-> L5
    end
```

分层职责：

| 层 | 组件 | 职责 |
|---|---|---|
| ① 接入层 | C++ 训练/推理服务进程 | 插件经 LD_PRELOAD / DT_NEEDED 注入，服务零侵入 |
| ② 控制层 | ControlServer | socket/信号接收命令，管理线程串行执行 |
| ③ 编排层 | ProfilerManager / WindowController / Config / DiskManager / Logger | 状态机、窗口启停、配置解析、磁盘轮转、日志 |
| ④ 采集后端层 | AclProfilingBackend → libmsprofiler.so | aclprof* API 封装（CANN 边界，唯一接触 CANN 的类） |
| ⑤ 数据层 | PROF_xxx 目录 | 原始采集数据（host / device / sqlite） |
| ⑥ 分析产出层 | PostProcessor → CANN 分析入口 | 导出时间线 JSON + 汇总报告 |
| ⑦ 扩展层 | CpuProfiler → perf | CPU 函数级热点（可选，默认关） |

外部实体与接口：

| 外部实体 | 与插件的关系 | 关键接口 |
|---|---|---|
| CANN 运行时（libmsprofiler.so） | 采集后端（④）链接调用 | `aclprofInit/Start/Stop/Finalize/SetConfig` |
| CANN 分析工具（msprof 子命令 / profiler_tool） | 导出（⑥）子进程调用 | `msprof export timeline/summary --collection-dir=<PROF>` |
| Linux perf | CPU 热点（⑦，可选） | `perf record -p <pid> -F 99 --call-graph=dwarf` |
| 运维 / 脚本 | 触发与查询（②） | UNIX socket 命令 / `SIGUSR2` |
| 磁盘（独立挂载盘） | 产物落盘（⑤） | PROF 目录 + `ASCEND_PROF_STORAGE_LIMIT_MB` 轮转 |
| 容器 / OS | 注入与运行环境 | `LD_PRELOAD`、`set_env.sh`、`perf_event_open`（R10） |

上下文边界（框架泛化性）：插件插桩的是进程内 CANN ACL 运行时，与上层框架无关，可接入：

| 框架形态 | 注入方式 | 注意点 |
|---|---|---|
| 纯 C++ 服务（demo_frm、自研 aclmdlExecute/aclnn、AscendIE 类） | LD_PRELOAD / DT_NEEDED | constructor 早于 aclInit，时序天然满足（R1） |
| Python 托管（torch/torch_npu、vLLM-ascend、MindSpore、FastAPI+torch） | LD_PRELOAD（解释器启动前生效） | 构造钩子先于 Python 初始化 → 先于 torch_npu aclInit |
| 图模式框架（MindSpore / TF on NPU，走 GE） | 同上 + `data_types` 加 `ge_api_l0/l1` | `acl_prof.h` 提供 `ACL_PROF_GE_API_L0/L1` 位掩码 |
| 多进程 / 分布式（multiprocessing、torch.distributed、Ray） | 每个 worker 进程均注入（env 继承） | socket 默认按 pid 区分；`ASCEND_PROF_SOCKET` 可指定固定路径 |

边界与降级：框架自身已初始化 profiling → 插件 `aclprofInit` 失败自动 DISABLED（服务无感知）；
不走进程内 ACL 的（CUDA/GPU、远程执行引擎）不在范围；sample-based 系统级指标仅 msprof CLI
支持，插件不覆盖。

### 1.5 用例模型

Mermaid 无原生用例图，以「参与者-用例」流程图表达：

```mermaid
flowchart LR
    subgraph ACT["参与者"]
        OPS["运维/脚本"]
        SVC["推理服务"]
        CANN["CANN 工具"]
    end
    subgraph UC["用例"]
        U1["配置启用（env）"]
        U2["auto 模式：启动即采集"]
        U3["on-demand：按需启停窗口"]
        U4["查询采集状态"]
        U5["磁盘上限与自动清理"]
        U6["导出时间线文件"]
        U7["导出汇总报告"]
        U8["CPU 函数级热点（perf）"]
        U9["安全降级（冲突/失败不扰服务）"]
    end
    OPS --> U1
    OPS --> U2
    OPS --> U3
    OPS --> U4
    SVC --> U1
    SVC --> U2
    SVC --> U3
    U5 --- U3
    U6 --- U3
    U7 --- U3
    U8 --- U3
    U9 --- U3
    CANN --> U6
    CANN --> U7
```

用例描述：

| 用例 | 参与者 | 前置 | 主流程 | 结果 |
|---|---|---|---|---|
| U1 配置启用 | 运维/服务 | 插件已注入 | 设置 env 后启动进程 | 插件按配置初始化 |
| U2 auto 模式 | 运维/服务 | enable=on、mode=auto | 就绪后延迟 `AUTO_DELAY` 开窗口，到 `AUTO_DURATION` 自动停 | PROF + 时间线产物 |
| U3 on-demand | 运维 | 状态 READY | `start [duration]` → 窗口 → `stop`/超时 | 多次窗口，服务不重启 |
| U4 查询状态 | 运维 | 插件运行 | `status` | `OK state=… last_window=… exported=…` |
| U5 磁盘清理 | 系统（插件） | 窗口关闭 | 超限按 mtime 轮转最旧 PROF | 磁盘不超上限 |
| U6 导出时间线 | 插件（PostProcessor） | stop 落盘完成 | 能力探测 → msprof export timeline → 校验 JSON | `msprof_<ts>.json`（event>0） |
| U7 导出汇总 | 插件（PostProcessor） | 同上 | msprof export summary --format=json | op_summary 等报告 |
| U8 perf 热点 | 运维 | cpu_enable=on、perf 可用 | 窗口对齐 perf record → stop 后 report | `cpu_perf/perf.data` + 报告 |
| U9 安全降级 | 插件 | 冲突/失败 | init/start 失败或导出失败 | DISABLED/告警，服务无感知 |

---

## 2. 编码原则&约束

### 2.1 编码原则

- 全部代码为 **C++17**，不引入 C 语言特性：不使用 `printf/fprintf`、`malloc/free`、
  `char*` 手工管理、`va_list`、C 风格强转、`struct`+函数等；
- 字符串用 `std::string/std::string_view`，IO 用 `std::iostream/std::ostringstream`，
  资源用 RAII，并发用 `std::thread/std::mutex/std::atomic/std::condition_variable`，
  文件操作用 `std::filesystem`；
- 必要的 POSIX 系统接口（socket、fork/exec、信号）与 CANN C ABI 仅作为**系统边界**，
  封装在独立层（ControlServer / PostProcessor / AclProfilingBackend），业务代码不直接出现；
- 文件许可头与仓库现有文件一致（Apache License 2.0，Copyright 2026 Huawei Technologies Co., Ltd）；
- 代码风格遵循仓库根 `.clang-format`（Google 基础，4 空格缩进，120 列）；
- 错误处理：异常只在本模块边界内捕获并转为日志/错误码，**绝不向服务进程抛出**；
- 性能原则：窗口化采集（窗口外零开销）、默认最小模块集、导出子进程低优先级错峰。

### 2.2 约束

**运行环境**：

| 项 | 要求 |
|---|---|
| CANN | 9.2.1（容器 `recsdk:26.2.0-cann9.2.1-950-*`，`source set_env.sh`） |
| 编译器 | gcc-toolset-12（本模块仅依赖 CANN，无 torch 依赖） |
| 标准 | C++17（`CMAKE_CXX_STANDARD 17`） |
| 构建 | CMake ≥ 3.18 |
| 设备 | Ascend 950（8 卡，`ASCEND_RT_VISIBLE_DEVICES`） |
| 部署前提 | 生产镜像保留完整 CANN（含 profiler_tool 与 python3，已与用户确认）；perf 可选（R10） |

**依赖约束**：仅链接 CANN `-lmsprofiler`；服务进程内零 python、零 torch 依赖；导出仅在
PostProcessor 子进程中调用 CANN 分析入口。

**与 msprof CLI 采集的共存约束**：

| CLI 用法 | 与本插件关系 | 冲突 |
|---|---|---|
| `msprof --application=<服务>`（CLI 包进程采集）/ msprof 系统采集 | 同一进程或同一设备上的第二套 profiler | **有冲突** |
| `msprof export timeline\|summary\|db`、`msprof analyze` | 只读分析 PROF 目录，正是 PostProcessor 的调用 | 无冲突（只读，可并发） |
| `msprof query` / `import` | 只读/解析 | 无冲突 |

- **进程级**：`aclprofInit` 为进程级全局态，同进程内二选一，后初始化者失败；插件
  `aclprofInit` 失败 → 自动 DISABLED（不抢占、不重试）；
- **设备级**（CANN 通用约束，需版本文档核实）：同一 Device 同一时刻只允许一个 profiling
  会话；`aclprofStart` 失败：**设备冲突类（R12）** → 窗口告警、状态回 READY（可再次触发）；**后端异常** → DISABLED，不重试；
- 运维约束：在线采集走插件窗口，离线 benchmark 走 `reference-tools/perf/msprof.sh`，
  **不在同一设备上同时进行**；插件不做“CLI 检测”假动作，靠返回码判定冲突并降级。

**上库约束**（用户要求）：PR ≤ 1000 行；每个特性开发完先评审、确认后提交，按 PR 粒度推进
（见附录 A）。

### 2.3 约束与待验证项

| # | 项 | 影响 | 验证 |
|---|---|---|---|
| R1 | aclprofInit 与 aclInit 顺序约束；aclInit 后能否重新 init | 窗口策略 A/B | P1 |
| R2 | 多次 Start/Stop 结果组织 | 多次窗口数据拆分 | P2 |
| R3 | STORAGE_LIMIT 单位与生效时机 | 磁盘上限可信度 | P3 |
| R4 | 结果目录是否需预存在 | ctor mkdir | P4 |
| R5 | 目标服务二进制形态与启动入口（demo_frm 已确认：纯 C++ 可 LD_PRELOAD；线上服务待确认） | 注入点 | 用户确认 |
| R6 | 采集模块对推理性能的实测开销 | 线上默认配置 | A/B（§5.4） |
| R7 | 导出耗时与资源占用（PROF 越大越久） | 后处理调度 | 实测 |
| R8 | 导出依赖 CANN 分析工具版本（无公开纯 C API） | 升级需回归 | 升级后重跑 P5 |
| R9 | `aclprofSetConfig` 的 HOST_SYS 系配置（CPU 利用率/频率/内存）在进程内 API 模式下是否生效、产出哪些 host 数据 | Host/CPU 采集的可用性与默认配置 | P6 |
| R10 | 容器内 perf 可用性：镜像安装 perf、`perf_event_open` 权限（seccomp/paranoid）、用户态与内核版本匹配 | CPU 函数级热点采集可行性（默认关） | P7 |
| R11 | 同一进程内 msprof CLI 采集与 aclprof API 采集同时启用的行为（谁失败、返回码） | 进程级共存策略（init 失败→DISABLED） | P8 |
| R12 | 同一 Device 多进程 profiling 会话并发限制（第二个会话的 `aclprofStart` 返回码） | 设备级冲突判定与告警 | P9 |

---

## 3. 开发视图设计

### 3.1 实现模型

实现结构（类图，含状态机机制标注）：

```mermaid
classDiagram
    class Config {
        +bool enable
        +Mode mode
        +string output_dir
        +vector~int~ device_ids
        +vector~string~ data_types
        +vector~string~ host_sys_types
        +bool cpu_enable
        +uint64_t storage_limit_mb
        +bool post_timeline
        +bool post_summary
    }
    class Logger {
        -mutex mu_
        -ofstream file_
        +Open(dir)
        +Log(level, msg)
        +Close()
    }
    class ProfilingControl {
        +Instance() ProfilingControl
        +StartWindow(duration) bool
        +StopWindow() bool
        +State() WindowState
    }
    class ProfilingBackend {
        <<interface>>
        +Init(output_dir) bool
        +Finalize() void
        +StartWindow(cfg) bool
        +StopWindow(prof_dir) bool
        +LastError() string
    }
    class AclProfilingBackend {
        -aclprofConfig* config_
        +Init(output_dir) bool
        +Finalize() void
        +StartWindow(cfg) bool
        +StopWindow(prof_dir) bool
    }
    class FakeProfilingBackend {
        +Init(output_dir) bool
        +Finalize() void
        +StartWindow(cfg) bool
        +StopWindow(prof_dir) bool
    }
    class WindowState {
        <<enum>>
        +kDisabled
        +kReady
        +kCollecting
        +kStopping
    }
    class ProfilerManager {
        -unique_ptr~ProfilingBackend~ backend_
        -atomic~WindowState~ state_
        -mutex mu_
        +Initialize(cfg) bool
        +StartWindow(duration) bool
        +StopWindow() bool
        +State() WindowState
        +OnDeadlineReached() void
    }
    note for ProfilerManager "状态机：Initialize 成功→READY；StartWindow→COLLECTING；Stop/超时→STOPPING→（成功）READY /（aclprofStop 失败）DISABLED；init 失败→DISABLED；Start 失败：设备冲突类回 READY（告警）、后端不可信→DISABLED（见 §4.2）"
    class WindowController {
        -time_point deadline_
        -bool armed_
        +Arm(duration)
        +Expired() bool
        +Disarm()
    }
    class ControlServer {
        -int listen_fd_
        -int signal_pipe_fds
        -thread thread_
        +Start(cfg) bool
        +Stop() void
        -HandleCommand(line) string
    }
    class DiskManager {
        -uint64_t limit_mb_
        +SetLimit(mb)
        +OnWindowClosed(prof_dir)
        +EnforceLimit()
    }
    class PostProcessor {
        -bool use_msprof_binary_
        +Probe(cfg) bool
        +Submit(prof_dir)
        +Shutdown()
        -ExportTimeline(dir) bool
        -ExportSummary(dir) bool
    }
    class CpuProfiler {
        -pid_t child_
        +Enabled() bool
        +Start(cfg) bool
        +Stop() void
        +ExportReport(dir) bool
    }
    ProfilingControl --> ProfilerManager : 手动控制（可选）
    ProfilerManager --> WindowState : 持有 state_（atomic）
    ProfilingControl --> WindowState : State()
    ProfilerManager o-- ProfilingBackend : 组合（接口）
    AclProfilingBackend ..|> ProfilingBackend : 实现
    FakeProfilingBackend ..|> ProfilingBackend : 单测实现
    ProfilerManager --> WindowController
    ProfilerManager --> ControlServer : 管理线程回调
    ProfilerManager --> DiskManager
    ProfilerManager --> PostProcessor
    ProfilerManager --> CpuProfiler
    ControlServer --> ProfilerManager : 命令/信号
    Config ..> ProfilerManager : 构造期解析
```

实现要点：

- **ProfilerManager**：单例；`mu_` 串行化所有 aclprof* 调用（仅管理线程写），`state_` 为
  `std::atomic<WindowState>`；`StartWindow` 仅 READY 允许、`StopWindow` 仅 COLLECTING/STOPPING 允许；
- **ProfilingBackend 注入**：真实现 `AclProfilingBackend`（CANN 边界，`Init` 前
  `create_directories`；`StartWindow` 前按 `cfg.host_sys_types` 调 `aclprofSetConfig` host sys，
  R9 验证后启用）；`FakeProfilingBackend` 供无 NPU 单测；
- **ControlServer**：管理线程 `poll(socket, self-pipe, deadline)`；信号 handler 只写自管
  pipe（async-signal-safe）；命令单行 ≤256B；
- **PostProcessor**：独立 worker + 队列；`Probe()` 能力探测（形态 ① msprof 子命令优先，
  ② profiler_tool 回退，结果缓存）；每窗口 stop 后依次 `export timeline` → 校验
  `msprof_<ts>.json`（JSON 可解析、event 数 > 0）→ `export summary` → 回填 `WindowStats`；
- **CpuProfiler**：`Start` 由管理线程 fork/exec `perf record`（快速返回）；`Stop` 由后处理
  线程 SIGINT + waitpid；失败降级不影响 NPU 采集；
- **DiskManager**：`OnWindowClosed` 后 `EnforceLimit()`，按 mtime 轮转删除最旧 PROF 目录，
  降到上限的 80%（防抖）；**轮转删除必须跳过最新一窗 PROF 以及 PostProcessor 正在消费/排队中的
  目录（维护 in-flight 集合，导出完成后再触发 EnforceLimit）**；并校验 `storage_limit_mb`
  必须大于单窗产物预估值；采集侧同时设 `ACL_PROF_STORAGE_LIMIT`（R3 确认后，插件轮转兜底）。

### 3.2 代码结构模型

```
inference/framework/profiling/          ← 功能模块（与 demo_frm 平级，可被任意服务注入）
├── CMakeLists.txt                      # 构建 libascend_prof.so（SHARED，C++17）
├── README.md                           # 使用说明（注入方式、配置、命令）
├── docs/
│   └── design.md                       # 本详设
├── src/
│   ├── ascend_prof.h                   # 公共接口：ProfilingControl + 常量（可选手动控制）
│   ├── config.h / config.cpp           # 环境变量配置
│   ├── logger.h / logger.cpp           # 插件日志（独立文件，不影响服务日志）
│   ├── profiling_backend.h             # ProfilingBackend 抽象接口（可注入，便于单测）
│   ├── acl_profiling_backend.h/.cpp    # 真实现：封装 aclprof* 调用（CANN 边界）
│   ├── profiler_manager.h/.cpp         # 状态机 + 编排（单实例）
│   ├── window_controller.h/.cpp        # 窗口启停 / 自动停止 deadline
│   ├── control_server.h/.cpp           # UNIX socket + 信号控制通道（管理线程）
│   ├── disk_manager.h/.cpp             # 磁盘上限 + PROF 目录轮转
│   ├── post_processor.h/.cpp           # 导出编排：能力探测 + 子进程调用 + 产物校验
│   └── cpu_profiler.h/.cpp             # perf 集成（可选，CPU 函数级热点）
├── tests/
│   ├── probe_msprof.cpp                # 前置验证程序（P1~P9，容器内跑）
│   ├── fake_profiling_backend.h        # 单测用假后端
│   ├── test_config.cpp                 # 配置解析单测（无需 NPU）
│   ├── test_state_machine.cpp          # 状态机单测（假后端，无需 NPU）
│   └── test_control_server.cpp         # socket 协议单测（假后端，无需 NPU）
└── tools/
    └── run_with_prof.sh                # 注入启动脚本（LD_PRELOAD + env + set_env.sh）
```

代码分层与文件职责：

| 文件 | 职责 | 依赖 |
|---|---|---|
| config.* | 环境变量 → Config，非法值回退默认 + 告警 | 无 |
| logger.* | 线程安全文件日志（Open 前走 stderr） | 无 |
| profiling_backend.h | 采集后端抽象接口 | 无（接口） |
| acl_profiling_backend.* | aclprof* 封装（CANN 边界，唯一接触 CANN） | CANN |
| profiler_manager.* | 状态机、窗口编排、后端生命周期 | Backend / WindowController / DiskManager / PostProcessor / CpuProfiler / Config / Logger |
| window_controller.* | 窗口 deadline 计算、自动停止判定 | ProfilerManager |
| control_server.* | socket 监听、命令解析、信号转达、管理线程 | ProfilerManager / Logger |
| disk_manager.* | 存储上限、PROF 目录轮转清理 | std::filesystem |
| post_processor.* | 导出编排：探测、fork/exec、产物校验 | 无（子进程） |
| cpu_profiler.* | perf 集成（可选） | 无（子进程） |

### 3.3 领域接口

**公共接口 `ascend_prof.h`**（插件自管，服务无需调用；可选供未来主动集成）：

```cpp
#pragma once

#include <cstdint>
#include <string>

namespace ascend_prof {

// 窗口状态（插件内部状态机）
enum class WindowState {
  kDisabled,   // 配置关闭或初始化失败
  kReady,      // aclprofInit 完成，可开始窗口
  kCollecting, // 窗口进行中
  kStopping,   // 落盘中
};

struct WindowStats {
  std::string prof_dir;          // 最近一次窗口的 PROF 目录
  int64_t start_ms = 0;          // 窗口开始（Unix 毫秒）
  int64_t stop_ms = 0;
  uint64_t timeline_events = 0;  // 时间线事件数（导出后回填）
  bool exported = false;         // 时间线/汇总是否已导出
};

// 可选手动控制（默认插件自管，此入口供服务主动集成时使用）
class ProfilingControl {
 public:
  static ProfilingControl& Instance();
  bool StartWindow(int duration_seconds = 0);  // 0 = 手动 stop
  bool StopWindow();
  WindowState State() const;
  WindowStats LastWindow() const;
};

}  // namespace ascend_prof
```

**控制通道协议**（UNIX domain socket，默认优先 `$XDG_RUNTIME_DIR/ascend_prof_<pid>.sock`，否则
`<output_dir>/ascend_prof_<pid>_<rand>.sock`（随机后缀防路径预测），权限 0600；
`ASCEND_PROF_SOCKET` 可覆盖；单行文本、`\n` 结尾、≤256 字节）：

| 命令 | 响应 |
|---|---|
| `start [duration_sec]` | `OK STARTED window=<prof_dir>` / `ERR <code> <reason>` |
| `stop` | `OK STOPPED window=<prof_dir>` |
| `status` | `OK state=<DISABLED\|READY\|COLLECTING\|STOPPING> last_window=<dir> exported=0\|1 events=<n>` |
| `set duration=<sec>` | `OK` / `ERR_INVALID_ARG`（仅窗口未启动时生效） |
| `help` | 命令列表 |

错误码：`ERR_NO_INIT`（DISABLED）、`ERR_BUSY`（窗口进行中/正在停止）、
`ERR_INVALID_ARG`、`ERR_PROF`（后端失败）。信号通道：`SIGUSR2` 切换采集（handler 只写
自管 pipe，管理线程执行实际 start/stop；**接管前保存服务原 handler，插件关闭/退出时恢复**）。

**采集后端接口**：

```cpp
class ProfilingBackend {
 public:
  virtual ~ProfilingBackend() = default;
  virtual bool Init(const std::string& output_dir) = 0;        // aclprofInit
  virtual void Finalize() = 0;                                 // aclprofFinalize
  virtual bool StartWindow(const Config& cfg) = 0;             // CreateConfig + Start
  virtual bool StopWindow(std::string* prof_dir) = 0;          // Stop + Destroy
  virtual std::string LastError() const = 0;
};
```

**外部接口契约**：

| 接口 | 契约 |
|---|---|
| CANN aclprof* | `aclprofInit(path,len)` → `aclprofCreateConfig(devices,n,metrics,NULL,mask)` → `aclprofStart/Stop` → `aclprofDestroyConfig` → `aclprofFinalize`；`data_types` 位掩码映射：task_time→`ACL_PROF_TASK_TIME`、aicore_metrics→`ACL_PROF_AICORE_METRICS`、acl_api→`ACL_PROF_ACL_API`、hccl→`ACL_PROF_HCCL_TRACE`、aicpu→`ACL_PROF_AICPU`（可扩展 ge_api_l0/l1、runtime_api、task_memory、l2cache、msproftx） |
| CANN 导出入口 | 形态① `msprof export timeline --collection-dir=<PROF>`（C++ pipeline）；形态② `python3 $TOOLKIT/tools/profiler/profiler_tool/analysis/msprof/msprof.py export timeline --collection-dir=<PROF>`（同一 C++ 引擎，本机实测可用）；`export summary --format=json` 同入口 |
| perf（可选） | `perf record -p <服务pid> -F 99 --call-graph=dwarf -o <PROF>/cpu_perf/perf.data`（窗口时长已知时尾部 `-- sleep <duration>`）；`perf report --stdio` 生成文本报告 |

### 3.4 数据模型

**配置数据模型（Config，环境变量 → 字段）**：

```cpp
struct Config {
  bool enable = false;              // ASCEND_PROF_ENABLE
  enum class Mode { kAuto, kOnDemand };
  Mode mode = Mode::kOnDemand;      // ASCEND_PROF_MODE
  std::string output_dir = "/var/log/ascend_prof";  // ASCEND_PROF_OUTPUT_DIR
  std::vector<int> device_ids = {0};// ASCEND_PROF_DEVICE_IDS
  std::vector<std::string> data_types = {"task_time", "aicore_metrics", "acl_api"};
  std::string aic_metrics = "pipe_utilization";  // ASCEND_PROF_AIC_METRICS
  std::vector<std::string> host_sys_types;  // ASCEND_PROF_HOST_SYS（如 "cpu,mem"；空 = 关）
  int host_sys_freq = 50;                   // ASCEND_PROF_HOST_SYS_FREQ（1~50 Hz）
  bool cpu_enable = false;            // ASCEND_PROF_CPU_ENABLE
  int cpu_freq = 99;                  // ASCEND_PROF_CPU_FREQ（perf -F）
  std::string cpu_callgraph = "dwarf"; // ASCEND_PROF_CPU_CALLGRAPH（dwarf | fp | none）
  std::string cpu_extra_args;         // ASCEND_PROF_CPU_EXTRA_ARGS（仅白名单内 perf 选项可透传，其余拒绝并告警；禁止 shell 拼接）
  int auto_duration_seconds = 60;   // ASCEND_PROF_AUTO_DURATION
  int auto_delay_seconds = 0;       // ASCEND_PROF_AUTO_DELAY（覆盖模型加载+warmup）
  uint64_t storage_limit_mb = 10240;// ASCEND_PROF_STORAGE_LIMIT_MB
  bool post_timeline = true;        // ASCEND_PROF_POST_PROCESS 含 timeline
  bool post_summary = true;         // 含 summary
  std::string socket_path;          // ASCEND_PROF_SOCKET（空 = /tmp/ascend_prof_<pid>.sock）
  std::string tool_path;            // ASCEND_PROF_TOOL_PATH（空 = 自动探测）
};
Config ParseConfigFromEnv();        // 解析 + 校验（非法值记日志并用默认值）
```

解析规则：布尔接受 `on/off/true/false/1/0`；`data_types`/`host_sys_types`/`aic_metrics`/
`cpu_callgraph` 走白名单校验（未知项告警并丢弃/回退）；`cpu_extra_args` 仅接受白名单内的 perf 选项（如 `-F`、`--call-graph`），非白名单项拒绝并告警，避免命令注入；数值超界钳位（host_sys_freq 1~50 等）；
`ASCEND_PROF_POST_PROCESS` 支持 `timeline,summary` / `none`。

**运行时数据模型**：

| 数据 | 形态 |
|---|---|
| `WindowStats` | `prof_dir / start_ms / stop_ms / timeline_events / exported`（§3.3） |
| PROF 目录 | `PROF_<dev>_<ts>_<pid><rand>/`：`device_*/`、`host/`、`*.db`（sqlite） |
| 时间线文件 | `mindstudio_profiler_output/msprof_<ts>.json`：Chrome Trace Event 列表（`name/pid/tid/ts/ph/args`） |
| step trace | `mindstudio_profiler_output/step_trace_<ts>.json` |
| 汇总报告 | `mindstudio_profiler_output/op_summary_*.json` 等 |
| 插件日志 | `<output_dir>/ascend_prof.log`，格式 `[YYYY-MM-DD HH:MM:SS.mmm][INFO] msg` |
| 导出日志 | `<output_dir>/ascend_prof_export.log` |
| perf 产物 | `<PROF>/cpu_perf/perf.data` + `cpu_perf_report.txt`（可选） |

消费：MindStudio Insight / chrome://tracing / Perfetto 直接打开时间线；监控脚本消费汇总 JSON。

### 3.5 安全实现模型

| 项 | 实现 |
|---|---|
| 控制通道访问 | UNIX socket 权限 **0600**；路径可配置（`ASCEND_PROF_SOCKET`）；被占用时后缀重试并告警 |
| 命令输入 | 单行 ≤256 字节；命令白名单解析（start/stop/status/set/help），非法命令返回 `ERR_INVALID_ARG` |
| 文件权限 | 插件创建文件沿用安全 umask（参考 CANN 工具 027 行为：导出产物 640/750，组外不可读）；监控消费方需同组或显式 chmod |
| 子进程隔离 | 导出/perf 子进程 `fork+exec`，**exec 前清除继承的 `LD_PRELOAD` 中本插件库条目与 `ASCEND_PROF_*` 环境变量**（防二次 aclprofInit / 多余 socket 日志）；`setpriority(nice)` 低优先级；输出重定向到独立日志；`waitpid` 带超时回收，无僵尸 |
| 信号安全 | `SIGUSR2` handler 只写自管 pipe（async-signal-safe），业务处理全部在管理线程 |
| 异常边界 | 所有后端异常在插件内捕获转为日志/错误码，不向服务抛异常；插件失败不改变服务进程行为 |
| 数据边界 | 仅采集性能数据（API 耗时/算子时间/指标/采样栈），不采集业务负载内容 |
| 退出清理 | 进程退出钩子：先停窗口 → 导出队列 Shutdown（join）→ Finalize → 关闭 fd，不无限等待 |
| 注入守卫 | 插件 constructor 设置环境变量标记 + 记录注入 pid，防止 fork 子进程二次初始化 aclprof（与子进程隔离清除继承变量互为双保险） |

### 3.6 构建模型

**CMake（`profiling/CMakeLists.txt`）**：

```cmake
cmake_minimum_required(VERSION 3.18)
project(ascend_prof CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ASCEND_TOOLKIT_HOME)
  set(ASCEND_TOOLKIT_HOME "/usr/local/Ascend/ascend-toolkit/latest")
endif()

add_library(ascend_prof SHARED
  src/config.cpp src/logger.cpp src/profiler_manager.cpp
  src/window_controller.cpp src/control_server.cpp src/disk_manager.cpp
  src/post_processor.cpp src/acl_profiling_backend.cpp)
target_include_directories(ascend_prof PUBLIC src ${ASCEND_TOOLKIT_HOME}/include)
target_link_libraries(ascend_prof PRIVATE
  -L${ASCEND_TOOLKIT_HOME}/lib64 -lmsprofiler pthread)
target_compile_options(ascend_prof PRIVATE -Wall -Wextra -Werror)

# 单测（无需 NPU：config / 状态机 / socket 协议，使用 FakeBackend）
enable_testing()
add_executable(test_config tests/test_config.cpp src/config.cpp src/logger.cpp)
add_test(NAME config COMMAND test_config)
add_executable(test_state_machine tests/test_state_machine.cpp
  src/profiler_manager.cpp src/window_controller.cpp src/config.cpp src/logger.cpp)
add_test(NAME state_machine COMMAND test_state_machine)
add_executable(test_control_server tests/test_control_server.cpp
  src/control_server.cpp src/profiler_manager.cpp src/window_controller.cpp
  src/config.cpp src/logger.cpp)
add_test(NAME control_server COMMAND test_control_server)
```

**注入方式（不改服务代码）**：

```bash
# tools/run_with_prof.sh（摘要）
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export LD_PRELOAD=/path/to/libascend_prof.so${LD_PRELOAD:+:$LD_PRELOAD}
export ASCEND_PROF_ENABLE=on ASCEND_PROF_MODE=on-demand
exec "$@"   # 原样启动推理服务
```

**部署环境**：生产镜像保留完整 CANN（含 profiler_tool 与 python3，已确认）；perf 为可选
组件，镜像内安装（推荐）或宿主机安装后 bind-mount；`ASCEND_PROF_OUTPUT_DIR` 指向独立挂载盘；
导出子进程依赖容器内 CANN 分析入口。

**与 demo_frm 关系**：零代码侵入（`dlrm_infer_service` 不引用本模块头文件）；未来服务若希望
主动集成（如精确“推理请求窗口”），可调用 `ascend_prof.h` 的 `ProfilingControl`（可选，不在本期范围）。

---

## 4. 运行视图设计

### 4.1 交互模型

**时序 A：进程启动初始化（文字时序；ctor 早于服务 aclInit，满足 R1）**：

```
进程启动（LD_PRELOAD 已注入）
 └─ ascend_prof.so constructor
     ├─ Logger.Open(output_dir)
     ├─ cfg = ParseConfigFromEnv()；cfg.enable==false → 不动作（DISABLED）
     ├─ PostProcessor.Probe()（能力探测，形态①/②）
     ├─ Backend.Init(output_dir)  ← aclprofInit，早于服务 aclInit（R1）
     └─ ControlServer.Start()（socket + SIGUSR2 + 管理线程）→ READY
服务 main → aclInit → 模型加载 → warmup（插件无感知）
```

**auto 模式**（启动即采集）：

```
READY 后等待 auto_delay_seconds（默认 0，建议配成 ≥ 模型加载+warmup 时长）
WindowController.Arm(auto_duration_seconds)
管理线程：StartWindow → COLLECTING
  …… 稳定负载推理 ……
deadline 到 → StopWindow → STOPPING → 落盘 PROF_xxx → READY
PostProcessor.Submit(PROF)（异步导出时间线 + 汇总）
```

> 说明：auto 是**定时窗口**，无法精确对齐“warmup 后的推理段”；精确对齐请用 on-demand
> 在负载稳定后手动触发。auto 主要服务启动回归 / 冒烟。

**on-demand 模式（文字时序，含 perf 与导出）**：

```
运维: echo "start 120" | socat - UNIX-CONNECT:/tmp/ascend_prof_<pid>.sock
管理线程: 校验 READY → Backend.StartWindow → COLLECTING（响应 OK STARTED）
          若 cpu_enable，同时 CpuProfiler.Start（perf record，窗口对齐）
  120s 到 / 收到 "stop" → Backend.StopWindow → 落盘 → READY
  → 后处理线程：CpuProfiler.Stop（SIGINT + waitpid）→ perf report 文本
  → DiskManager.OnWindowClosed + PostProcessor.Submit（timeline + summary）
多次窗口重复上述，服务进程全程不重启。
```

**后处理与磁盘轮转**：

```
PostProcessor worker: 取 PROF → fork/exec msprof export timeline → 校验 JSON
                     → fork/exec msprof export summary → 回填 events → 记日志
DiskManager: 导出完成（或窗口关闭且无 in-flight 导出）后 EnforceLimit()：超限按 mtime 轮转删除旧 PROF（跳过最新一窗与 in-flight 导出目录）
```

### 4.2 并发模型

**线程模型**：

| 线程 | 职责 | 阻塞点 |
|---|---|---|
| 服务线程（外部） | 推理 | 无感知 |
| 管理线程（ControlServer） | socket/信号/超时轮询，串行执行窗口命令，**唯一调用 aclprof*** | `poll()` |
| 后处理线程（PostProcessor） | 导出队列消费，fork/exec 子进程 | 队列 condvar |

**状态机（并发安全的状态迁移）**：

```mermaid
stateDiagram-v2
    direction TB
    [*] --> DISABLED : 构造（enable=off，零副作用）
    DISABLED --> READY : 配置开启且 aclprofInit 成功
    READY --> COLLECTING : StartWindow（auto 延迟到 / 收到 start）
    COLLECTING --> STOPPING : 收到 stop / 窗口超时
    STOPPING --> READY : 落盘完成 / 落盘失败（告警，可继续采集）
    STOPPING --> DISABLED : aclprofStop 失败（后端不可信，降级不重试）
    READY --> READY : StartWindow 失败（设备冲突类，告警，可重试）
    READY --> DISABLED : StartWindow 失败（后端不可信，降级不重试）
    COLLECTING --> DISABLED : 窗口内错误（降级）
    DISABLED --> [*] : 进程退出
```

**并发约束**：

- `ProfilerManager::mu_` 串行化所有 aclprof* 调用（管理线程单写，读端 `atomic<WindowState>`）；
- 后处理与下一窗口错峰（worker 队列），导出子进程 `nice` 低优先级；
- 进程退出钩子（`atexit`/静态析构）：若 `COLLECTING` → 先 `StopWindow`，再
  `PostProcessor::Shutdown`（join）、`Backend.Finalize`、`ControlServer.Stop`；
  **注：`atexit` 为 LIFO，插件钩子晚于服务自身注册的 `aclFinalize` 执行；若 `aclprofStop` 报
  运行时已拆解/调用失败，仅记日志并尽力保留已落盘数据，不阻塞退出**；
- 退出钩子**不抛异常、不无限等待**（子进程 wait 带超时）；
- **性能影响控制**：窗口外零开销；默认最小模块集（task_time + pipe_utilization + acl_api）；
  单指标一次采集；输出目录独立挂载盘；HCCL/AICPU/内存类指标按需开（实测见 §5.4）。

---

## 5. DT 设计

### 5.1 前置验证程序 `probe_msprof`（容器内，先于开发）

| 用例 | 验证点 |
|---|---|
| P1 | `aclprofInit` 在 `aclInit` 前调用成功；在 `aclInit` 后调用失败/成功？（决定窗口策略 A/B，R1） |
| P2 | 一次 Init 内多次 Start/Stop：结果累积同一 PROF 目录还是每次新目录？（R2） |
| P3 | `aclprofSetConfig(ACL_PROF_STORAGE_LIMIT)` 单位与生效时机（R3） |
| P4 | `profilerResultPath` 目录是否需预先存在（mkdir 双保险，R4） |
| P5 | 时间线导出（形态②）在目标容器内可跑通、JSON 可解析（R8 基线） |
| P6 | `aclprofSetConfig` 开 host sys 后：PROF 是否含 host cpu/内存采样数据；API 模式可用性（R9） |
| P7 | 容器内 perf 冒烟：`perf record -p <pid> -F 99` 可用；`perf_event_open` 未被 seccomp 拦截（R10） |
| P8 | 同一进程冲突：CLI 采集（`--application` 包一个 aclInit 最小程序）进行中，内嵌 `aclprofInit` 的返回行为（R11） |
| P9 | 同一设备冲突：进程 A 窗口进行中，进程 B `aclprofStart` 的返回码（R12） |

### 5.2 单元测试（无需 NPU，FakeBackend，宿主机可跑）

- `test_config`：env 解析、非法值回退默认、白名单过滤、数值钳位；
- `test_state_machine`：READY→COLLECTING→STOPPING→READY、STOPPING 失败→DISABLED、非法状态拒绝、失败降级 DISABLED；
- `test_control_server`：socket 协议各命令/错误码、信号字节触发切换。

### 5.3 集成测试（容器内）

- 模拟推理服务（循环 `aclmdlExecute`）注入插件：
  - auto 模式产出 PROF + 时间线；
  - on-demand 多次窗口（策略 A/B 按 P1/P2 结论）；
  - 导出产物可被 chrome://tracing / Insight 打开（时间线 JSON 可解析、event 数 > 0）；
  - 磁盘轮转：超限后最旧 PROF 被清理。

### 5.4 性能 A/B（R6）

- 固定负载（固定 batch、80% 峰值 QPS），预热；
- 三组：profiling off / 默认模块集 / 全模块集，各 ≥60s；
- 对比 avg / p99 时延、吞吐；目标：默认模块集 p99 增幅 ≤5%（阈值由业务定）；
- 另测导出耗时（R7）与 perf 采样开销（R10）。

### 5.5 回归

- 注入失败、磁盘满、socket 冲突、导出失败、时间线为空、进程退出钩子等降级路径；
- 与 msprof CLI 采集的冲突场景（P8/P9 结论下的行为）。

### 5.6 测试组织与门禁

- CTest 组织：无 NPU 用例（config/state_machine/control_server）宿主机 CI 可跑；
  NPU 用例（probe/集成/A-B）在 `frm_test` 容器内跑；
- 门禁：单测全过 + probe 约束结论表 + A/B 结果 ≤ 阈值 才算特性完成；
- 按 PR 粒度（≤1000 行）拆分，每个 PR 附带对应单测，评审通过后提交。

---

## 附录 A：开发里程碑

| 里程碑 | 内容 | 产出 |
|---|---|---|
| M1 | 前置验证：`probe_msprof.cpp` + 容器内跑 P1~P9 | 约束结论表（窗口策略 A/B、mkdir、STORAGE_LIMIT、host sys、perf、冲突） |
| M2 | 骨架：Config / Logger / ProfilingBackend / ProfilerManager（FakeBackend） | 单测 test_config / test_state_machine 通过 |
| M3 | AclProfilingBackend + ControlServer（socket/信号）+ WindowController | test_control_server 通过；容器内模拟服务可窗口启停 |
| M4 | DiskManager + PostProcessor（能力探测/导出/校验） | 容器内产出时间线 + 汇总 + 轮转验证 |
| M5 | CpuProfiler（perf，可选）+ 集成收尾：run_with_prof.sh、README、A/B | 完整插件可注入 demo_frm 并产出全部产物 |

## 附录 B：错误处理与降级策略

| 场景 | 处理 |
|---|---|
| `ASCEND_PROF_ENABLE=off` | constructor 直接返回，零副作用（DISABLED） |
| `aclprofInit` 失败（晚于 aclInit、或与 msprof CLI 采集冲突） | 记日志 → DISABLED，服务无感知（不抢占、不重试） |
| `aclprofStart` 失败 | 区分两类：**设备冲突类（R12，可恢复）** → 窗口告警，状态回 READY（下次可重试）；**后端异常（不可信）** → DISABLED，不重试 |
| `aclprofStop` 失败（后端异常） | 状态 → DISABLED（不重试）；已落盘数据尽力保留 |
| 窗口命令在非法状态 | 返回 `ERR_BUSY/ERR_NO_INIT`，状态不变 |
| 落盘失败（磁盘满 / 目录不可写） | DiskManager 轮转 + 告警；状态回 READY，服务继续 |
| 能力探测失败（①②都不可用） | 记录日志；`start` 返回 `ERR_PROF`；原始采集不受影响 |
| 导出失败 / 时间线为空 | `exported=false` + 告警；原始 PROF 保留，可事后手工导出 |
| perf 不可用 / 被 seccomp 拒绝 | 记录告警；NPU 采集不受影响 |
| socket 被占用 | 后缀 `_<pid>_<seq>` 重试 + 告警 |
| 进程退出 | 钩子：先停窗口 → 导出队列 Shutdown（join）→ Finalize |

所有后端异常在插件内捕获并转为日志/错误码，**绝不影响推理主流程**。
