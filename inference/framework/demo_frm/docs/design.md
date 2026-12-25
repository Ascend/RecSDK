# DLRM AOTI 推理服务 — 详细设计文档（C++ / NPU 版）

> 版本：v0.2（待评审）
> 日期：2026-12-15
> 关联任务：task.md —— 开发推理服务（输入 golden 张量 → AOTI 推理 → 结果与黄金用例匹配）
>
> 变更记录：v0.1 为 Python/CPU 方案，按用户要求修正为 **C++ 推理服务框架 + 仅 NPU 版模型**，v0.1 作废。

---

## 1. 概述

### 1.1 目标

用 **C++** 实现一个 **NPU 推理服务**：加载 DLRM 的 NPU 版 AOTI 产物（`dlrm_aoti_npu.pt2`），接收**黄金用例中组织好的输入张量**（`dense_x / offsets / indices`），执行 **warm_up → forward 推理**，输出结果为 `pred [B,1]`，精度与黄金用例匹配（`max|diff| < 1e-4`）。

### 1.2 范围

| 包含 | 不包含 |
|---|---|
| C++ 推理服务（模型加载 / warm_up / forward / 精度校验） | Python 服务（仅保留离线工具：golden 转二进制） |
| **仅 NPU 版模型**（`dlrm_aoti_npu.pt2`） | CPU 版模型（不纳入服务） |
| golden 张量输入的读取与校验 | 原始文本特征编码（输入由黄金用例直接给张量） |
| DT 用例（C++ 断言测试） | 训练 / 导出（已完成） |

### 1.3 输入输出规格（黄金用例口径）

| 项 | 规格 |
|---|---|
| 输入 1 | `dense_x [B,13]` float32，原始稠密值（缺失/负值已按 0 处理） |
| 输入 2 | `offsets [26,B]` int64，每行 `0..B-1` |
| 输入 3 | `indices [26,B]` int64，每列特征索引 |
| 输出 | `pred [B,1]` float32，点击概率（模型内已含 sigmoid） |
| 精度标准 | `max\|pred - golden_pred\| < 1e-4`（三档：B1 / B32 / B128） |

---

## 2. 背景与关键依赖

### 2.1 模型产物（NPU AOTI 包）

`RecSDK/benchmark//workspace/RecSDK/benchmark/models/dlrm_meta/dlrm/dlrm_aoti_npu.pt2`（2.1GB），本质是 zip 包：

```
data/aotinductor/model/*.wrapper.so    ← 编译后的推理执行体（含 kernel 调用）
data/aotinductor/model/*.so            ← kernel 库
data/weights/*                          ← 模型权重（26 张 embedding 表 + MLP）
```

- 已实测：Python 侧 `aoti_load_package` + 输入放 NPU 可运行，golden 对拍 `max|diff| ≤ 1.2e-7`（见问题记录 4.15）；
- 该包 **只适用于 NPU 环境**（编译目标为 Ascend950）。

### 2.2 C++ 侧加载/执行 AOTI 的途径（本设计选型）

| 方案 | 说明 | 采纳 |
|---|---|---|
| **A. libtorch + AOTI C++ API** | 链接 `libtorch_cpu.so`，使用 `torch::inductor::AOTIModelPackageLoader`（Python `aoti_load_package` 的底层实现）执行 `boxed_run`；NPU 张量/上下文由 **torch_npu C++ 库**（`libtorch_npu.so`，含 `torch_npu/csrc/inductor/aoti_runner/` 头）提供 | ✅ 主方案 |
| B. 自研解析 .pt2 + ACL 直接调用 | 解析 zip、手动 dlopen wrapper.so、直接走 ACL/rtKernelLaunch | 备选（复杂，仅当 A 不可行时） |
| C. Python 进程 + IPC | C++ 通过 IPC 调 Python 运行时 | ❌ 用户明确不用 Python |

> 依据（容器内历史实测记录）：`libtorch_cpu.so` 内含 `torch::inductor::AOTIModelPackageLoader`/`AOTIModelContainerRunner`（gdb 栈可见）；`torch_npu` 提供 `aoti_runner/model_container_runner_npu.h` 等 NPU 专用 AOTI 头文件。**实现前需在容器内最终确认头文件与符号可用性**（见 §7 风险）。

### 2.3 运行环境依赖

| 组件 | 版本/要求 |
|---|---|
| CANN | 9.2.1（`/usr/local/Ascend/cann`，需 `source set_env.sh`） |
| torch C++ | torch 2.10.0+cpu 的 libtorch（`.so` + `share/cmake/Torch`） |
| torch_npu C++ | **2.10.0.post7** 的 `libtorch_npu.so` + 头文件（NPU AOTI 配套） |
| triton_ascend | 3.6.0（运行时 kernel 已固化在包内，C++ 侧无需 Python triton，但需其运行时库随 CANN 可用） |
| libpython | python3.11（需链接 `libpython3.11` 且 `--no-as-needed`；仅符号依赖，运行时不执行 Python 代码，需 `Py_Initialize(); PyEval_SaveThread();` 引导） |
| 编译器 | **gcc-toolset-12**（12.3.1，与 libtorch 构建链保持一致，规避此前 libstdc++ ABI 冲突） |
| 构建 | CMake ≥ 3.18 |
| 设备 | Ascend950DT（8 张卡，按 `ASCEND_RT_VISIBLE_DEVICES` 逗号形式指定） |

---

## 3. 总体设计

### 3.1 架构

```
┌────────────────────────────────────────────────────────────┐
│                  dlrm_infer_service（C++ 可执行）             │
│                                                            │
│  ConfigLoader ──→ ModelLoader ──→ WarmUp ──→ Inference ──→ PrecisionCheck
│  (模型/设备/       (加载 .pt2，     (B=1 自检)   (boxed_run)    (与 golden 对拍)
│   golden 路径)      NPU 上下文)                              │
└────────────────────────────────────────────────────────────┘
        │                │                    │
        ↓                ↓                    ↓
   golden 二进制     libtorch AOTI        ACL / NPU 内核
   输入张量          + libtorch_npu
```

### 3.2 服务流程（对应任务细化第 1 条）

```
① 模型加载（AOTIModelPackageLoader，NPU 设备）
② warm_up（B=1 golden 输入 forward，自检 shape/dtype/精度）
③ 黄金用例输入（从二进制文件加载 B1/B32/B128 三档张量）
④ forward 推理（boxed_run）
⑤ 得出结果（pred [B,1] → 内存/文件输出，并做精度校验）
```

### 3.3 组件职责

| 组件 | 职责 |
|---|---|
| `ConfigLoader` | 读取配置（模型路径、设备 id、golden 数据路径、阈值、batch 列表） |
| `ModelLoader` | 用 libtorch AOTI API 加载 `.pt2`，初始化 NPU 上下文，返回模型句柄 |
| `WarmUp` | 用 B=1 输入执行一次 forward，校验输出规格与精度 |
| `Inference` | 输入校验 → forward → 输出 `pred` |
| `PrecisionCheck` | 与 golden 参考输出对比，输出差异报告 |
| `GoldenIO` | 读取 golden 二进制输入/参考输出 |
| `main` | 串联流程；CLI 参数解析；返回码（0=通过，非 0=失败） |

---

## 4. 详细设计

### 4.1 模型加载（ModelLoader）

- 接口（与实际实现一致，5 参构造）：

  ```cpp
  class ModelLoader {
  public:
      // 加载 NPU 版 .pt2；device_id 为 NPU 卡号（逻辑号，0~127）
      static std::unique_ptr<AOTIModelHandle> Load(const std::string& package_path, int64_t device_id);
  };
  ```

- 实现要点：
  1. 初始化 ACL/torch_npu 上下文（设置 device，等价 Python 的 `torch.npu.set_device`）；
  2. `AOTIModelPackageLoader(package_path, model_name="model", run_single_threaded=false, num_runners=1, device_index)` 加载——**device_index 为第 5 个整型参数，决定模型运行卡**；`device_str`（`"npu:<id>"`）仅用于构造输入张量与日志（见 `model_loader.cpp`）；
  3. 读取模型元信息（输入个数 3、输出 1、输入 dtype/shape）；
  4. 失败抛异常并带明确错误（路径/设备/ABI 信息）。
- 生命周期：进程内加载一次，常驻；服务退出时释放（析构顺序：模型→上下文）。

### 4.2 warm_up

- 输入：golden 的 **B1 档**（dense_x[1,13]、offsets[26,1]、indices[26,1]），构造 NPU 张量；
- 执行一次 forward；
- 校验：
  1. 不抛异常；
  2. 输出 shape `[1,1]`、dtype float32；
  3. 与 golden `B1_pred` 对拍 `max|diff| < 1e-4`（自检）；
- 记录耗时（首次 kernel/内存初始化）。

### 4.3 输入张量读取（GoldenIO）

- golden 数据来源：`golden/golden.npz`（zip + npy 格式，C++ 直读需 zlib/npy 解析，易错）；
- **方案（推荐）**：离线工具 `golden2bin`（Python，一次性运行）将 golden 转为 C++ 友好二进制：

  ```
  golden/bin/B1_dense_x.bin    (float32, B1×13 行优先)
  golden/bin/B1_offsets.bin    (int64,   26×B1 行优先)
  golden/bin/B1_indices.bin    (int64,   26×B1 行优先)
  golden/bin/B1_pred.bin       (float32, B1×1，参考输出)
  golden/bin/B32_* / B128_*
  golden/bin/manifest.json     (各档 B、shape、dtype)
  ```

- C++ 侧按 manifest 读取二进制到 `std::vector` 构造张量；**运行时不执行任何 Python 业务代码**（不解析 npz、不跑 Python 推理），但**仍需链接 libpython3.11（`--no-as-needed`）并在进程启动时完成 `Py_Initialize(); PyEval_SaveThread();` 解释器引导**——`libtorch_npu.so → libtorch_python.so` 依赖 362 个 Python C-API 符号，缺链/不引导会在启动阶段报 `undefined symbol` 或 core dump（见 §6 实现关键结论与 README §4）；
- 备选：C++ 集成 zlib + npy 解析直接读 npz（如需运行时直读）。

### 4.4 推理（Inference）

- 接口：

  ```cpp
  class InferenceService {
  public:
      void WarmUp();
      std::vector<float> Infer(const std::vector<float>& dense_x,      // [B,13]
                               const std::vector<int64_t>& offsets,    // [26,B]
                               const std::vector<int64_t>& indices);   // [26,B]
  };
  ```

- 输入校验（NFR-3）：

  | 校验项 | 规则 |
  |---|---|
  | 长度 | dense_x = B×13；offsets/indices = 26×B |
  | dtype | 由容器类型保证（float32 / int64） |
  | 索引范围 | `indices[c][b] ∈ [0, counts[c])`（counts 读 npz；校验可配置开关） |
  | offsets | 每行 `0..B-1` |

- 执行：将输入转为 `std::vector<at::Tensor>`（NPU 张量）→ `boxed_run`；
- 输出：`pred [B,1]` float32 拷回主机内存。

### 4.5 精度校验（PrecisionCheck）

- 三档 B1/B32/B128：`max|pred - golden_pred| < 1e-4`；
- **端到端指标（10 万条）**：分批推理（1024/批）→ 计算 accuracy（`pred>=0.5` 与 label 比对）与 ROC-AUC（rank-based，并列平均秩，与 sklearn 口径一致）→ 与参考对比：
  - `|acc - ref_acc| < 1e-3`、`|auc - ref_auc| < 1e-3`、`max|pred - pred_ref| < 1e-4`；
- 输出报告：每档 diff、耗时、PASS/FAIL 汇总 + 端到端指标报告；
- 服务 CLI 返回码：全部 PASS=0，否则=1。

### 4.6 配置

| 配置项 | 默认值 | 说明 |
|---|---|---|
| model_path | `/workspace/RecSDK/benchmark/models/dlrm_meta/dlrm/dlrm_aoti_npu.pt2` | NPU 版模型 |
| device_id | 0 | 逻辑卡号（相对 `ASCEND_RT_VISIBLE_DEVICES`） |
| golden_bin_dir | `golden/bin` | 二进制张量目录 |
| counts_path | `models/dlrm_meta/dlrm/input/train_fea_count.npz` | 索引范围校验用 |
| diff_threshold | 1e-4 | 精度阈值 |
| batches | `1,32,128` | 校验档位 |
| check_input_range | true | 是否校验索引范围 |

### 4.7 构建（CMake）

```cmake
cmake_minimum_required(VERSION 3.18)
project(dlrm_infer_service CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(Torch REQUIRED)              # torch 2.10.0 的 TorchConfig.cmake
include_directories(${TORCH_INSTALL_PREFIX}/include
                    ${TORCH_NPU_INCLUDE_DIR})   # torch_npu 头（post7）
link_directories(${TORCH_INSTALL_PREFIX}/lib ${TORCH_NPU_LIB_DIR})
add_executable(dlrm_infer_service src/main.cpp src/model_loader.cpp ...)
target_link_libraries(dlrm_infer_service torch torch_cpu torch_npu)
```

- 编译器：`gcc-toolset-12`（12.3.1），`-D_GLIBCXX_USE_CXX11_ABI=1`（与 wheel 一致）；
- **必须链接 libpython（`--no-as-needed`）并在启动时 `Py_Initialize(); PyEval_SaveThread();`**（AOTI 包经 `libtorch_npu → libtorch_python` 依赖 Python C-API；缺链报 `undefined symbol: PyExc_ValueError` / core dump）：

  ```cmake
  find_package(Python3 COMPONENTS Development REQUIRED)
  target_link_libraries(dlrm_infer_service torch torch_cpu torch_npu
                        -Wl,--no-as-needed ${Python3_LIBRARIES} -Wl,--as-needed)
  ```

- 运行前：`source /usr/local/Ascend/cann/set_env.sh`；`LD_LIBRARY_PATH` 含 `libtorch/lib`、`torch_npu/lib`、CANN 库路径；
- 设备指定：`ASCEND_RT_VISIBLE_DEVICES=2,3`（逗号分隔！）。

### 4.8 目录结构与交付物

```
RecSDK/benchmark/inference/framework/demo_frm/   （随 RecSDK 仓管理）
├── CMakeLists.txt
├── README.md                      # 构建/运行说明
├── docs/design.md                 # 本文档
├── src/
│   ├── main.cpp                   # CLI 入口：load → warm_up → infer → verify
│   ├── config.h / config.cpp
│   ├── model_loader.h / model_loader.cpp
│   ├── inference_service.h / inference_service.cpp
│   ├── precision_check.h / precision_check.cpp
│   └── golden_io.h / golden_io.cpp
├── tests/
│   └── test_dlrm_infer.cpp        # TC-01~09
├── tools/
│   ├── golden2bin.py              # 离线：golden.npz → bin/（B1/B32/B128，一次性）
│   ├── gen_metric_bin.py          # 离线：train.txt+golden → metric/（10 万条端到端，一次性）
│   └── prepare_testdata.sh        # 一键生成 testdata/golden/bin + metric
└── testdata/golden/
    ├── bin/                       # B1/B32/B128 的 *.bin + manifest.json
    └── metric/                    # 10 万条端到端指标数据 + manifest.json
```

外部数据依赖（同在仓内，运行时用 --model / --golden-bin-dir 指向）：
`/workspace/RecSDK/benchmark/models/dlrm_meta/dlrm/dlrm_aoti_npu.pt2`（2.1GB）、`golden/golden.npz`（源数据，已转二进制）。

### 4.9 服务形态

- **本阶段默认：C++ 可执行（CLI）**，一次运行完成"加载 → warm_up → 三档推理 → 对拍"；
- 接口设计为可嵌入形式（`InferenceService` 类），后续可对接用户的 C++ 框架（作为其 provider 插件）；
- HTTP/gRPC 封装：**默认不做**，待确认（见 §7）。

---

## 5. 测试设计（DT 用例）

| ID | 类型 | 用例 | 预期 |
|---|---|---|---|
| TC-01 | 单元 | 加载 NPU 版 .pt2（device 有效） | 成功；元信息：3 输入/1 输出 |
| TC-02 | 单元 | 加载非法路径 / 设备不可用 | 抛异常且信息明确 |
| TC-03 | 集成 | warm_up（B=1 golden） | 通过；diff < 1e-4 |
| TC-04 | 集成 | 推理 golden B1 | max\|diff\| < 1e-4 |
| TC-05 | 集成 | 推理 golden B32 | max\|diff\| < 1e-4 |
| TC-06 | 集成 | 推理 golden B128 | max\|diff\| < 1e-4 |
| TC-07 | 单元 | 非法输入（长度/dtype/索引越界） | 抛参数错误 |
| TC-08 | 回归 | 三档全量对拍 | 全 PASS，返回码 0 |
| TC-09 | 集成 | 端到端指标（10 万条） | accuracy/AUC/max\|pred-ref\| 与参考对齐 |

测试形式：C++ 可执行测试（`ctest`/直接运行），断言失败即非 0 退出；结果输出 diff 表格。

---

## 6. 实施计划（开发顺序）

| 步骤 | 内容 | 产出 | 状态 |
|---|---|---|---|
| 1 | 环境确认（容器内验证 C++ AOTI 头文件/符号、libtorch_npu 链接、golden2bin） | 可行性结论 | ✅ 已完成（见 README §5） |
| 2 | golden2bin 工具 + 二进制数据 | `golden/bin/*` | ✅ 已完成 |
| 3 | ModelLoader + 最小 forward（B1） | 能加载并跑出结果 | ✅ 已完成 |
| 4 | WarmUp + 三档推理 + PrecisionCheck | CLI 全流程 | ✅ 已完成（三档 PASS） |
| 5 | 输入校验 + 错误处理 + 日志 | 健壮性 | ✅ 已完成 |
| 6 | DT 用例 + README | 交付 | ✅ 已完成（TC-01~09 全过） |

> **实现关键结论**（env 确认结果）：① NPU runner 需自定义转发子类注册；② 必须 `c10::register_privateuse1_backend("npu")`；③ 需链接 libpython3.11（`--no-as-needed`）；④ 进程启动必须 `Py_Initialize(); PyEval_SaveThread();`（torch_npu AOTI 运行时的 GIL 依赖，仅解释器引导，不运行 Python 代码）。详见 README §5 与问题记录 5.2~5.6。

---

## 7. 风险与待确认项

| # | 事项 | 说明/结论 | 状态 |
|---|---|---|---|
| 1 | **C++ AOTI NPU API 可用性** | 已确认：libtorch 提供 `AOTIModelPackageLoader`；torch_npu runner 未导出→自定义转发子类注册；需 c10 设备名注册 + libpython 链接 + `Py_Initialize` 引导 | ✅ 已解决 |
| 2 | **golden 输入格式** | 二进制（golden2bin） | ✅ 已采用 |
| 3 | **服务形态** | CLI 可执行 | ✅ 已采用 |
| 4 | **与自研框架的对接方式** | 独立可执行；接口按可嵌入设计 | 待框架侧信息 |
| 5 | **编译工具链** | gcc-toolset-12 | ✅ 已采用 |
| 6 | **DT 运行环境** | NPU 卡 6,7 | ✅ 已采用 |
| 7 | **索引范围校验开销** | 索引范围校验默认开启（配置项 `check_input_range`）；`--no-verify` 只推理不比对（跳过对拍与报告） | ✅ |
