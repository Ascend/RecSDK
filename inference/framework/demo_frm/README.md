# DLRM AOTI 推理服务（C++ / NPU）

RecSDK 仓内推理服务模块：加载 NPU 版 AOTI 模型（`dlrm_aoti_npu.pt2`），执行
**模型加载 → warm_up → golden 输入 → forward 推理 → 精度对拍**。

> 设计文档：`docs/design.md`（v0.2）
> 位置：`inference/framework/demo_frm/`（随 RecSDK 仓一起管理）
> 环境：docker 镜像 `recsdk:26.2.0-cann9.2.1-950-openeuler22.03-py3.11-pt`（容器名 `frm_test`），CANN 9.2.1，torch 2.10，torch_npu 2.10.0.post7，triton_ascend 3.6.0

---

## 1. 目录结构

```
inference/framework/demo_frm/
├── CMakeLists.txt
├── README.md
├── docs/
│   └── design.md                # 详细设计文档（v0.2）
├── src/
│   ├── main.cpp                 CLI 入口（load → warm_up → infer → verify）
│   ├── config.h / config.cpp    配置与命令行
│   ├── model_loader.h / .cpp    AOTI 模型加载（libtorch + torch_npu）
│   ├── inference_service.h/.cpp warm_up / Infer / VerifyGolden / VerifyMetric
│   ├── precision_check.h/.cpp   对拍报告
│   └── golden_io.h / .cpp       golden 二进制读取
├── tests/
│   └── test_dlrm_infer.cpp      DT 用例 TC-01~09
├── tools/
│   ├── golden2bin.py            golden.npz → bin/（B1/B32/B128，离线一次性）
│   ├── gen_metric_bin.py        端到端指标（10 万条）→ metric/（离线一次性）
│   └── prepare_testdata.sh      一键生成 testdata/golden/bin + metric
└── testdata/
    └── golden/
        ├── bin/                 B1/B32/B128 的 *.bin + manifest.json（已生成）
        └── metric/              10 万条端到端指标数据（46MB，已生成）
```

---

## 2. 手动运行步骤（照抄即可）

> 命令默认在**容器内**执行（标注"宿主机"的除外）。模型/数据位于另一仓：
> `/workspace/RecSDK/benchmark/`（模型包、train.txt、golden.npz、特征字典），需要通过训练DLRM_META模型得到。

### 步骤 0：创建容器后，确认容器在运行（宿主机执行）

```bash
docker ps --filter name=frm_test
docker start frm_test      # 如果没在运行
```

### 步骤 1：进入容器并加载环境

```bash
docker exec -it frm_test bash
# 容器内：
source /usr/local/Ascend/cann/set_env.sh                 # 必须，否则 torch_npu 报 libhccl.so
source /opt/buildtools/torch_v1_pt2.10.0/bin/activate    # 2.10 venv
python3 -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__)"
# 期望输出: 2.10.0+cpu 2.10.0.post7
```

### 步骤 2：确认卡空闲（用卡 6）

```bash
npu-smi info
# 看 6 行的 HBM-Usage 是否为 0 / 0；若被占用，换空闲卡（步骤 5 的 ASCEND_RT_VISIBLE_DEVICES 相应改）
# 注：推理单卡即可（--device 0 = 逻辑卡 0 = 物理卡 6）
```

### 步骤 3：准备测试数据（testdata 不入库）

**testdata/ 不随仓库分发**（`.gitignore` 已忽略），由 benchmark 的训练产物生成。
首次使用前执行：

```bash
cd /workspace/FrmBranch/RecSDK
bash inference/framework/demo_frm/tools/prepare_testdata.sh   # 默认 benchmark 目录 /workspace/RecSDK/benchmark
# 或指定目录：BENCHMARK_DIR=/path/to/benchmark bash inference/framework/demo_frm/tools/prepare_testdata.sh
# 约 1 分钟，生成 testdata/golden/bin（B1/B32/B128）+ testdata/golden/metric（10 万条）
```

生成后可检查：

```bash
ls -lh inference/framework/demo_frm/testdata/golden/bin/manifest.json      # golden 三档
ls -lh inference/framework/demo_frm/testdata/golden/metric/manifest.json   # 端到端 10 万条
ls -lh /workspace/RecSDK/benchmark/models/dlrm_meta/dlrm/dlrm_aoti_npu.pt2  # 2.1GB 模型包
```

> 前提：benchmark 已完成训练与黄金用例生成（`golden/golden.npz`、`dataset/dlrm_meta/train.txt`、特征字典 `models/dlrm_meta/dlrm/input/`）。

### 步骤 4：（可选）重新编译

```bash
cd /workspace/FrmBranch/RecSDK/inference/framework/demo_frm
rm -rf build && mkdir -p build && cd build
export CC=/opt/openEuler/gcc-toolset-12/root/usr/bin/gcc
export CXX=/opt/openEuler/gcc-toolset-12/root/usr/bin/g++
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j8
# 成功时生成: dlrm_infer_service、test_dlrm_infer
```

> 编译器建议 **gcc-toolset-12**（12.3.1）：与 libtorch 构建链的 libstdc++ ABI 保持一致
> （此前 CPU 侧遇到过 ABI 冲突；CMake 已内置 `--no-as-needed` 链接 libpython 等关键配置）。

### 步骤 5：设置运行环境（关键）

```bash
export ASCEND_RT_VISIBLE_DEVICES=6       # 推理单卡即可；物理卡 6 → 逻辑卡 0；(逗号分隔，勿用 0-7 区间写法)
TP=/opt/buildtools/torch_v1_pt2.10.0/lib/python3.11/site-packages
export LD_LIBRARY_PATH=$TP/torch/lib:$TP/torch_npu/lib:$LD_LIBRARY_PATH
```

### 步骤 6：运行推理服务

```bash
cd /workspace/FrmBranch/RecSDK
./inference/framework/demo_frm/build/dlrm_infer_service \
    --model /workspace/RecSDK/benchmark/models/dlrm_meta/dlrm/dlrm_aoti_npu.pt2 \
    --golden-bin-dir inference/framework/demo_frm/testdata/golden/bin \
    --device 0
```

> `--device 0` = 逻辑卡号（相对 `ASCEND_RT_VISIBLE_DEVICES=6`，逻辑 0 = 物理卡 6）。

**期望输出**（判定只看每行的 `PASS`/`FAIL` 与最终“全部通过”，**不要拿具体浮点数做对照标准**；以下数值为 2026-12-15 实测记录，见附录 A）：

```
[ModelLoader] 加载成功: .../dlrm_aoti_npu.pt2
[ModelLoader] device=npu:0 call_spec 条数=2
[WarmUp] B=1 forward OK, elapsed=~190 ms, max|diff|=2.98e-08 PASS
[Verify] B1   B=1   max|diff|=2.980e-08 (阈值 1.0e-04) PASS
[Verify] B32  B=32  max|diff|=1.192e-07 (阈值 1.0e-04) PASS
[Verify] B128 B=128 max|diff|=1.192e-07 (阈值 1.0e-04) PASS
总体结果: 全部通过 ✓
[VerifyMetric] n=100000 accuracy=0.75879 (ref 0.75879) auc=0.76740 (ref 0.76740) max|pred-ref|=3.576e-07 PASS
端到端结果  : 全部通过 ✓
```

**返回码**：`echo $?` → 0 全部通过；1 有失败；2 参数错误。

### 步骤 7：（可选）命令行参数

| 参数 | 说明 | 默认 |
|---|---|---|
| `--model <path>` | NPU 版 .pt2 | /workspace/RecSDK/benchmark/models/dlrm_meta/dlrm/dlrm_aoti_npu.pt2 |
| `--golden-bin-dir <dir>` | golden 二进制目录 | testdata/golden/bin |
| `--device <id>` | 逻辑卡号 | 0 |
| `--threshold <f>` | 精度阈值 | 1e-4 |
| `--batches <B1,B32,B128>` | 对拍档位 | B1,B32,B128 |
| `--metric-dir <dir>` | 端到端指标目录 | testdata/golden/metric |
| `--metric-batch <n>` | 端到端分批大小 | 1024 |
| `--no-verify-metric` | 跳过端到端指标验证 | — |
| `--no-warmup` | 跳过 warm_up | — |
| `--no-verify` | 只推理不比对（跳过对拍与报告） | — |
| `-h` | 帮助 | — |

---

## 3. DT 用例

```bash
cd /workspace/FrmBranch/RecSDK
inference/framework/demo_frm/build/test_dlrm_infer \
    /workspace/RecSDK/benchmark/models/dlrm_meta/dlrm/dlrm_aoti_npu.pt2 \
    inference/framework/demo_frm/testdata/golden/bin 0
# 期望: TC-01~09 全部 [PASS]，用例失败数: 0，返回码 0
# 或 ctest
```

| 用例 | 内容 |
|---|---|
| TC-01 | 加载 NPU 版 .pt2 |
| TC-02 | 非法路径抛异常 |
| TC-03 | warm_up（B=1 golden 自检，diff<1e-4） |
| TC-04~06 | B1/B32/B128 golden 对拍（diff<1e-4） |
| TC-07 | 非法输入抛 invalid_argument |
| TC-08 | 全量回归 |
| TC-09 | 端到端指标（10 万条）：accuracy/AUC/max\|pred-ref\| 对拍 |

---

## 4. 环境确认结论（2026-12-15 已完成，实测通过）

C++ 侧 AOTI NPU 接口已在容器内确认并最终化，关键结论：

| 项 | 结论 |
|---|---|
| 加载器头文件 | `torch/csrc/inductor/aoti_package/model_package_loader.h` 随 torch 2.10 wheel 提供 ✅；构造函数 `(path, model_name, run_single_threaded, num_runners, device_index)` |
| NPU runner | torch_npu 的 `AOTIModelContainerRunnerNpu` **符号未导出**；需自定义公有转发子类（暴露 protected 基类构造）注册进 `getAOTIModelRunnerRegistry()["npu"]`（已在 `model_loader.cpp` 实现） |
| 设备注册 | 必须 `c10::register_privateuse1_backend("npu")`，否则 `c10::Device("npu:0")` 解析失败（已在 `model_loader.cpp` 实现） |
| Python 依赖 | 依赖链 `libtorch_npu.so → libtorch_python.so`（362 个 Python C-API 符号）：需链接 libpython3.11 且 **`--no-as-needed`**（否则被链接器丢弃）；**不初始化解释器会崩**——服务/测试 main 必须 `Py_Initialize(); PyEval_SaveThread();`（仅解释器引导，不运行 Python 代码） |
| 编译工具链 | gcc-toolset-12（12.3.1）+ CMake ✅ |

确认命令参考：

```bash
TP=/opt/buildtools/torch_v1_pt2.10.0/lib/python3.11/site-packages
nm -D $TP/torch/lib/libtorch_cpu.so | c++filt | grep AOTIModelPackageLoader | head
nm -D $TP/torch_npu/lib/libtorch_npu.so | c++filt | grep "AOTIModelContainerRunnerNpu"   # 空=未导出
grep -n "register_privateuse1_backend" $TP/torch/include/c10/core/DeviceType.h
```

---

## 5. 精度标准

- 三档（B1/B32/B128）输出与 `golden.npz` 参考 `max|diff| < 1e-4`；
- **端到端（10 万条）**：accuracy/AUC 与参考对齐（阈值 1e-3）+ `max|pred-ref| < 1e-4`；
- 实测（2026-12-15）：三档 diff ≤ 1.2e-7；端到端 accuracy 0.75879 / AUC 0.76740（与参考完全一致），max|pred-ref|=3.6e-07；DT TC-01~09 全过。

---

## 6. 常见问题

| 现象 | 处理 |
|---|---|
| `npu-smi` 显示 6/7 被占用 | 换空闲卡，同步改 `ASCEND_RT_VISIBLE_DEVICES` |
| 报 `libhccl.so` / `libascendcl` 找不到 | 没 `source /usr/local/Ascend/cann/set_env.sh` |
| 报 `undefined symbol: PyExc_ValueError` | 用了旧二进制：重新编译（步骤 4）；CMake 已配 `--no-as-needed` 链接 libpython |
| 运行即 core dump（无输出） | 二进制旧版未含 `Py_Initialize` 引导：重新编译（步骤 4） |
| `Unsupported device key found: npu` | 二进制旧版未注册 NPU runner：重新编译（步骤 4） |
| 精度 FAIL | 检查 golden/bin 与模型是否配套（B1/B32/B128 由同一 ckpt 生成） |
| 想用别的卡跑 | `ASCEND_RT_VISIBLE_DEVICES=4` + `--device 0` |

---

## 附录 A：实测记录（2026-12-15）

> 环境：`frm_test` 容器（recsdk:26.2.0-cann9.2.1-950），物理卡 6；
> 依赖 2.1GB 模型包与另一仓生成的 golden（golden 不入库）。
> **以下数值仅供参考，不作为判定标准**——判定只看 PASS/FAIL 与 `--threshold`。

```
[WarmUp]  B=1 forward OK, elapsed=~190 ms, max|diff|=2.98e-08 PASS
[Verify]  B1   B=1   max|diff|=2.980e-08 (阈值 1.0e-04) PASS
[Verify]  B32  B=32  max|diff|=1.192e-07 (阈值 1.0e-04) PASS
[Verify]  B128 B=128 max|diff|=1.192e-07 (阈值 1.0e-04) PASS
[VerifyMetric] n=100000 accuracy=0.75879 (ref 0.75879) auc=0.76740 (ref 0.76740) max|pred-ref|=3.576e-07 PASS
```
