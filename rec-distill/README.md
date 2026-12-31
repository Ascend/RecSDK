# rec-distill

## 1. 项目简介

`rec-distill` 是一个面向推荐系统的知识蒸馏基础框架。当前示例以 MovieLens ML-1M 数据集和 HSTU 模型为基础，完成从数据处理、教师训练、教师信号生成到学生训练与统一评测的完整流程。

框架提供 CPU、CUDA GPU 和昇腾 NPU 后端，并通过 YAML recipe 集中管理数据集、模型、训练、信号、后端和评测配置。示例流程包含三个参与统一评测的模型：

- **T**：训练完成后冻结的 HSTU 教师模型。
- **S0**：仅使用真实标签目标训练的学生基线。
- **SKD**：使用 `label_ce + listwise_kl` 进行知识蒸馏的学生模型；与 S0 共享学生初始化和一致的训练预算。

一键式流程按以下六个阶段顺序执行，也可通过 `--start-from` 从指定阶段继续：

| 阶段 | 说明 |
| --- | --- |
| `data` | 解析 ML-1M，完成时间切分、严格历史构建、物品池与固定候选生成，并提交基础数据产物。 |
| `teacher` | 训练 HSTU 教师，选择最佳检查点并冻结教师模型。 |
| `train-candidates` | 使用冻结教师评分，生成与教师版本及检查点绑定的固定训练候选。 |
| `signals` | 生成 FP32 logits 教师信号，以 Parquet 格式存储并提交。 |
| `students` | 创建共享学生初始化，分别训练并导出 S0 与 SKD。 |
| `evaluation` | 在相同固定测试候选上统一评测 T、S0、SKD，计算 Recall 和 NDCG 等指标。 |

示例配置为 `recipes/ml1m_hstu_npu.yaml`，默认使用 NPU 后端。主要运行结果写入 `run.output_dir` 指定的目录，包括运行时配置、教师与学生产物、教师信号以及评测摘要。

## 2. 项目目录结构

以下仅列出主要目录和文件：

    rec-distill/
    ├── src/rec_distill/          # 框架源码
    │   ├── cli.py                # 一键式命令行入口与六阶段流程编排
    │   ├── cli_support/          # 配置装配、阶段实现和已有产物复用
    │   ├── core/                 # 配置解析、校验、注册表、哈希与公共类型
    │   ├── data/                 # 数据解析、时间切分、历史、物品池、候选及产物提交
    │   ├── models/               # HSTU 适配器、DataLoader 与内置上游模型源码
    │   ├── backends/             # CPU、GPU、NPU 后端及后端工厂
    │   ├── signals/              # 教师信号生成、样本对齐、schema 与 Parquet 存储
    │   ├── objectives/           # label_ce、label_bce、listwise_kl 及目标工厂
    │   ├── runtime/              # 教师/学生训练、检查点、冻结模型、导出与恢复
    │   └── evaluation/           # 固定候选排序指标、模型比较与评测报告
    ├── recipes/                  # 可执行流程的 YAML 配置
    │   └── ml1m_hstu_npu.yaml    # ML-1M + HSTU + NPU 示例
    ├── tests/                    # 按功能模块组织的 pytest 测试
    ├── runs/                     # 示例原始数据及运行产物目录
    └── pyproject.toml            # 当前仅包含 coverage 排除配置

各模块通过明确的数据和模型产物衔接。配置中的相对 `_path`、`_dir` 路径以 recipe 文件所在目录为基准解析，因此示例中的 `../runs/...` 最终指向项目根目录下的 `runs` 目录。

## 3. 运行示例

### 3.1 前置条件

1. 准备 ML-1M 数据。默认 recipe 从 `runs/ml-1m/ratings.dat` 读取原始数据，也可通过 `--raw-path` 显式指定 `ratings.dat` 文件或包含该文件的目录。
2. 按 `recipes/ml1m_hstu_npu.yaml` 检查设备序号、模型、训练和数据路径配置。
3. 当前项目采用 `src` 布局，且尚未声明完整的打包与依赖元数据；从源码运行时需要将 `src` 加入 `PYTHONPATH`。

### 3.2 `cli.py` 参数

| 参数 | 是否必需 | 默认值或取值 | 说明 |
| --- | --- | --- | --- |
| `--recipe` | 否 | `recipes/ml1m_hstu_npu.yaml` | 指定 YAML recipe；相对路径以进程当前工作目录为基准。 |
| `--raw-path` | 否 | 使用 recipe 的 `dataset.raw_path` | 指定 ML-1M 的 `ratings.dat` 文件或包含该文件的目录；建议使用绝对路径。 |
| `--device-index` | 否 | 使用 recipe 的 `backend.device_index` | 覆盖后端设备序号。 |
| `--compute-dtype` | 否 | 使用 recipe 的 `backend.compute_dtype` | 可选 `float32`、`float16`、`bfloat16`；必须与模型精度配置一致。 |
| `--start-from` | 否 | `data` | 可选 `data`、`teacher`、`train-candidates`、`signals`、`students`、`evaluation`，从指定阶段继续执行到统一评测。 |
| `--signal-commit-id` | 条件必需 | 无 | 从 `students` 或 `evaluation` 开始时必须提供 64 位小写 SHA256；用于其他起点时会被拒绝。 |
| `-h`、`--help` | 否 | 无 | 显示命令行帮助并退出。 |

### 3.3 一键式运行

在 `rec-distill` 项目根目录执行以下命令。 Linux Bash 示例：

    export PYTHONPATH="$PWD/src:$PYTHONPATH"
    python -m rec_distill.cli --recipe recipes/ml1m_hstu_npu.yaml --start-from data

`--recipe` 和 `--start-from data` 均为当前默认值，因此设置好 `PYTHONPATH` 后，也可直接运行：

    python -m rec_distill.cli

该命令会实际启动完整的数据处理与训练流程，不是 dry-run。

### 3.4 从已有产物继续运行

从 `students` 或 `evaluation` 开始时，必须同时提供已有教师信号的 commit ID，例如：

    python -m rec_distill.cli --start-from evaluation --signal-commit-id "<64位小写SHA256>"

其他起点会复用相应前置阶段的已提交产物。运行完成后，终端会输出运行时配置、流程摘要和评测摘要的路径。

### 3.5 `runs` 产物目录示例

使用默认 recipe 完整运行后，主要产物布局示例如下。

    runs/
    ├── ml-1m/                                  # 数据集原始文件及数据阶段产物
    │   ├── ratings.dat                         # 默认放置的 ML-1M 原始数据
    │   ├── base/
    │   │   ├── events.parquet                  # 统一事件表
    │   │   ├── split_events.parquet            # 全局时间切分后的事件
    │   │   ├── user_sequences.parquet          # 用户严格历史序列
    │   │   ├── event_history_index.parquet     # 事件历史索引
    │   │   ├── full_item_pool.json             # 全量物品池
    │   │   ├── cumulative_item_pools.json      # 累积物品池
    │   │   ├── validation_candidates.parquet   # 固定验证候选
    │   │   ├── test_candidates.parquet         # 固定测试候选
    │   │   └── data_manifest.json              # 基础数据提交清单
    │   └── train_candidates/
    │       ├── train_candidates.parquet        # 教师评分后的固定训练候选
    │       └── data_manifest.json              # 训练候选提交清单
    └── ml1m_hstu_npu/                          # run.output_dir 对应的一次运行目录
        ├── cli_runtime.yaml                    # 完整运行时配置
        ├── student_init.pt                     # S0/SKD 共享的学生初始化
        ├── teacher/
        │   └── teacher_full_train_v1/          # signals.teacher_version 对应目录
        │       ├── last.pt                     # 最后一轮教师检查点
        │       ├── last.pt.json                # 检查点摘要
        │       ├── best.pt                     # 最佳验证损失检查点
        │       ├── best.pt.json
        │       ├── frozen.pt                   # 不可覆盖的冻结教师
        │       └── frozen.pt.json
        ├── signals/
        │   └── commits/
        │       └── <signal-commit-id>/         # 64 位小写 SHA256 信号版本
        │           ├── data.parquet            # 教师 logits 信号
        │           └── manifest.json           # 信号提交与绑定信息
        ├── student_s0/
        │   ├── student.pt                      # S0 学生权重
        │   └── manifest.json                   # S0 导出清单
        ├── student_skd/
        │   ├── student.pt                      # SKD 学生权重
        │   └── manifest.json                   # SKD 导出清单
        ├── evaluation/
        │   ├── T.predictions.parquet           # 教师预测明细
        │   ├── S0.predictions.parquet          # S0 预测明细
        │   ├── SKD.predictions.parquet         # SKD 预测明细
        │   └── evaluation_summary.json         # 三模型统一评测摘要
        └── pipeline_summary.json               # 一键流程汇总

## 4. 环境要求

以下仅为环境组合示例，并非经过本项目验证或锁定的版本；实际版本应根据操作系统、硬件和驱动兼容性选择：

| 类别 | 示例 |
| --- | --- |
| 操作系统 | Linux系统 |
| Python | Python 3.11.0 |
| 通用 Python 依赖 | PyTorch 2.10.0/2.7.1、NumPy、pandas、PyYAML、pyarrow |
| CPU 后端 | PyTorch CPU 环境（FP32） |
| GPU 后端 | 与 PyTorch 版本匹配的 CUDA、驱动及 GPU 版 PyTorch，以及 HSTU 依赖的 FBGEMM GPU 算子 |
| NPU 后端 | 昇腾 NPU、CANN、torch_npu，以及 HSTU 依赖的 fbgemm_ascend 算子 |
| 开发测试 | pytest、pytest-cov                                                            |

注意：

- NPU 相关依赖应与 CANN、PyTorch 和驱动版本配套，不能直接套用上述示例版本。
- 后端初始化失败不会自动降级到 CPU。
- 当前一键式 CLI 要求 `backend.distributed=false`，当前未支持一键多卡训练能力。

### 4.1 NPU 环境运行镜像

- 镜像获取：昇腾镜像仓库 [AscendHub](https://www.hiascend.com/developer/ascendhub)，搜索 `recsdk`。
- 参考镜像：`recsdk:26.2.0-cann9.2.1-950-openeuler22.03-py3.11-pt`，获取方式见 AscendHub 搜索 `recsdk`。

镜像 tag 包含 RecSDK、CANN、芯片、操作系统、Python 和 PyTorch 版本信息；使用前请确认与目标 NPU 硬件及驱动环境兼容。
