# 基于 RecSDK TorchRec-V1 的 DLRM-DCNv2 多级缓存训练与性能优化

## 任务名称

[【版本众测】基于RecSDK TorchRec-V1多级缓存模式开发并优化推荐模型DCNv2](https://gitcode.com/Ascend/RecSDK/issues/1250)

## IDE 环境

| 项目 | 配置 |
| --- | --- |
| 算力环境 | HiDevLab `DevEnv_286859` |
| 设备 | Ascend 910B4，1 NPU，HBM 32 GB（`npu-smi` 25.5.2） |
| OS / 架构 | Ubuntu 22.04.5 LTS / aarch64，192 CPU，容器内存上限 32 GB |
| Driver / CANN | 25.5.2 / 9.2.2 |
| Python / PyTorch | 3.11.9 / 2.7.1+cpu |
| torch_npu | 2.7.1.post4 |
| Rec SDK Torch | 26.2.0（torchrec 1.2.0+npu、hybrid_torchrec 1.2.0、torchrec_embcache 1.2.0） |
| 算子包 | fbgemm_gpu-cpu 1.2.0、fbgemm_ascend 1.2.0、rec_cust_ops 2.7.1 |
| Tensordict | 0.12.4 |
| 数据 | 官方 `generate_data.py` 生成的 Criteo 1TB 格式随机数据（24 days，约 71 GB，mmap 读取） |

单卡环境适配说明：

- `WORLD_SIZE=1`、`ASCEND_RT_VISIBLE_DEVICES=0`、`GLOBAL_BATCH_SIZE=8192`，本地 batch 与官方 2 卡默认配置（全局 batch 16384）的本地 batch 8192 对齐；
- `MAX_FEATURE_NUM=40000000` 使 `FEATURE_NUM=5000000`，与随机数据集生成脚本的大表特征范围一致；
- 启动前导出 `SOC_VERSION=Ascend910B` 与 `ASCEND_CUSTOM_OPP_PATH`（由 `rec_cust_ops`/`fbgemm_ascend` 的 A2 vendor 目录生成），否则 CANN 9.2.2 下自定义算子会报 `The tiling function does not exist`；
- 因环境仅 1 张 910B4，采用单卡验证（官方性能对比表为 8 卡场景，本报告聚焦单卡多级缓存模式的吞吐优化与 profiling 分析）。

## 操作文档

[DLRM（DCNv2）TorchRec-V1 样例](https://gitcode.com/Ascend/RecSDK/blob/develop_examples_and_tools/torch_rec_v1_examples/dlrm/README.md)

按照样例说明应用 `dlrm_npu.patch`，并将 `MODES` 设为 `embcache` 使用多级缓存模式运行 DLRM-DCNv2。模型包含 26 张稀疏表，`embedding_dim=128`，DCN 3 层，`dcn_low_rank_dim=512`，优化器为 Adagrad，`learning_rate=0.005`；稀疏表多级缓存 HBM 容量 `EMBCACHE_SIZE_ON_DEVICE_MEM=17179869184`（16 GB，默认值）。

## 多级缓存模式训练结果

运行配置：`MODES=embcache`、`WORLD_SIZE=1`、`ASCEND_RT_VISIBLE_DEVICES=0`、`GLOBAL_BATCH_SIZE=8192`、`LIMIT_TRAIN_BATCHES=10`、`LIMIT_TEST_BATCHES=1`、`EMBCACHE_SIZE_ON_DEVICE_MEM=16GB`。模型完成训练、测试和 AUROC 计算，最终输出 `Job finished: SUCCEEDED`。

优化前后原始运行输出截图（分别来自 `bench_baseline1.log` 与 `bench_optimized1.log` 的实际运行日志，统计口径相同：`WORLD_SIZE=1`、`GLOBAL_BATCH_SIZE=8192`、`LIMIT_TRAIN_BATCHES=10`、`LIMIT_TEST_BATCHES=1`、`EMBCACHE_SIZE_ON_DEVICE_MEM=16GB`）：

![基线配置原始训练输出（默认哈希表，16GB 缓存）](dcnv2_embcache_train_baseline.png)

![优化配置原始训练输出（FastHashMap + 内存池调优，16GB 缓存）](dcnv2_embcache_train_optimized.png)

随机数据的 AUROC 仅用于确认训练与评估链路完整（多次运行约 0.49~0.51），不代表生产数据精度。

## 性能优化与公平对比

基线采用官方快速验证默认多级缓存运行配置；优化方案保持模型、数据、单卡拓扑、优化器、学习率、全局 batch、数据加载方式与 HBM 缓存大小不变，仅启用并调优多级缓存 Host 侧哈希表与内存池参数：

| 配置项 | 基线 | 优化 |
| --- | --- | --- |
| `ENABLE_FAST_HASHMAP` | 未设置（`std::unordered_map` 单线程路径） | `true`（FastHashMap + `at::parallel_for` 多线程） |
| `FAST_HASHMAP_RESERVE_BUCKET_NUM` | 默认 2097152 | 262144 |
| `EMB_MEMORY_POOL_SIZE` | 默认 102400 | 200000 |
| `EMB_MEMORY_POOL_THREAD_NUM` | 默认 4 | 16 |
| `OMP_NUM_THREADS` | 12（默认） | 12（不变） |
| `EMBCACHE_SIZE_ON_DEVICE_MEM` | 16 GB | 16 GB（不变） |
| `GLOBAL_BATCH_SIZE` | 8192 | 8192（不变） |
| 训练 / 测试 batch 限制 | `LIMIT_TRAIN_BATCHES=10` / `LIMIT_TEST_BATCHES=1` | 同左 |

说明：

1. 默认 `FAST_HASHMAP_RESERVE_BUCKET_NUM=2097152` 在 26 张表 × 5 个子 map 下会预分配约 16.6 GiB（17.8 GB）桶内存，叠加内存池与 Host 表后超出本环境 32 GB 容器内存上限并触发 OOM；调小为 `262144` 后桶内存约 2.2 GiB（26 表 × 5 子 map × 277261 桶 × 64 B），可在 32 GB 限制内稳定运行。
2. 默认哈希表路径为单线程 `std::unordered_map`，且 HBM 缓存未命中的新 key 在 Host 侧逐行执行 embedding 初始化；优化路径启用 FastHashMap 并用内存池预初始化 + 异步补充线程，将 Host 侧查找/初始化并行化，避免池耗尽阻塞。

两轮独立运行的训练平均速度（`Train avg speed`，训练 10 个 batch）：

| 配置 | run1 (its/s) | run2 (its/s) | 平均值 (its/s) | 平均吞吐 (samples/s) |
| --- | ---: | ---: | ---: | ---: |
| 基线 | 0.0913 | 0.0908 | 0.0911 | 745.9 |
| 优化 | 0.4018 | 0.4089 | 0.4053 | 3320.6 |

```text
吞吐（samples/s）= its/s × GLOBAL_BATCH_SIZE(8192)
吞吐提升 = (3320.6 / 745.9 - 1) × 100% = 345.19%
```

![多级缓存模式吞吐对比](dcnv2_embcache_perf_comparison.png)

两次运行均完成测试与 AUROC 计算并输出 `Job finished: SUCCEEDED`，未见数值异常或 OOM。

## Profiling 数据与瓶颈分析

使用 `torch_npu.profiler` 在训练运行中采集数据：`ENABLE_PROF=1`、`PROF_START=1`、`PROF_STEP=2`，`ProfilerLevel.Level1`、`AiCMetrics.PipeUtilization`，`record_shapes=True`、`profile_memory=True`，输出到 `ASCEND_PROFILER_OUTPUT`。由于单卡多级缓存模式下每步 Host 侧耗时较大，基线与优化配置均采集第 1~2 个 active step（共 2 步）用于对比瓶颈分布。

### 主机 / 设备时延拆分

`step_trace_time.csv` 每步平均值：

| 配置 | Preparing (host, s) | Computing (device, s) | Free (s) |
| --- | ---: | ---: | ---: |
| 基线 | 15.342 | 0.066 | 0.098 |
| 优化 | 2.719 | 0.071 | 0.102 |

Host 侧关键计时器（`operator_details.csv`，`Host Total Duration` 每步平均值）：

| Host 计时器 | 基线 (s/step) | 优化 (s/step) |
| --- | ---: | ---: |
| `## swapin_embs_optims_to_npu ##` | 15.297 | 2.671 |
| `## embedding_lookup_async get in initiate_swap_in ##` | 15.295 | 2.670 |
| `## start_compute_swap_info ##` | 0.099 | 0.100 |
| `## PostInputKJTListAwaitable wait() ##` | 0.099 | 0.100 |
| `## UniqueHashKJTAwaitable wait() ##` | 0.099 | 0.100 |
| `## forward ##` | 0.072 | 0.077 |
| `## backward ##` | 0.016 | 0.022 |
| `## host_embedding_lookup_async ##` | 0.007 | 0.008 |
| `## optimizer ##` | 0.005 | 0.005 |

![Host 侧瓶颈分析](dcnv2_embcache_profiling_bottleneck.png)

基线与优化配置的 `torch_npu.profiler` 原始 CSV 关键输出摘录（`step_trace_time.csv`、`op_statistic.csv`、`operator_details.csv` 与 `memory_record.csv`）如下：

![基线配置 profiling 原始输出](dcnv2_embcache_profiling_baseline_raw.png)

![优化配置 profiling 原始输出](dcnv2_embcache_profiling_optimized_raw.png)

### NPU 算子与显存

NPU device 端 `op_statistic.csv` 总算子时间每步约 81.1 ms（基线），主要算子分布如下（每步平均值）：

| OP Type | 基线 (us/step) | 优化 (us/step) |
| --- | ---: | ---: |
| `RecopsSplitEmbeddingCodegenForwardUnweighted` | 21081.0 | 21145.7 |
| `IndexPutV2` | 18673.1 | 18668.4 |
| `RecopsBackwardCodegenAdagradUnweightedExact` | 11310.3 | 11286.5 |
| `MatMulV2` | 9098.3 | 9107.1 |
| `Add` | 5717.2 | 5721.4 |
| `Mul` | 5365.5 | 5379.9 |
| `MatMulV3` | 4609.9 | 4600.6 |
| 其他算子合计 | 5254.3 | 5243.0 |

Profiler `memory_record.csv` 显示峰值 `Total Reserved` 约 20.1 GB（基线），占 910B4 的 32 GB HBM；运行中 `npu-smi` 观测 HBM 占用约 22.9 GB。

![NPU 算子时间分布](dcnv2_embcache_profiling_npu_ops.png)

### 瓶颈分析与优化原理

1. **瓶颈在 Host 侧多级缓存换入查找/初始化，而非 NPU**：基线每步 NPU 算子总耗时仅约 81 ms，而 Host `Preparing` 约 15.3 s；其中 `embedding_lookup_async get in initiate_swap_in` 占约 15.3 s。默认 `EmbTableUnorderedMap` 使用 `std::unordered_map` + 互斥锁，在 HBM cache miss 时对 ~305k 个 miss key 逐行查找/插入，并逐行执行 `GenTruncatedNormal`（每次构造 `std::random_device`）初始化新 embedding 与 Adagrad 状态，成为绝对瓶颈。
2. **优化路径**：`ENABLE_FAST_HASHMAP=true` 切换到 `EmbTableFastHashMap`（5 个子 map、桶内无锁查找、`at::parallel_for` 并行）；同时 `EmbMemoryPool` 预生产并异步补充 embedding 缓冲区，`EMB_MEMORY_POOL_THREAD_NUM=16`、`EMB_MEMORY_POOL_SIZE=200000` 缓解了默认内存池在单步大 miss 量下耗尽导致的 `Failed to get new address for embedding` 阻塞/失败；在 32 GB 容器内存约束下将 `FAST_HASHMAP_RESERVE_BUCKET_NUM` 从默认 2M 降至 262144，避免 OOM。
3. **优化效果**：Host `embedding_lookup_async get` 与 `Preparing` 大幅下降（见上表），吞吐从 `745.9` samples/s 提升到 `3320.6` samples/s（`+345.19%`）；NPU 算子耗时基本不变，说明收益来自消除 Host 侧串行查找/初始化瓶颈。
4. **其他发现**：`EMBCACHE_SIZE_ON_DEVICE_MEM` 从 16 GB 增大到 24 GB 在基线上对早期步速改善有限（约 4%），说明当前数据集规模下 Host 初始化/换入路径比 HBM 缓存命中率更关键；实测将 `OMP_NUM_THREADS` 增大到 24 反而使首步耗时明显变长（>2 min 未完成首步），最终保持默认 12。

## 总结

1. 在单卡 Ascend 910B4（32 GB HBM、`DevEnv_286859`）上使用 `MODES=embcache` 跑通 DLRM-DCNv2 多级缓存模式训练、测试与 AUROC 全流程，输出 `Job finished: SUCCEEDED`。
2. 通过启用并调优多级缓存 Host 侧 FastHashMap 与内存池参数，在模型、数据、单卡拓扑、优化器、学习率、batch 与 HBM 缓存大小不变的条件下，10 batch 训练平均吞吐提升 `345.19%`（两轮运行结果一致）。
3. Profiling 证明多级缓存模式主要瓶颈位于 Host 侧 embedding cache miss 的串行查找与新 key 初始化（基线约 15.3 s/step），NPU 计算仅约 81 ms/step；优化后 Host 侧耗时显著下降。
4. 32 GB 容器内存下需控制 `FAST_HASHMAP_RESERVE_BUCKET_NUM`、`EMB_MEMORY_POOL_SIZE` 与 `EMB_MEMORY_POOL_THREAD_NUM` 组合，避免桶预分配或内存池耗尽导致的 OOM/阻塞；该优化无需修改模型与产品代码，仅通过运行环境变量即可复现。
