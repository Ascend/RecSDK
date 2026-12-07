# 分批整改与验证经验（RecSDK 2026 版权整改）

本文件记录一轮完整整改的可复用经验：如何分批、如何保证“只改头部”、如何验证，以及复跑测试时的已知环境坑。

## 1. 分批策略

按“模块 + source/test”切分，单个 PR 只覆盖一个模块的一类文件，便于定位回退和分派评审。RecSDK 本轮拆成 6 个 test 批次 + 若干 source 批次：

| 批次 | 范围 |
|---|---|
| `copyright-27-cust-op-aclnn-test`（!3418） | `cust_op` aclnn 算子测试用例 |
| `copyright-28-cust-op-hstu-test`（!3419） | `cust_op` hstu 系列测试用例 |
| `copyright-29-cust-op-other-test`（!3420） | `cust_op` 其余算子与 `training/common` 测试用例 |
| `copyright-30-tf-rec-v1-test`（!3421） | `training/tf_rec_v1` 测试用例 |
| `copyright-31-torch-rec-v1-test`（!3422） | `training/torch_rec_v1` 测试用例 |
| `copyright-32-torch-rec-v2-test`（!3423） | `training/torch_rec_v2`、`tf_rec_v2`、`inference` 测试用例 |

source 目录的整改在更早的批次完成（如 `copyright-21-source-remaining`，!3412）。

拆分原则：

- 一次只动一个模块，派生判定与上游映射不会串味。
- source 与 test 分开，测试用例的失败更容易归因。
- 每个 PR 自包含：头部修改 + layout 登记 + 自检报告，避免跨 PR 依赖。
- 先做 source、再做 test：test 文件常从 source 复制而来，source 定稿后 test 直接套用同一头部。

## 2. 只改头部

整改 PR 的唯一允许改动是文件头部与 layout 登记。收口时逐项确认：

```bash
# 改动规模应与文件数同量级，不应出现大段增删
git diff --stat origin/develop...HEAD

# 抽查 hunk 位置：头部整改的 @@ 行号应集中在文件前 60 行
git diff -U0 origin/develop...HEAD | grep -E '^@@'

# 确认没有误改正文
git diff --word-diff=porcelain origin/develop...HEAD -- <file> | head -50
```

发现正文改动时回退该文件重新整改，不要用“顺便格式化”解释。

## 3. 验证矩阵

| 层级 | 命令 | 通过标准 |
|---|---|---|
| 全仓扫描 | `check_copyright.py --repo <repo> --json report.json` | `error_count = 0`；`NO_UPSTREAM_MAPPING` 等 warning 需逐条确认 |
| 增量扫描 | `check_copyright.py --repo <repo> --changed origin/develop` | 本 PR 引入的 error 为 0 |
| 新增文件 | `check_new_files.py --repo <repo>` | error 为 0 |
| 静态检查 | `pre-commit run --files <files>` | 通过 |
| 模块测试 | 对应模块的 Python/C++ UT | 与本 PR 相关的用例通过；失败需先归因环境/flaky |

判定分布要留档：整改前后各跑一次全仓扫描，对比 `counts`，确认目标判定清零且没有把问题“转移”成其它判定（例如把 `OTHER_LICENSE` 改成 `MISSING_HEADER`）。

## 4. 复跑测试的已知坑

本轮 5 组历史失败复跑后均通过，根因都是环境或 flaky，不是版权头改动导致：

| 现象 | 根因 | 处理 |
|---|---|---|
| `hybrid_st2` 多卡用例失败 | 容器只看到 1 张卡 | `npu-smi info` 确认卡数后再跑多卡用例 |
| `hybrid_st3` 通信用例失败 | gloo 固定 `6000` 端口，对端残留进程占用 | 清理残留进程或换端口重跑 |
| `v2_distributed` 初始化失败 | `23457` 被宿主其它容器（docker-proxy）占用 | 起容器前查端口；必要时换端口 |
| `v2_dynamic_emb_op` 偶发断言失败 | normal 初始化器的均值断言未固定种子 | 固定 seed 或重跑确认 flaky |
| `common_dt` 收集/导入失败 | 环境缺 tensorflow，或 tf1_env 缺 pytest / `npu_bridge_handle` | 按用例选环境；tf1_env 补 `PYTHONPATH` |

容器环境的通用检查：

- host 网络容器先确认端口占用，再启动依赖固定端口的用例。
- 缺共享库时把 CANN 与 torch site-packages 加入 `LD_LIBRARY_PATH`（例如 `liburma.so.0`、`libdynamic_emb_op_npu.so`）。
- 容器内没有 `ip` 命令时，可用 Python `ioctl` 拉起 `lo`，避免依赖网络工具。

复跑结论要写清“用什么环境、跑了哪些用例、结果多少 passed”，不要把环境问题记成代码回归。

## 5. 收口清单

- [ ] 全仓 `check_copyright.py` error=0，warning 已逐条确认
- [ ] 增量扫描本 PR 无新增 error
- [ ] `git diff` 只包含头部与 layout 登记
- [ ] layout 无重复、无悬空条目，派生文件均已登记
- [ ] pre-commit 通过
- [ ] 相关模块 UT 跑过，失败已归因并记录环境
- [ ] 整改前后报告已存档，便于下一轮对比

## 6. 长期维护

- 新模块上线时先补 `.copyright-skill.yaml` 的 `module_upstreams` 与 `module_depth_by_prefix`，再让新文件走 `scripts/check_new_files.py`。
- 上游版本升级（FBGEMM / TorchRec / recsys-examples）时同步更新映射表与已登记文件的版权年份，并用全仓扫描确认没有新增 `LICENSE_TEXT_MISSING`。
- 每季度全仓扫描一次，把 `counts` 与上期报告对比；`OK_*` 只能说明头部自洽，抽样文件仍要按 `upstream-mapping.md` 复核来源。
- 规范或脚本变更时先改配置/脚本、再改文档，并在报告里注明规则版本，避免“脚本已改、文档未改”导致后续误判。
