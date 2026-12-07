---
name: recsdk-copyright-audit
description: 检视 PR/MR 或指定文件的版权头与上游登记是否合规（RecSDK 及采用同一版权规范的仓库）。用户给出 PR 链接、分支、commit 或文件列表时使用；也用于新增文件首次提交前的版权头判定与整改、layout upstream 登记与 Apache-2.0 模板校验。
---

# 版权头合规检视

适用于 RecSDK 及采用同一版权规范的仓库。主场景是**用户给出 PR，检视 PR 涉及文件的版权头是否合规**；仓库已完成存量整改，日常只做增量检视。仓库差异（layout 路径、模块上游映射、扫描范围）通过仓库根目录的 `.copyright-skill.yaml` 配置，脚本本身与仓库无关。

## 硬性规则

1. **纯华为开发**：严格执行 Apache-2.0 官方模板——`Copyright <年份> Huawei Technologies Co., Ltd` + 完整 Apache-2.0 许可正文。`(c)`、`All rights reserved.` 一律不合规（即 `Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.` 出现在纯华为文件里必须改），仓库内大量存在的旧写法不能作为先例，详见 `references/header-templates.md`。
2. **引用/派生开源代码**（是否派生以与上游仓的代码比对为准，不按现有版权头判断）：保留上游版权头原样，把上游版权行复制一行，仅将 `Meta Platforms, Inc. and affiliates.` 替换为 `Huawei Technologies Co., Ltd.`（`Copyright (c)`、`All rights reserved.` 和许可正文保持不变），不新增或替换成 Apache 头；同时把该文件登记到 layout 的 `files:` 中且 `type: upstream`。
3. **模块 upstream 不同，不能混用**。RecSDK 默认映射如下；其它仓库在 `.copyright-skill.yaml` 的 `module_upstreams` 中声明：

   | 模块路径前缀 | upstream 仓 |
   |---|---|
   | `cust_op/` | https://github.com/pytorch/FBGEMM/tree/v1.5.0/fbgemm_gpu |
   | `inference/` | https://github.com/NVIDIA/recsys-examples |
   | `training/torch_rec_v1/` | https://github.com/meta-pytorch/torchrec/tree/release/v1.2.0 |
   | `training/torch_rec_v2/` | https://github.com/meta-pytorch/torchrec/tree/release/v1.2.0 和 https://github.com/NVIDIA/recsys-examples |

   `training/tf_rec_v1/`、`training/tf_rec_v2/`、`training/common/` 没有默认 upstream；只有拿到源码比对证据时才按上游处理。

4. **混合版权头必须先问来源**：头部出现两个及以上不同版权主体（如 Meta + NVIDIA + Huawei），或头部含第三方版权但所属模块没有 upstream 映射时，禁止猜测、禁止按头部直接整改；必须主动用 `AskUserQuestion` 向用户询问并要求提供上游仓库 URL 与版本/commit，拿到仓库并完成代码比对后再判定。脚本判定为 `MIXED_COPYRIGHT` / `NO_UPSTREAM_MAPPING` 时同样必须先问，不得跳过。纯华为头（无第三方版权）不触发询问，直接按模板校验。

## PR 检视流程

1. **取 PR 变更文件**（三选一）：

   - PR diff：`curl -sL "<PR URL>.diff" -o /tmp/pr.diff`，再 `grep '^diff --git' /tmp/pr.diff` 列出文件；`new file mode` 标记新增文件。
   - 本地有 PR 分支或 commit：`git diff --name-only --diff-filter=ACMR <base>...<pr-ref>`（三点基于 merge-base，等价于 PR 实际改动）。
   - 已 checkout PR：`git diff --name-only --diff-filter=ACMR origin/develop...HEAD`。

   同时记录新增文件（`--diff-filter=A`），按下方“新增文件”处理。

2. **机械扫描**：

   ```bash
   SKILL_DIR=<本 skill 所在目录>
   python3 "$SKILL_DIR/scripts/check_copyright.py" \
     --repo <仓库根目录> --paths <PR 文件...> --json /tmp/pr-copyright.json
   ```

   - 也可用 `--changed <base>` 直接扫相对基线的改动；换配置文件用 `--config <path>`。
   - 脚本按 layout 最长前缀优先排除 test/docs/third_party/build/scripts 等非源码类型，并豁免 0 字节 `__init__.py`。
   - **扫描豁免 ≠ 规范豁免**：PR 涉及的被排除目录文件（如 `test/`、`docs/` 下的源码）脚本会跳过，必须人工逐文件检查。
   - 只扫 PR 涉及的文件，不跑全仓。

3. **确认来源**：仅对头部含第三方版权、或现有头与代码不符的文件做上游比对，方法见 `references/upstream-mapping.md` 第 2 节。头部写法只是线索，不能单独作为 upstream 认定依据；遇到混合版权头或模块无 upstream 映射，先向用户询问并要求提供上游仓库 URL 与版本/commit，用户未提供前不要自行猜仓库或按头部整改；优先复用本地已有上游镜像，避免 clone 超时拖慢检视。

4. **逐条判定**：把扫描 verdict 与代码比对结论结合，按下表输出报告（文件 → verdict → 问题 → 整改建议）。用户只说“检视”时只出报告，不改文件；明确要求整改时才动版权头。

   | 判定 | 处理 |
   |---|---|
   | `OK_HUAWEI` / `OK_UPSTREAM` | 仅表示头部自洽；仍以第 3 步代码结论为准 |
   | `MISSING_HEADER` | 先按上游比对确认来源，再补对应版权头 |
   | `MIXED_COPYRIGHT` | **停止整改，先问用户**：要求提供上游仓库 URL 与版本/commit，完成代码比对后再决定保留/删除哪些版权行 |
   | `HUAWEI_NOTICE_ONLY` | 纯华为文件补 Apache-2.0 正文；派生文件补上游版权后转为上游头 |
   | `HUAWEI_LINE_NONCANONICAL` | 纯华为文件的 Huawei 行改为 `Copyright <年份> Huawei Technologies Co., Ltd`，去掉 `(c)` 和 `All rights reserved.` |
   | `HUAWEI_WITH_UPSTREAM_LICENSE` | 头部有 BSD/MIT 正文却无上游版权：派生文件补上游版权并登记，确有自研则改回 Apache-2.0 |
   | `OTHER_LICENSE` | 先代码比对：派生则补上游版权和 Huawei 行并登记；非派生则删除第三方头，改为纯华为 Apache-2.0 |
   | `UPSTREAM_MISSING_HUAWEI` | 代码确认派生后，在现有上游版权下方补 Huawei 版权 |
   | `UPSTREAM_NOT_REGISTERED` | 代码确认派生后，在 layout 登记该文件为 `upstream` |
   | `UPSTREAM_ORDER` | 把上游版权移到 Huawei 版权之上，不要改写上游原文 |
   | `LICENSE_TEXT_MISSING` | 从上游文件复制许可正文，不要自拟 |
   | `REGISTERED_BUT_PURE_HUAWEI` | 确认是否真有上游代码：有则补上游版权，无则删除 layout 登记 |
   | `YAML_DANGLING` / `YAML_DUPLICATE` | 删除失效或重复的 layout 条目 |
   | `NO_UPSTREAM_MAPPING` | 非阻塞告警，但必须向用户询问并要求提供该模块的上游仓库 URL 与版本，确认后补进 `module_upstreams`，不得自行猜测 |

   代码比对与现有头部冲突时以代码为准：

   | 代码结论 | 现有头部 | 整改 |
   |---|---|---|
   | 派生自上游 | 有上游版权 | 保留上游版权与许可，Huawei 行紧随其后，登记 upstream |
   | 派生自上游 | 无上游版权或用了别的头 | 从上游逐字补版权与许可，加 Huawei 行，登记 upstream |
   | 非派生 | 有上游或第三方版权头 | 删除错误版权头，改为纯华为 Apache-2.0，不登记 upstream |
   | 非派生 | 纯华为头 | 只校验纯华为规则 |

5. **复核**：整改后重跑脚本，`error_count` 归零；`git diff` 确认只改了头部，没有改动业务代码。分批整改与已知坑见 `references/remediation-playbook.md`。

## 新增文件

PR 中的新增文件（`new file mode` 或 `--diff-filter=A`）必须先判定来源，再写版权头。

### 1. 列出并扫描

```bash
SKILL_DIR=<本 skill 所在目录>
python3 "$SKILL_DIR/scripts/check_new_files.py" --repo <仓库根目录> [--base origin/develop]
```

脚本收集三类文件后调用 `check_copyright.py` 判定：相对基线已提交的新增文件、已暂存的新增文件、未跟踪文件。`--config` 指定仓库配置；扫描范围取 `code_exts` / `special_names`，layout 中 `build/docs/third_party/license/notice/readme/contributing` 类型不在范围。

### 2. 判定来源

| 来源 | 判定依据 | 版权头 |
|---|---|---|
| 自己编写，或仅复现通用算法/调用公开 API | 与上游无代码级匹配 | 纯华为 |
| 从 FBGEMM、TorchRec、NVIDIA recsys-examples 等上游拷贝或改写 | 同路径 diff、代码块、符号命中 | 上游派生 |
| 从其他华为仓/项目迁移 | 无第三方版权 | 按纯华为（年份用创建年份） |

代码比对方法见 `references/upstream-mapping.md`。**头部写法只是线索，不能单独作为上游依据。**

### 3. 写入版权头

模板见 `references/header-templates.md`，按文件类型（C/C++、Python、Shell/CMake）复制对应模板。

- **纯华为**：`Copyright <创建年份> Huawei Technologies Co., Ltd`，不带 `(c)`，不带 `All rights reserved.`，许可正文用 Apache-2.0。
- **上游派生**：上游版权行原样保留在最上；下一行复制该行，仅把 `Meta Platforms, Inc. and affiliates.` / `NVIDIA CORPORATION & AFFILIATES` 替换为 `Huawei Technologies Co., Ltd.`（年份与上游行一致，`(c)` 和 `All rights reserved.` 不动）；许可正文逐字保留，不要改写成 Apache-2.0。
- Python/Shell 的 shebang、coding 行保持最前，版权头紧随其后。

### 4. 登记 layout（仅上游派生）

在 layout（默认 `.gitcode/opensource-repo-layout.yaml`）的 `files:` 段追加：

```yaml
  - path: ./training/torch_rec_v1/xxx/new_file.py
    type: upstream
```

`path` 以 `./` 开头、逐文件精确路径、无通配符/目录/绝对路径、同一路径只出现一次；按模块分组追加，不改动既有条目。纯华为文件**不要**登记。

### 5. 校验与 pre-commit

```bash
python3 "$SKILL_DIR/scripts/check_copyright.py" --repo <仓库根目录> --paths <新增文件...>
pre-commit run --files <新增文件...>
```

要求 `error_count = 0`；`NO_UPSTREAM_MAPPING` 是提示，不计错误。

### 自检清单

- [ ] 来源已判定：纯华为还是上游派生，有代码比对依据
- [ ] 版权头与来源匹配，年份正确，Huawei 行写法规范
- [ ] 派生文件的 Huawei 行紧跟在上游版权行之后，许可正文未改写
- [ ] 派生文件已在 layout `files:` 登记 `type: upstream`；纯华为文件未登记
- [ ] `check_copyright.py` 对新增文件 error=0
- [ ] pre-commit 通过
- [ ] 只新增头部，未改动业务代码

## 仓库配置

配置文件按以下顺序查找：`--config` 指定路径 → 仓库根 `.copyright-skill.yaml` / `.yml` / `.json` → 内置 RecSDK 默认值。脚本不需要改代码即可适配新仓库。

| 键 | 默认 | 作用 |
|---|---|---|
| `layout` | `.gitcode/opensource-repo-layout.yaml` | layout 路径；文件不存在时自动退化为“仅校验版权头”，跳过登记校验 |
| `require_upstream_registration` | `true` | 是否做 upstream 登记的正反向校验；无 layout 机制的仓库设为 `false` |
| `code_exts` | `.py .pyi .h .hpp .cpp .cc .c .sh .cmake` | 扫描扩展名 |
| `special_names` | `CMakeLists.txt` | 无扩展名但需扫描的文件 |
| `excluded_layout_types` | `test docs third_party build scripts examples packaging license notice readme contributing` | layout 中这些类型不参与扫描 |
| `module_depth_by_prefix` | `{"training": 2}` | 模块归属取几段路径；`training/xxx` 这类两级模块需单独声明 |
| `module_upstreams` | RecSDK 四个模块 | 模块前缀 → 上游仓列表 |
| `empty_init_exempt` | `true` | 0 字节 `__init__.py` 豁免 |
| `header_scan_lines` | `60` | 头部扫描行数 |

示例（新仓库适配）：

```yaml
layout: .gitcode/opensource-repo-layout.yaml
require_upstream_registration: true
code_exts: [.py, .cpp, .h, .sh, .cmake]
special_names: [CMakeLists.txt]
excluded_layout_types: [test, docs, third_party, build, scripts, examples, packaging]
module_depth_by_prefix:
  training: 2
  serving: 2
module_upstreams:
  cust_op: [https://github.com/pytorch/FBGEMM/tree/v1.5.0/fbgemm_gpu]
  training/torch_rec_v1: [https://github.com/meta-pytorch/torchrec/tree/release/v1.2.0]
```

仓库没有 layout 机制时，把 `layout` 设为空字符串（`layout: ""`），并建议同时设 `require_upstream_registration: false`，脚本只校验版权头。`module_upstreams` 与 `module_depth_by_prefix` 按增量合并，仓库配置只需写差异项。

## 判定要点

- **Huawei 行写法**：把上游版权行复制一行，仅将 `Meta Platforms, Inc. and affiliates.` / `NVIDIA CORPORATION & AFFILIATES` 替换为 `Huawei Technologies Co., Ltd.`，得到 `Copyright (c) Huawei Technologies Co., Ltd.`；`Copyright (c)`、`All rights reserved.` 不变，也不要写成 `Huawei Platforms, Inc. and affiliates.` 之类变体。
- **顺序**：Meta/NVIDIA 版权行在上，Huawei 版权行紧随其后；Huawei 行写在 Meta 行之上或许可正文之后都不合规。
- **不改上游原文**：上游版权行、许可正文、SPDX 标识逐字保留；只按上述方式插入 Huawei 版权行，不要把 BSD 头改成 Apache-2.0。
- **纯华为文件的 Huawei 行**：必须逐字使用 Apache-2.0 官方模板，只写 `Copyright 2025 Huawei Technologies Co., Ltd`（年份按创建/改动年份），不带 `(c)`、不带 `All rights reserved.`；`Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.` 只属于派生文件复制上游行后的写法，出现在纯华为文件里即为漏改。仓库内既有同类写法不构成豁免，一律按不合规处理。
- **扫描豁免 ≠ 规范豁免**：layout 把 `test/`、`docs/`、`examples/` 等排除，只表示不参与 CI 门禁；当用户点名检视某个 PR 或文件时，仍逐文件按本规范校验，不能以“目录被排除/脚本跳过”为由判定合规。
- **混合版权头**：头部出现多个不同版权主体时，先确认上游仓库再判定；不要默认“有第三方版权就是派生”，也不要为了统一格式删除未知版权行。
- **纯华为文件不要登记 upstream**；`third_party/` 与 `docs/`、`build/` 不在扫描范围。
- **Python/Shell** 保留 shebang 与 coding 行在最前，版权头紧随其后。
- 头部模板见 `references/header-templates.md`；模块映射与溯源命令见 `references/upstream-mapping.md`。

## 长期维护 SOP

1. **规范变更先落地到配置/脚本**：新增或调整规则时改 `scripts/check_copyright.py`，仓库差异改 `.copyright-skill.yaml`，再同步本 SKILL.md 与 references，避免文档与脚本分叉。
2. **基线存档**：每轮全仓扫描前把 JSON/Markdown 报告按日期存档；整改后对比 `counts`，确认目标判定清零且没有新增其它判定。
3. **增量门禁**：日常 PR 用 `--changed <base>` 或 `--paths` 只扫改动文件；新增文件用 `scripts/check_new_files.py`。不要把全仓扫描放进每次提交。
4. **新增模块**：在 `module_upstreams` 增加模块前缀与上游仓，在 `module_depth_by_prefix` 声明多级模块深度；没有上游的模块不配映射，脚本会报 `NO_UPSTREAM_MAPPING` 警告提醒确认。
5. **定期全仓扫描**：配置或上游版本变更、季度巡检时全量跑一遍，防止历史文件回退或新目录漏配。
6. **脚本自合规**：脚本随仓库分发时，脚本自身也要有合规的 Huawei Apache-2.0 头（本 skill 两个脚本已带头，可作为示例）。

## 扩展到其他仓库

1. 复制整个 `.agent/skills/recsdk-copyright-audit/` 目录到目标仓库的 `.agent/skills/` 下；脚本与 references 用相对路径组织，无需改动。
2. 在目标仓库根目录创建 `.copyright-skill.yaml`，至少填写 `layout`（无 layout 则留空并关闭登记校验）、`code_exts` / `special_names` 和 `module_upstreams`。
3. 先用 `--changed <base>` 或 `--paths` 小范围试跑，核对 verdict 分布是否符合该仓库实际，再全仓扫描。
4. 按模块分批整改并复核，把该仓库的模块映射沉淀进它自己的 `.copyright-skill.yaml`（随仓库提交），不要改脚本默认值。
5. 目标仓库若沿用其它许可风格（如整体 Apache-2.0、无 upstream 概念），只需调整配置与判定处置表，不改扫描主流程。

## 不要做

- 不要为了“统一格式”批量改写上游版权或许可正文。
- 不要仅凭现有版权头认定 upstream 或直接按头部整改；先完成上游代码比对。
- 不要识别到混合版权头或模块无 upstream 映射时自行推断上游；必须先向用户询问并取得仓库 URL 与版本/commit。
- 不要因为文件被 layout 排除或脚本跳过，就放过不合规的纯华为版权头。
- 不要给没有上游代码证据的文件登记 upstream，也不要用目录级登记代替逐文件登记。
- 不要用脚本的 `OK_*` 结论替代对新增派生文件的源码溯源。
- 不要拿仓内旧文件的头部当模板（旧写法可能不合规）。
- 不要修改业务代码、构建脚本或非头部内容。
