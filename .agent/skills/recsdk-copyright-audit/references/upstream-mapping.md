# 模块 upstream 映射与溯源方法

## 1. 映射表

下表是 RecSDK 的默认映射（脚本内置默认值）。实际生效的映射以仓库根目录 `.copyright-skill.yaml` 的 `module_upstreams` 为准；其它仓库只改配置，不改脚本。

| 模块 | upstream | 上游许可 | 典型版权行 |
|---|---|---|---|
| `cust_op/` | https://github.com/pytorch/FBGEMM/tree/v1.5.0/fbgemm_gpu | BSD-style | `Copyright (c) Meta Platforms, Inc. and affiliates.` |
| `inference/` | https://github.com/NVIDIA/recsys-examples | Apache-2.0 | `SPDX-FileCopyrightText: Copyright (c) NVIDIA CORPORATION & AFFILIATES` |
| `training/torch_rec_v1/` | https://github.com/meta-pytorch/torchrec/tree/release/v1.2.0 | BSD-style | `Copyright (c) Meta Platforms, Inc. and affiliates.` |
| `training/torch_rec_v2/` | https://github.com/meta-pytorch/torchrec/tree/release/v1.2.0 和 https://github.com/NVIDIA/recsys-examples | BSD-style / Apache-2.0 | 两个上游任一命中即可 |
| `training/tf_rec_v1/`、`training/tf_rec_v2/`、`training/common/` | 无默认 upstream | — | 需按证据单独确认 |

同一文件只登记一条 upstream 记录；`training/torch_rec_v2/` 的文件按实际命中的上游在报告里写明来源，但 layout 字段只有 `type: upstream`。

## 2. 溯源判定（先比对代码，再改版权头）

**顺序不能反**：头部写法只是线索，不能单独用来认定 upstream。必须先用上游仓代码做匹配，确定哪些文件真正派生自开源，再按结论整改版权头。

### 2.1 先建立上游代码基线

按第 1 节 clone 指定版本，固定路径便于反复比对。若文件头部是混合版权头（多个不同版权主体），或所属模块在 `module_upstreams` 中没有映射，必须先向用户询问并要求提供上游仓库 URL 与版本/commit；用户给出前不要猜仓库、不要按头部整改。优先复用本地已有上游镜像，避免 clone 超时拖慢检视：

```bash
mkdir -p /tmp/upstream && cd /tmp/upstream
git clone --depth 1 --branch v1.5.0 https://github.com/pytorch/FBGEMM fbgemm-1.5.0
git clone --depth 1 https://github.com/NVIDIA/recsys-examples recsys-examples
git clone --depth 1 --branch release/v1.2.0 https://github.com/meta-pytorch/torchrec torchrec-1.2.0
```

### 2.2 逐文件做代码级匹配

对每个待判定文件按顺序取证据，命中“强证据”才算 upstream：

| 证据 | 做法 | 强度 |
|---|---|---|
| 同路径同名文件 | 在对应上游子目录找同名文件，`diff` 比对 | 强 |
| 代码块高度一致 | 去注释/空白后比对，仅命名空间、设备适配差异 | 强 |
| 符号命中 | 函数/类/宏/结构体名、字符串常量在上游检索到 | 强（需结合上下文） |
| 注释原句 | 上游特有注释、URL、`@file` 名命中 | 中 |
| 仅上游版权行 | 头部有 Meta/NVIDIA 版权 | 弱，仅作线索 |
| 仅调用公开 API / 通用算法 | — | 不算派生 |

```bash
# 同路径比对（示例：cust_op → fbgemm_gpu）
diff -u /tmp/upstream/fbgemm-1.5.0/fbgemm_gpu/.../foo.cpp cust_op/.../foo.cpp

# 全仓符号检索
grep -rn "UniqueSymbolName" /tmp/upstream/fbgemm-1.5.0/fbgemm_gpu
grep -rn "UniqueSymbolName" /tmp/upstream/torchrec-1.2.0
grep -rn "UniqueSymbolName" /tmp/upstream/recsys-examples

# 本地历史辅助
git log --follow --oneline -- path/to/file
git log -S "UniqueSymbolName" --oneline -- path/to/file
```

`torch_rec_v2` 要同时查 torchrec 与 recsys-examples，按实际命中的仓记录来源。

### 2.3 用代码结论纠正头部

先得到“哪些文件是 upstream”的清单，再改版权：

| 代码比对结论 | 现有头部 | 整改 |
|---|---|---|
| 派生自上游 | 有上游版权 | 保留上游版权与许可正文，下方加 Huawei 行，登记 upstream |
| 派生自上游 | 无上游版权，或用了别的版权头 | 从上游文件逐字复制版权与许可正文，加 Huawei 行，登记 upstream |
| 非派生 | 有上游或第三方版权头 | 删除错误版权头，改为纯华为 Apache-2.0，不登记 upstream |
| 非派生 | 纯华为头 | 只按纯华为规则校验 |

只调用上游公开 API、复现通用算法思路的，不算引用开源片段，按纯华为文件处理，不要登记 upstream。

## 3. layout 登记规则

文件：`.gitcode/opensource-repo-layout.yaml`，只登记到 `files:` 段。

```yaml
files:
  # ---------- 上游派生 ----------
  - path: ./cust_op/framework/torch_plugin/torch_library/split_embedding_codegen_forward_unweighted/backward_constant.h
    type: upstream
```

要求：

- `path` 以 `./` 开头，相对仓库根目录，逐文件精确路径，禁止通配符、目录或绝对路径。
- 只在第 2 节代码比对确认派生自上游后才登记；仅头部有上游版权但代码匹配不上的，先按第 2 节复核，确认非派生则删除该版权头，不要登记。
- 按模块分组的既有顺序追加，不要打乱现有条目或改缩进。
- 同一路径只能出现一次。
- 目录级 `type: upstream` 不使用；整目录上游代码放到 `third_party/` 并声明 `type: third_party`。

## 4. 与扫描脚本的关系

```bash
SKILL_DIR=<本 skill 所在目录>

# 全仓
python3 "$SKILL_DIR/scripts/check_copyright.py" --repo <仓库根目录> --md copyright-report.md

# 只查改动文件
python3 "$SKILL_DIR/scripts/check_copyright.py" --repo <仓库根目录> --changed origin/develop

# 只查指定文件
python3 "$SKILL_DIR/scripts/check_copyright.py" --repo <仓库根目录> --paths cust_op/xxx.cpp inference/yyy.py

# 使用非默认配置文件（例如适配其它仓库）
python3 "$SKILL_DIR/scripts/check_copyright.py" --repo <仓库根目录> --config .copyright-skill.yaml
```

模块映射来自配置的 `module_upstreams`；模块归属深度由 `module_depth_by_prefix` 决定（默认取第一段目录，`training/xxx` 取两段）。仓库不使用 layout 时，脚本自动退化为只校验版权头，不做登记校验。

脚本同时做双向校验：

- 文件里有上游版权 + Huawei 版权 → 必须在 layout 登记（`UPSTREAM_NOT_REGISTERED`）；
- layout 登记了 upstream → 文件必须存在且头部有上游版权（`YAML_DANGLING` / `REGISTERED_BUT_PURE_HUAWEI`）。

扫描通过只代表头部与登记自洽，不能证明 upstream 判定正确。新增或整改文件必须先按第 2 节完成上游代码比对，再让头部、layout 与比对结论三者一致。
