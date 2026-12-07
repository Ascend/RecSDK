# RecSDK 仓内 Agent Skills

本目录存放 RecSDK 代码仓专用的 agent 上下文，目录形态参考 ops-rec 的 `.agent/` 约定：

```text
.agent/
├── README.md
└── skills/<skill_name>/
    ├── SKILL.md      # 必需；frontmatter 含 name、description
    ├── references/   # 按需加载的细节文档（渐进式披露）
    └── scripts/      # 可执行脚本，仅依赖 Python 3.10+ 标准库
```

约定：

- `description` 同时写清"做什么"和"何时触发"，避免误触发或漏触发。
- `SKILL.md` 只写流程与判据；长表格、模板、命令清单放 `references/`。
- 脚本以自身路径定位仓库根与兄弟 skill，不依赖当前工作目录。
- `scripts/` 下的可执行脚本按源码管理，需带版权头；Markdown 不参与版权扫描。
- 本目录随仓库分发，不依赖各工具的全局配置；不要放置与 RecSDK 无关的通用 skill。

## 当前 Skills

| Skill | 用途 | 触发场景 |
| --- | --- | --- |
| [recsdk-copyright-audit](skills/recsdk-copyright-audit/SKILL.md) | 取 PR 变更文件并扫描版权头、上游版权顺序与 layout upstream 登记，输出结构化问题清单与整改建议；涵盖新增文件的来源判定、写头与 pre-commit 校验 | 用户给出 PR/分支/commit/文件列表做版权检视；新增或从外部拷贝源码文件首次提交前 |

仓库差异（layout 路径、模块 upstream 映射、扫描范围）由仓库根目录的 `.copyright-skill.yaml` 覆盖；文件不存在时使用 skill 内置的 RecSDK 默认值。

## 加载方式

- 识别 Agent Skills 规范的工具：把仓库根作为工作目录，即可发现 `.agent/skills/*/SKILL.md`。
- 只识别 `.trae/skills` 等全局目录的工具：建立软链或复制单个 skill，例如

  ```bash
  ln -s "$(pwd)/.agent/skills/recsdk-copyright-audit" ~/.trae/skills/recsdk-copyright-audit
  ```

## 维护清单

| 触发变化 | 必须同步 |
| --- | --- |
| 新增或重命名 skill | 本 README 的 Skills 表；`.gitcode/opensource-repo-layout.yaml` 中 `.agent/skills/<name>/scripts/` 的 `source` 登记 |
| 版权模板、模块 upstream 映射变化 | `recsdk-copyright-audit` 的 `SKILL.md` 与 `references/`；必要时新增 `.copyright-skill.yaml` |
| 目录规范调整 | 本 README；`.gitcode/opensource-repo-layout.yaml` 中 `./.agent/` 的类型声明 |
