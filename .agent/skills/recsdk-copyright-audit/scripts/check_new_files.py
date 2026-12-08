#!/usr/bin/env python3
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""新增源码文件版权检查（仓库无关）。

收集新增文件（相对基线已提交 + 已暂存 + 未跟踪），再调用同目录的
check_copyright.py 逐条判定版权头。

扫描范围默认取仓库根目录的 .copyright-skill.yaml（code_exts / special_names），
没有配置文件时使用内置默认值，因此可直接用于采用同一版权规范的其它仓库。

用法:
    python3 check_new_files.py --repo /path/to/repo [--base origin/develop]
    python3 check_new_files.py --repo /path/to/repo --config .copyright-skill.yaml

退出码与 check_copyright.py 一致：0 无错误，1 存在错误或无可用的审计脚本。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

DEFAULT_CODE_EXTS = {".py", ".pyi", ".h", ".hpp", ".cpp", ".cc", ".c", ".sh", ".cmake"}
DEFAULT_SPECIAL_NAMES = {"CMakeLists.txt"}
CONFIG_NAMES = (".copyright-skill.yaml", ".copyright-skill.yml", ".copyright-skill.json")
AUDIT_SCRIPT = Path(__file__).resolve().parent / "check_copyright.py"


def git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(  # nosec B607 - git 为固定命令名，无用户可控参数
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def load_scope(repo: Path, explicit: str) -> tuple[set[str], set[str], Path | None]:
    """读取扫描范围配置，返回 (扩展名集合, 特殊文件名集合, 配置文件路径)。"""
    code_exts = set(DEFAULT_CODE_EXTS)
    special_names = set(DEFAULT_SPECIAL_NAMES)

    config_path = Path(explicit).resolve() if explicit else None
    if config_path is None:
        config_path = next((repo / name for name in CONFIG_NAMES if (repo / name).is_file()), None)
    if config_path is None:
        return code_exts, special_names, None
    if not config_path.is_file():
        sys.exit(f"配置文件不存在：{config_path}")

    try:
        import yaml
    except ImportError:
        print("提示：PyYAML 不可用，忽略配置文件，使用默认扫描范围。", file=sys.stderr)
        return code_exts, special_names, None

    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if data.get("code_exts"):
        code_exts = {str(ext).lower() for ext in data["code_exts"]}
    if data.get("special_names"):
        special_names = {str(name) for name in data["special_names"]}
    return code_exts, special_names, config_path


def added_files(repo: Path, base: str) -> tuple[set[str], list[str]]:
    """返回新增文件集合与提示信息。"""
    files: set[str] = set()
    notices: list[str] = []

    for label, args in (
        (f"相对 {base} 已提交的新增文件", ("diff", "--name-only", "--diff-filter=A", "-z", f"{base}...HEAD", "--")),
        ("已暂存的新增文件", ("diff", "--name-only", "--diff-filter=A", "--cached", "-z", "--")),
        ("未跟踪文件", ("ls-files", "--others", "--exclude-standard", "-z")),
    ):
        result = git(repo, *args)
        if result.returncode != 0:
            notices.append(f"跳过「{label}」：{result.stderr.strip()}")
            continue
        files.update(line for line in result.stdout.split("\0") if line.strip())

    return files, notices


def is_source(path: str, code_exts: set[str], special_names: set[str]) -> bool:
    name = Path(path).name
    return Path(path).suffix.lower() in code_exts or name in special_names


def main() -> int:
    parser = argparse.ArgumentParser(description="扫描新增源码文件的版权头")
    parser.add_argument("--repo", default=".", help="仓库根目录，默认当前目录")
    parser.add_argument("--base", default="origin/develop", help="对比基线，默认 origin/develop")
    parser.add_argument("--config", default="", help="配置文件路径，默认 <repo>/.copyright-skill.yaml")
    parser.add_argument("--audit-script", default="", help="check_copyright.py 路径，默认同套 skill 内脚本")
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    if not (repo / ".git").exists():
        print(f"错误：{repo} 不是 git 仓库根目录", file=sys.stderr)
        return 1

    audit_script = Path(args.audit_script).resolve() if args.audit_script else AUDIT_SCRIPT
    if not audit_script.is_file():
        print(f"错误：找不到审计脚本 {audit_script}，可用 --audit-script 指定", file=sys.stderr)
        return 1

    if git(repo, "rev-parse", "--verify", "--quiet", args.base).returncode != 0:
        print(f"错误：基线 {args.base} 不存在，请先 fetch 或用 --base 指定", file=sys.stderr)
        return 1

    code_exts, special_names, config_path = load_scope(repo, args.config)
    candidates, notices = added_files(repo, args.base)
    for notice in notices:
        print(f"提示：{notice}", file=sys.stderr)

    files = sorted(p for p in candidates if is_source(p, code_exts, special_names) and (repo / p).is_file())
    if not files:
        print("无新增源码文件，跳过版权检查。")
        return 0

    print(f"新增源码文件 {len(files)} 个：")
    for path in files:
        print(f"  {path}")
    print()

    command = [sys.executable, str(audit_script), "--repo", str(repo), "--paths", *files]
    if config_path is not None:
        command += ["--config", str(config_path)]
    return subprocess.call(command)


if __name__ == "__main__":
    sys.exit(main())
