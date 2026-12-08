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
"""Copyright compliance scanner for Ascend-style repositories.

Checks git-tracked source files against the repository copyright policy:

1. Pure-Huawei code must carry the Huawei Apache-2.0 header.
2. Upstream-derived code must keep the upstream copyright (and license terms)
   first, add the Huawei copyright below it, and (when the repository uses an
   layout file) be registered with ``type: upstream``.
3. Layout types build/docs/third_party/license/notice/readme/contributing are
   out of scope, matching the layout-driven exclusion used by the repository.

Repository-specific settings (layout path, module -> upstream mapping, scanned
extensions, excluded layout types) are read from ``.copyright-skill.yaml`` at
the repository root, or from ``--config``. Without a config file the built-in
RecSDK defaults are used, so the scanner keeps working out of the box.

Exit code: 0 when no errors, 1 when errors are found.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from collections import Counter, OrderedDict
from pathlib import Path

GIT = shutil.which("git") or "git"

try:
    import yaml
except ImportError:  # pragma: no cover - environment guard
    sys.exit("PyYAML is required. Install it with: python3 -m pip install pyyaml")

CODE_EXTS = {".py", ".pyi", ".h", ".hpp", ".cpp", ".cc", ".c", ".sh", ".cmake"}
SPECIAL_NAMES = {"CMakeLists.txt"}
# Layout 规范：只有 source（以及显式登记为 upstream 的文件）计入版权扫描；
# test/docs/third_party/build/scripts/examples/packaging 等类型按最长前缀优先排除。
EXCLUDED_LAYOUT_TYPES = {
    "test",
    "docs",
    "third_party",
    "build",
    "scripts",
    "examples",
    "packaging",
    "license",
    "notice",
    "readme",
    "contributing",
}
HEADER_SCAN_LINES = 60

MODULE_UPSTREAMS = OrderedDict(
    [
        ("cust_op", ["https://github.com/pytorch/FBGEMM/tree/v1.5.0/fbgemm_gpu"]),
        ("inference", ["https://github.com/NVIDIA/recsys-examples"]),
        ("training/torch_rec_v1", ["https://github.com/meta-pytorch/torchrec/tree/release/v1.2.0"]),
        (
            "training/torch_rec_v2",
            [
                "https://github.com/meta-pytorch/torchrec/tree/release/v1.2.0",
                "https://github.com/NVIDIA/recsys-examples",
            ],
        ),
    ]
)

CONFIG_NAMES = (".copyright-skill.yaml", ".copyright-skill.yml", ".copyright-skill.json")
DEFAULT_CONFIG = {
    # 相对仓库根的 layout 路径。仓库不使用 layout 时置空或让文件不存在，
    # 脚本自动退化为“只校验版权头”模式。
    "layout": ".gitcode/opensource-repo-layout.yaml",
    # 仓库没有 layout 机制时设为 false，跳过 upstream 登记的正反向校验。
    "require_upstream_registration": True,
    "code_exts": sorted(CODE_EXTS),
    "special_names": sorted(SPECIAL_NAMES),
    "excluded_layout_types": sorted(EXCLUDED_LAYOUT_TYPES),
    # 模块归属深度：默认取第一段目录；training/xxx 这类两级模块单独声明。
    "module_depth_by_prefix": {"training": 2},
    "module_upstreams": {key: list(value) for key, value in MODULE_UPSTREAMS.items()},
    "empty_init_exempt": True,
    "header_scan_lines": HEADER_SCAN_LINES,
}

# 只把“版权声明”样式的行当作版权行：copyright 后紧跟 (c)/©/年份，或 SPDX 版权标识。
# 避免把 docstring、路径（如 check_copyright.py）、说明文字误判为版权声明。
COPYRIGHT_LINE = re.compile(r"copyright\s*(?:\(c\)|©|\d{4})|spdx-filecopyrighttext", re.I)
HUAWEI = re.compile(r"huawei", re.I)
APACHE = re.compile(r"Apache License,\s*Version 2\.0|SPDX-License-Identifier:\s*Apache-2\.0", re.I)
BSD = re.compile(r"BSD-style license|BSD-3-Clause|Redistribution and use in source and binary forms", re.I)
MIT = re.compile(r"\bMIT License\b", re.I)
PLACEHOLDER_COPYRIGHT = re.compile(r"Copyright \[yyyy\]", re.I)
CANONICAL_HUAWEI_LINE = re.compile(r"Copyright\s+\d{4}(?:-\d{4})?\s+Huawei Technologies Co\., Ltd\.?(?:\s*\*/)?\s*$")

ERROR_VERDICTS = {
    "MISSING_HEADER",
    "HUAWEI_NOTICE_ONLY",
    "HUAWEI_LINE_NONCANONICAL",
    "HUAWEI_WITH_UPSTREAM_LICENSE",
    "MIXED_COPYRIGHT",
    "OTHER_LICENSE",
    "UPSTREAM_MISSING_HUAWEI",
    "UPSTREAM_NOT_REGISTERED",
    "UPSTREAM_ORDER",
    "LICENSE_TEXT_MISSING",
    "REGISTERED_BUT_PURE_HUAWEI",
    "YAML_DANGLING",
    "YAML_DUPLICATE",
}
WARN_VERDICTS = {"NO_UPSTREAM_MAPPING"}

VERDICT_TEXT = {
    "MISSING_HEADER": "缺少版权声明",
    "HUAWEI_NOTICE_ONLY": "仅有 Huawei All rights reserved，缺少 Apache-2.0 许可正文",
    "HUAWEI_LINE_NONCANONICAL": "纯华为文件的 Huawei 版权行不是 Copyright <年份> Huawei Technologies Co., Ltd",
    "HUAWEI_WITH_UPSTREAM_LICENSE": "保留的是上游 BSD/MIT 许可，但缺少上游版权且未登记 upstream",
    "MIXED_COPYRIGHT": "混合版权头：存在多个不同版权主体，必须先确认上游仓库与版本",
    "OTHER_LICENSE": "存在非 Huawei 版权，但缺少 Huawei 版权且未登记 upstream",
    "UPSTREAM_MISSING_HUAWEI": "已有上游版权，但缺少 Huawei 版权",
    "UPSTREAM_NOT_REGISTERED": "上游版权与 Huawei 版权并存，但未在 layout 中登记 upstream",
    "UPSTREAM_ORDER": "Huawei 版权位于上游版权之上，应把上游版权放在前面",
    "LICENSE_TEXT_MISSING": "版权行齐全，但未识别到 Apache/BSD/MIT 许可正文",
    "REGISTERED_BUT_PURE_HUAWEI": "layout 登记为 upstream，但文件只含 Huawei 版权",
    "YAML_DANGLING": "layout 登记的 upstream 文件不存在",
    "YAML_DUPLICATE": "layout 中重复登记同一路径",
    "NO_UPSTREAM_MAPPING": "所属模块没有配置 upstream 仓映射",
    "OK_HUAWEI": "纯 Huawei Apache-2.0 头；是否派生仍需与上游代码比对",
    "OK_UPSTREAM": "上游版权在上、Huawei 版权在下，且已登记 upstream；仍需代码比对确认",
}


def norm(path: str) -> str:
    path = path.strip()
    while path.startswith("./"):
        path = path[2:]
    return "./" + path.lstrip("/")


def strip_dot_slash(path: str) -> str:
    path = path.replace("\\", "/").strip()
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def load_config(repo: Path, explicit: str) -> dict:
    """Load repo settings, falling back to the built-in RecSDK defaults."""
    config = {
        key: (dict(value) if isinstance(value, dict) else list(value) if isinstance(value, list) else value)
        for key, value in DEFAULT_CONFIG.items()
    }
    config_path = Path(explicit).resolve() if explicit else None
    if config_path is None:
        for name in CONFIG_NAMES:
            if (repo / name).is_file():
                config_path = repo / name
                break
    if config_path is not None:
        if not config_path.is_file():
            sys.exit(f"配置文件不存在：{config_path}")
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        for key, value in data.items():
            if key not in config:
                continue
            # 映射类配置按增量合并，仓库只需写差异项。
            if key in ("module_upstreams", "module_depth_by_prefix") and isinstance(value, dict):
                merged = dict(config[key])
                merged.update(value)
                config[key] = merged
            else:
                config[key] = value
    config["code_exts"] = {str(ext).lower() for ext in config["code_exts"]}
    config["special_names"] = {str(name) for name in config["special_names"]}
    config["excluded_layout_types"] = {str(t) for t in config["excluded_layout_types"]}
    config["module_upstreams"] = OrderedDict(config["module_upstreams"])
    return config


def module_of(rel_path: str, config: dict) -> str:
    parts = strip_dot_slash(rel_path).split("/")
    depth = int(config["module_depth_by_prefix"].get(parts[0], 1))
    return "/".join(parts[:depth])


def load_layout(layout_path: Path) -> tuple[list, dict, dict]:
    data = yaml.safe_load(layout_path.read_text(encoding="utf-8")) or {}
    directories = []
    for item in data.get("directories") or []:
        if item and item.get("path") and item.get("type"):
            directories.append((norm(str(item["path"])).rstrip("/"), str(item["type"])))
    files = {}
    for item in data.get("files") or []:
        if item and item.get("path") and item.get("type"):
            files[norm(str(item["path"]))] = str(item["type"])
    # Longest prefix first so nested declarations win.
    directories.sort(key=lambda pair: len(pair[0]), reverse=True)
    return directories, files, data


def layout_type_of(rel_path: str, directories: list, files: dict) -> str:
    path = norm(rel_path)
    if path in files:
        return files[path]
    for directory, dtype in directories:
        if path == directory or path.startswith(directory + "/"):
            return dtype
    return ""


def tracked_code_files(repo: Path, only: list[str] | None, config: dict) -> list[str]:
    if only is not None:
        candidates = [p for p in only if not Path(p).is_absolute()]
    else:
        out = subprocess.run(
            [GIT, "-C", str(repo), "ls-files", "-z"],
            check=True,
            capture_output=True,
        ).stdout
        candidates = [p for p in out.decode("utf-8").split("\0") if p]
    result = []
    for path in candidates:
        name = Path(path).name
        if Path(path).suffix.lower() not in config["code_exts"] and name not in config["special_names"]:
            continue
        if (repo / path).is_file():
            result.append(path)
    return result


def changed_files(repo: Path, base: str) -> list[str]:
    out = subprocess.run(
        [GIT, "-C", str(repo), "diff", "--name-only", "--diff-filter=ACMR", "-z", base, "--"],
        check=True,
        capture_output=True,
    ).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def copyright_holder(line: str) -> str:
    """Extract a comparable copyright holder name (year/license noise removed)."""
    text = line.strip().lstrip("/*#!- ").strip()
    text = re.sub(r"(?i)spdx-filecopyrighttext:?", "", text)
    text = re.sub(r"(?i)copyright", "", text)
    text = text.replace("©", " ")
    text = re.sub(r"\(c\)", " ", text, flags=re.I)
    text = re.sub(r"\b\d{4}(?:-\d{4})?\b", " ", text)
    text = re.sub(r"(?i)all rights reserved\.?", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" .,-*/")
    return text.lower()


def scan_header(repo: Path, rel_path: str, scan_lines: int = HEADER_SCAN_LINES) -> dict:
    text = (repo / rel_path).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()[:scan_lines]
    huawei_idx = third_idx = None
    huawei_line = third_line = ""
    holders: list[str] = []
    for idx, line in enumerate(lines):
        if not COPYRIGHT_LINE.search(line) or PLACEHOLDER_COPYRIGHT.search(line):
            continue
        if HUAWEI.search(line):
            if huawei_idx is None:
                huawei_idx, huawei_line = idx, line.strip()
        else:
            if third_idx is None:
                third_idx, third_line = idx, line.strip()
            holder = copyright_holder(line)
            if holder and holder not in holders:
                holders.append(holder)
    header = "\n".join(lines)
    return {
        "huawei_idx": huawei_idx,
        "third_idx": third_idx,
        "huawei_line": huawei_line,
        "third_line": third_line,
        "holders": holders,
        "mixed": len(holders) > 1,
        "apache": bool(APACHE.search(header)),
        "bsd": bool(BSD.search(header)),
        "mit": bool(MIT.search(header)),
    }


def is_canonical_huawei_line(line: str) -> bool:
    text = line.strip().lstrip("/*#!- ").strip()
    if "(c)" in text.lower() or "all rights reserved" in text.lower():
        return False
    return bool(CANONICAL_HUAWEI_LINE.search(text))


def classify(sig: dict, registered: bool, require_registration: bool = True) -> tuple[str, list[str]]:
    huawei_idx, third_idx = sig["huawei_idx"], sig["third_idx"]
    if huawei_idx is None and third_idx is None:
        return "MISSING_HEADER", []
    if sig.get("mixed"):
        return "MIXED_COPYRIGHT", [
            "头部存在多个不同版权主体，禁止按现有头部推断来源；"
            "必须先向用户确认上游仓库 URL 与版本/commit，完成代码比对后再整改"
        ]
    if huawei_idx is None:
        return ("UPSTREAM_MISSING_HUAWEI" if registered else "OTHER_LICENSE"), []
    if third_idx is None:
        if sig["apache"]:
            if registered:
                return "REGISTERED_BUT_PURE_HUAWEI", ["若派生自上游需补上游版权，否则删除该 upstream 登记"]
            if not is_canonical_huawei_line(sig["huawei_line"]):
                return "HUAWEI_LINE_NONCANONICAL", [
                    "改为 Copyright <年份> Huawei Technologies Co., Ltd，不带 (c) 和 All rights reserved."
                ]
            return "OK_HUAWEI", []
        if sig["bsd"] or sig["mit"]:
            return "HUAWEI_WITH_UPSTREAM_LICENSE", ["补上游版权并登记 upstream，或移除上游许可正文改用 Apache-2.0"]
        return "HUAWEI_NOTICE_ONLY", ["补充 Apache-2.0 许可正文"]
    problems = []
    if require_registration and not registered:
        problems.append("需在 layout 中登记为 upstream")
    if third_idx > huawei_idx:
        problems.append("上游版权应位于 Huawei 版权之上")
    if not (sig["apache"] or sig["bsd"] or sig["mit"]):
        problems.append("缺少与上游一致的许可正文")
    if not problems:
        return "OK_UPSTREAM", []
    if require_registration and not registered:
        return "UPSTREAM_NOT_REGISTERED", problems[1:]
    if third_idx > huawei_idx:
        return "UPSTREAM_ORDER", problems[1:]
    return "LICENSE_TEXT_MISSING", []


def evidence_of(sig: dict) -> str:
    if sig.get("huawei_line") and sig.get("third_line"):
        return f"Huawei: {sig['huawei_line']} | 上游: {sig['third_line']}"
    for key in ("third_line", "huawei_line"):
        if sig.get(key):
            return sig[key]
    return ""


def build_report(repo: Path, layout_path: Path | None, paths: list[str] | None, base: str | None, config: dict) -> dict:
    if layout_path is not None and layout_path.is_file():
        directories, files, _ = load_layout(layout_path)
    else:
        directories, files = [], {}
    registered = OrderedDict((p, t) for p, t in files.items() if t == "upstream")
    require_registration = bool(config["require_upstream_registration"]) and layout_path is not None

    targets = changed_files(repo, base) if base else paths
    scan_list = tracked_code_files(repo, targets, config)

    issues = []
    skipped_non_source = 0
    skipped_empty_init = 0
    for rel_path in scan_list:
        dtype = layout_type_of(rel_path, directories, files)
        if dtype in config["excluded_layout_types"]:
            skipped_non_source += 1
            continue
        rel_path = strip_dot_slash(rel_path)
        # Repo convention: empty __init__.py files may stay 0-byte.
        if (
            config["empty_init_exempt"]
            and Path(rel_path).name == "__init__.py"
            and (repo / rel_path).stat().st_size == 0
        ):
            skipped_empty_init += 1
            continue
        rel_norm = norm(rel_path)
        is_registered = rel_norm in registered
        sig = scan_header(repo, rel_path, int(config["header_scan_lines"]))
        # Without a layout/registration requirement, an upstream header is
        # self-contained: do not report "not registered".
        verdict, hints = classify(sig, is_registered, require_registration)
        if verdict.startswith("OK_"):
            continue
        issues.append(
            {
                "path": rel_path,
                "module": module_of(rel_path, config),
                "verdict": verdict,
                "message": VERDICT_TEXT.get(verdict, verdict),
                "evidence": evidence_of(sig),
                "hints": hints,
                "severity": "error",
            }
        )

    # Reverse check: every registered upstream path must exist and be mapped.
    if require_registration:
        for path in registered:
            disk_path = repo / strip_dot_slash(path)
            if not disk_path.is_file():
                issues.append(
                    {
                        "path": strip_dot_slash(path),
                        "module": module_of(path, config),
                        "verdict": "YAML_DANGLING",
                        "message": VERDICT_TEXT["YAML_DANGLING"],
                        "evidence": "",
                        "hints": ["从 layout 删除该条目，或恢复对应源文件"],
                        "severity": "error",
                    }
                )
            elif module_of(path, config) not in config["module_upstreams"]:
                issues.append(
                    {
                        "path": strip_dot_slash(path),
                        "module": module_of(path, config),
                        "verdict": "NO_UPSTREAM_MAPPING",
                        "message": VERDICT_TEXT["NO_UPSTREAM_MAPPING"],
                        "evidence": "",
                        "hints": ["确认该模块的 upstream 仓并补充到 .copyright-skill.yaml 的 module_upstreams"],
                        "severity": "warning",
                    }
                )

        raw = layout_path.read_text(encoding="utf-8")
        seen = Counter(re.findall(r"^\s*- path:\s*(\S+)\s*$", raw, re.M))
        for path, count in seen.items():
            if count > 1 and norm(path) in registered:
                issues.append(
                    {
                        "path": strip_dot_slash(path),
                        "module": module_of(path, config),
                        "verdict": "YAML_DUPLICATE",
                        "message": VERDICT_TEXT["YAML_DUPLICATE"],
                        "evidence": f"出现 {count} 次",
                        "hints": ["删除重复条目，只保留一条"],
                        "severity": "error",
                    }
                )

    issues.sort(key=lambda item: (item["severity"] != "error", item["verdict"], item["path"]))
    counts = Counter(item["verdict"] for item in issues)
    return {
        "repo": str(repo),
        "layout": str(layout_path) if layout_path else "",
        "registration_required": require_registration,
        "scanned_files": len(scan_list) - skipped_non_source - skipped_empty_init,
        "skipped_non_source_files": skipped_non_source,
        "skipped_empty_init_files": skipped_empty_init,
        "registered_upstream_files": len(registered),
        "error_count": sum(1 for item in issues if item["severity"] == "error"),
        "warning_count": sum(1 for item in issues if item["severity"] == "warning"),
        "counts": dict(counts),
        "module_upstreams": config["module_upstreams"],
        "issues": issues,
    }


def render_markdown(report: dict) -> str:
    layout_line = f"`{report['layout']}`" if report.get("layout") else "未配置（仅校验版权头）"
    lines = [
        "# Copyright 规范扫描报告",
        "",
        f"- 仓库：`{report['repo']}`",
        f"- Layout：{layout_line}",
        f"- 扫描源码文件：{report['scanned_files']}（按 layout 跳过非源码 {report['skipped_non_source_files']}，跳过空 __init__.py {report['skipped_empty_init_files']}）",
        f"- layout 登记 upstream：{report['registered_upstream_files']}",
        f"- 错误：{report['error_count']}，警告：{report['warning_count']}",
        "",
        "## 汇总",
        "",
        "| 判定 | 数量 |",
        "|---|---|",
    ]
    for verdict, count in sorted(report["counts"].items()):
        lines.append(f"| {verdict} | {count} |")
    if not report["counts"]:
        lines.append("| 无问题 | 0 |")
    lines += ["", "## 明细", ""]
    current = None
    for item in report["issues"]:
        if item["verdict"] != current:
            current = item["verdict"]
            lines += [f"### {current}", "", f"{VERDICT_TEXT.get(current, current)}", ""]
        detail = f"- `{item['path']}`"
        if item.get("module"):
            detail += f"（{item['module']}）"
        if item.get("evidence"):
            detail += f" — `{item['evidence']}`"
        if item.get("hints"):
            detail += "；建议：" + "；".join(item["hints"])
        lines.append(detail)
    return "\n".join(lines).rstrip() + "\n"


def find_repo_root(start: Path) -> Path:
    for candidate in [start, *start.parents]:
        if (candidate / ".git").exists() or (candidate / CONFIG_NAMES[0]).is_file():
            return candidate
    for candidate in [start, *start.parents]:
        if (candidate / ".gitcode/opensource-repo-layout.yaml").is_file():
            return candidate
    return start


def main() -> int:
    parser = argparse.ArgumentParser(description="Copyright compliance scanner")
    parser.add_argument("--repo", default="", help="仓库根目录，默认从当前目录向上查找")
    parser.add_argument(
        "--layout", default="", help="layout yaml 路径，默认取配置或 .gitcode/opensource-repo-layout.yaml"
    )
    parser.add_argument("--config", default="", help="配置文件路径，默认 <repo>/.copyright-skill.yaml")
    parser.add_argument("--paths", nargs="*", help="只检查指定文件（相对仓库根目录）")
    parser.add_argument("--changed", default="", help="只检查相对该 git ref 的变更文件，例如 origin/develop")
    parser.add_argument("--md", default="", help="输出 Markdown 报告路径")
    parser.add_argument("--json", default="", help="输出 JSON 结果路径")
    args = parser.parse_args()

    repo = Path(args.repo).resolve() if args.repo else find_repo_root(Path.cwd())
    config = load_config(repo, args.config)

    layout: Path | None = None
    if args.layout:
        layout = Path(args.layout).resolve()
        if not layout.is_file():
            sys.exit(f"layout 文件不存在：{layout}")
    elif config.get("layout"):
        candidate = repo / str(config["layout"])
        if candidate.is_file():
            layout = candidate
        else:
            print(
                f"提示：未找到 layout（{candidate}），仅校验版权头，跳过 upstream 登记校验。"
                " 如需登记校验，请用 --layout 或 .copyright-skill.yaml 指定路径。",
                file=sys.stderr,
            )
            config["require_upstream_registration"] = False

    report = build_report(repo, layout, args.paths, args.changed or None, config)
    markdown = render_markdown(report)

    if args.md:
        Path(args.md).write_text(markdown, encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not args.md and not args.json:
        print(markdown)
    else:
        print(f"scanned={report['scanned_files']} errors={report['error_count']} warnings={report['warning_count']}")
        if args.md:
            print(f"markdown: {args.md}")

    return 1 if report["error_count"] else 0


if __name__ == "__main__":
    sys.exit(main())
