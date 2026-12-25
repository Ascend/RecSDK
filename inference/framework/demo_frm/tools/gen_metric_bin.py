#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_metric_bin.py — 生成端到端指标（10 万条）的二进制数据，供 C++ 服务端到端对拍

用法（宿主机/容器均可，numpy 即可）:
    python3 gen_metric_bin.py \
        --raw   ../../dataset/dlrm_meta/train.txt \
        --npz   ../../golden/golden.npz \
        --dict-dir ../../models/dlrm_meta/dlrm/input \
        --out   ../testdata/golden/metric

产物（行优先小端）:
    testdata/golden/metric/
    ├── manifest.json              # n、参考 accuracy/AUC、阈值、文件清单
    ├── dense_x.bin    float32 [n,13]
    ├── indices.bin    int64  [26,n]
    ├── offsets.bin    int64  [26,n]
    ├── label.bin      int64  [n]
    └── pred_ref.bin   float32 [n]     # golden 参考输出（torch 模型算出）

说明:
    - 样本与 golden.npz 的 metric_* 同源（train.txt 第 40000000 行起 100000 条）；
    - label/pred_ref 直接取自 golden.npz，保证参考一致；
    - 数据一致性校验用显式 sys.exit 而非 assert（assert 在 python -O 下被剥离）；
    - 词典未命中（词表漂移/分片错误）累计计数，超过阈值即报错退出。
"""

import argparse
import json
import os
import sys

import numpy as np

DENSE_N = 13
CAT_N = 26


def h2i(v: str) -> int:
    x = int(v, 16)
    return x - 2**32 if x >= 2**31 else x


def read_rows(path: str, start: int, n: int):
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < start:
                continue
            if len(rows) >= n:
                break
            rows.append(line.rstrip("\n").split("\t"))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="train.txt")
    ap.add_argument("--npz", required=True, help="golden/golden.npz（取 metric_label/pred）")
    ap.add_argument("--dict-dir", required=True, help="train_fea_dict_*.npz 所在目录")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--metric-start", type=int, default=40000000)
    ap.add_argument("--metric-samples", type=int, default=100000)
    ap.add_argument("--threshold-acc", type=float, default=1e-3)
    ap.add_argument("--threshold-auc", type=float, default=1e-3)
    ap.add_argument("--max-miss-rate", type=float, default=0.001, help="词典未命中率超过该阈值时报错退出（默认 0.1%）")
    args = ap.parse_args()

    print(f"读取 {args.metric_samples} 行（第 {args.metric_start} 行起）...")
    rows = read_rows(args.raw, args.metric_start, args.metric_samples)
    if len(rows) != args.metric_samples:
        sys.exit(f"错误: 只读到 {len(rows)} 行（期望 {args.metric_samples}）")

    dicts = []
    for c in range(CAT_N):
        p = os.path.join(args.dict_dir, f"train_fea_dict_{c}.npz")
        if not os.path.isfile(p):
            sys.exit(f"错误: 未找到特征字典 {p}")
        u = np.load(p)["unique"]
        dicts.append({int(v): i for i, v in enumerate(u)})

    print("编码...")
    n = len(rows)
    dense = np.zeros((n, DENSE_N), dtype=np.float32)
    for r in range(n):
        for j in range(DENSE_N):
            v = rows[r][1 + j]
            dense[r, j] = max(float(v), 0.0) if v != "" else 0.0
    ind = np.zeros((CAT_N, n), dtype=np.int64)
    misses = 0
    for c in range(CAT_N):
        m = dicts[c]
        for r in range(n):
            v = rows[r][14 + c]
            if v == "":
                ind[c, r] = 0
                continue
            key = h2i(v)
            if key in m:
                ind[c, r] = m[key]
            else:
                misses += 1
                ind[c, r] = 0
    offs = np.stack([np.arange(n, dtype=np.int64)] * CAT_N)
    labels = np.array([int(r[0]) for r in rows], dtype=np.int64)

    g = np.load(args.npz)
    if len(g["metric_label"]) != n:
        sys.exit(f"错误: golden metric_label 数量不一致（{len(g['metric_label'])} != {n}）")
    if not np.array_equal(labels, g["metric_label"]):
        sys.exit("错误: 行号/标签与 golden 不一致，请检查 --metric-start")
    pred_ref = np.asarray(g["metric_pred"], dtype=np.float32).reshape(-1)
    if pred_ref.size != n:
        sys.exit(f"错误: golden metric_pred 数量不一致（{pred_ref.size} != {n}）")
    ref_acc = float(g["metric_accuracy"][0])
    ref_auc = float(g["metric_auc"][0])

    total = n * CAT_N
    miss_rate = misses / total
    print(f"词典未命中: {misses}/{total} ({miss_rate:.4%})")
    if miss_rate > args.max_miss_rate:
        sys.exit(f"错误: 词典未命中率 {miss_rate:.4%} 超过阈值 {args.max_miss_rate:.4%}，请检查 --raw / --dict-dir")
    print(f"参考: accuracy={ref_acc:.5f} auc={ref_auc:.5f} (n={n})")

    os.makedirs(args.out, exist_ok=True)
    files = {}
    for name, arr in [
        ("dense_x", dense),
        ("indices", ind),
        ("offsets", offs),
        ("label", labels),
        ("pred_ref", pred_ref),
    ]:
        arr = np.ascontiguousarray(arr)
        if arr.dtype.byteorder == ">":
            arr = arr.byteswap().view(arr.dtype.newbyteorder("<"))
        p = os.path.join(args.out, f"{name}.bin")
        arr.tofile(p)
        files[name] = {"path": os.path.basename(p), "shape": list(arr.shape), "dtype": str(arr.dtype)}
        print(f"  {name}.bin {list(arr.shape)} {arr.dtype}")

    manifest = {
        "n": n,
        "batch": 1024,
        "ref_accuracy": ref_acc,
        "ref_auc": ref_auc,
        "threshold_acc": args.threshold_acc,
        "threshold_auc": args.threshold_auc,
        "threshold_pred": 1e-4,
        "files": files,
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("完成:", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
