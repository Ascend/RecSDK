#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
golden2bin.py — 将 golden.npz 转为 C++ 服务友好的二进制（一次性离线工具）

用法（numpy 环境，宿主机或容器均可）:
    python3 golden2bin.py \
        --npz   golden/golden.npz \
        --out   golden/bin

产物:
    golden/bin/
    ├── manifest.json              # 各档 B、shape、dtype、阈值
    ├── B1_dense_x.bin  B1_offsets.bin  B1_indices.bin  B1_pred.bin
    ├── B32_dense_x.bin B32_offsets.bin B32_indices.bin B32_pred.bin
    └── B128_dense_x.bin B128_offsets.bin B128_indices.bin B128_pred.bin

manifest.json 结构（B 以字符串保存、位于 files 之前，便于 C++ 解析）:
    {"threshold": 0.0001,
     "tags": [{"name": "B1", "B": "1",
               "files": {"dense_x": {"path": "B1_dense_x.bin", "shape": [1,13], "dtype": "float32"},
                          ...}}]}

说明:
    - 落盘前统一转为 C++ 侧约定 dtype（dense_x/pred 为 float32，offsets/indices 为
      int64）并确保小端字节序，避免 C++ ReadBin<float> 按错误 dtype/字节序解释
      （检视意见 P3：产物 dtype/字节序未归一）。
"""

import argparse
import json
import os
import sys

import numpy as np

TAGS = ["B1", "B32", "B128"]
FIELDS = ["dense_x", "offsets", "indices", "pred"]
# C++ 侧约定：dense_x/pred → float32，offsets/indices → int64
FIELD_DTYPE = {"dense_x": np.float32, "offsets": np.int64, "indices": np.int64, "pred": np.float32}


def to_cpp_dtype(arr, dtype):
    """转为约定 dtype + 行连续 + 小端字节序"""
    a = np.ascontiguousarray(arr, dtype=dtype)
    if a.dtype.byteorder == ">":
        a = a.byteswap().view(a.dtype.newbyteorder("<"))
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="golden/golden.npz")
    ap.add_argument("--out", default="golden/bin")
    ap.add_argument("--threshold", type=float, default=1e-4)
    args = ap.parse_args()

    g = np.load(args.npz)
    os.makedirs(args.out, exist_ok=True)

    manifest = {"threshold": args.threshold, "tags": []}
    for tag in TAGS:
        dense = g[f"{tag}_dense_x"]
        info = {"name": tag, "B": str(int(dense.shape[0])), "files": {}}
        for f in FIELDS:
            if f"{tag}_{f}" not in g:
                sys.exit(f"错误: {args.npz} 缺少字段 {tag}_{f}")
            arr = to_cpp_dtype(g[f"{tag}_{f}"], FIELD_DTYPE[f])
            path = os.path.join(args.out, f"{tag}_{f}.bin")
            arr.tofile(path)
            info["files"][f] = {
                "path": os.path.basename(path),
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
            }
        manifest["tags"].append(info)
        print(f"{tag}: B={info['B']} dense_x{dense.shape} -> {tag}_*.bin")

    mpath = os.path.join(args.out, "manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("manifest:", mpath)
    print("完成。C++ 服务 --golden-bin-dir 指向:", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
