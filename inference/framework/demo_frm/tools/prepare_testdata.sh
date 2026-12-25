#!/usr/bin/env bash
# 生成推理服务测试数据（golden 三档 + 10 万条端到端指标）
#
# 数据来源：benchmark 仓的训练产物（golden.npz、train.txt、特征字典）
# 用法：
#   bash tools/prepare_testdata.sh [BENCHMARK_DIR]
#   或 BENCHMARK_DIR=/path/to/benchmark bash tools/prepare_testdata.sh
#
# 说明：testdata/ 不入库（.gitignore 已忽略），首次使用前运行本脚本生成。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_ROOT="$(cd "$HERE/.." && pwd)"
BENCH="${1:-${BENCHMARK_DIR:-/workspace/RecSDK/benchmark}}"
OUT="$SERVICE_ROOT/testdata/golden"
DICT_DIR="$BENCH/models/dlrm_meta/dlrm/input"

echo "benchmark 目录: $BENCH"
echo "输出目录     : $OUT"

if [ ! -f "$BENCH/golden/golden.npz" ]; then
  echo "错误: 未找到 $BENCH/golden/golden.npz" >&2
  echo "      请先完成 benchmark 的训练/黄金用例生成（gen_golden.py）" >&2
  exit 1
fi
if [ ! -f "$BENCH/dataset/dlrm_meta/train.txt" ]; then
  echo "错误: 未找到 $BENCH/dataset/dlrm_meta/train.txt" >&2
  exit 1
fi
# 前置目录检查：避免缺特征字典目录时以 Python traceback 收场（检视意见 P3）
if [ ! -d "$DICT_DIR" ]; then
  echo "错误: 未找到特征字典目录 $DICT_DIR" >&2
  exit 1
fi

# 先清空再生成：避免中途失败后留下“新 golden + 旧 metric”的混合产物
rm -rf "$OUT/bin" "$OUT/metric"
mkdir -p "$OUT/bin" "$OUT/metric"

echo "==> [1/2] golden 三档（B1/B32/B128）..."
python3 "$HERE/golden2bin.py" --npz "$BENCH/golden/golden.npz" --out "$OUT/bin"

echo "==> [2/2] 端到端指标（10 万条）..."
python3 "$HERE/gen_metric_bin.py" \
    --raw "$BENCH/dataset/dlrm_meta/train.txt" \
    --npz "$BENCH/golden/golden.npz" \
    --dict-dir "$DICT_DIR" \
    --out "$OUT/metric"

echo "[OK] 测试数据已生成: $OUT"
