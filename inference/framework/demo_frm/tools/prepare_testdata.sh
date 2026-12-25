#!/usr/bin/env bash
# 生成推理服务测试数据（golden 三档 + 10 万条端到端指标）
#
# 数据来源：benchmark 仓的训练产物（直接引用，不拷贝）
# 输出位置：本仓 testdata/（.gitignore 忽略，不入库）
# 用法：
#   bash tools/prepare_testdata.sh [BENCHMARK_DIR]
#   或 BENCHMARK_DIR=/path/to/benchmark bash tools/prepare_testdata.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_ROOT="$(cd "$HERE/.." && pwd)"

# ============================================================================
# 路径根目录（唯一需要按环境修改的地方）
# 别人 benchmark 仓路径不同，只需改 BENCH_ROOT 这一处，下面全部相对它引用。
# ============================================================================
BENCH_ROOT="${1:-${BENCHMARK_DIR:-/workspace/RecSDK/benchmark}}"

# ---- 输入（相对 BENCH_ROOT）----
GOLDEN_NPZ="$BENCH_ROOT/golden/golden.npz"                  # 黄金基准母本
FEATURE_INPUT_DIR="$BENCH_ROOT/models/dlrm_meta/dlrm/input" # 特征字典/counts 目录
RAW_TRAIN_TXT="$BENCH_ROOT/dataset/dlrm_meta/train.txt"     # 原始训练集（端到端取样本）

# ---- 输出（本仓推理测试数据）----
OUT="$SERVICE_ROOT/testdata/golden"

echo "benchmark 根目录: $BENCH_ROOT"
echo "输出目录        : $OUT"

# ---- 校验输入存在 ----
if [ ! -f "$GOLDEN_NPZ" ]; then
  echo "错误: 未找到 $GOLDEN_NPZ" >&2
  echo "      请先完成 benchmark 的训练/黄金用例生成（gen_golden.py）" >&2
  exit 1
fi
if [ ! -f "$RAW_TRAIN_TXT" ]; then
  echo "错误: 未找到 $RAW_TRAIN_TXT" >&2
  exit 1
fi
if [ ! -d "$FEATURE_INPUT_DIR" ]; then
  echo "错误: 未找到特征字典目录 $FEATURE_INPUT_DIR" >&2
  exit 1
fi
if [ ! -f "$FEATURE_INPUT_DIR/train_fea_count.npz" ]; then
  echo "错误: 未找到 $FEATURE_INPUT_DIR/train_fea_count.npz" >&2
  echo "      请先完成 benchmark 的数据预处理" >&2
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
python3 "$HERE/golden2bin.py" --npz "$GOLDEN_NPZ" --out "$OUT/bin"

echo "==> [2/2] 端到端指标（10 万条）..."
python3 "$HERE/gen_metric_bin.py" \
    --raw "$RAW_TRAIN_TXT" \
    --npz "$GOLDEN_NPZ" \
    --dict-dir "$FEATURE_INPUT_DIR" \
    --out "$OUT/metric"

echo "[OK] 测试数据已生成: $OUT"
