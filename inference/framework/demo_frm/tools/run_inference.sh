#!/usr/bin/env bash
# 一键完成 DLRM AOTI NPU 推理全流程：编译构建 → 准备输入数据 → 模型加载/warm_up → golden 对拍 → 端到端指标
#
# 使用前提：已在容器内（已手动进入 frm_test 类容器并激活 torch 2.10 venv 环境）
#
# 用法（在容器内、仓库根目录执行）：
#   bash inference/framework/demo_frm/tools/run_inference.sh
#   bash inference/framework/demo_frm/tools/run_inference.sh --card 6
#   bash inference/framework/demo_frm/tools/run_inference.sh --card 6 --rebuild --prepare-data
#
# 参数（均有默认值）：
#   --card <id>            物理卡号（ASCEND_RT_VISIBLE_DEVICES） 默认 1
#   --device <id>          逻辑卡号（--device 传给服务）          默认 0
#   --model <path>         模型包 .pt2 路径（默认取自 BENCH_ROOT，见下方注释）
#   --golden-bin-dir <dir> golden 三档二进制目录                  默认 inference/framework/demo_frm/testdata/golden/bin
#   --metric-dir <dir>     端到端指标目录                         默认 inference/framework/demo_frm/testdata/golden/metric
#   --threshold <f>        精度阈值                               默认 1e-4
#   --batches <list>       对拍档位                               默认 B1,B32,B128
#   --metric-batch <n>     端到端分批大小                         默认 1024
#   --benchmark-dir <dir>  benchmark 仓根目录（数据准备与模型路径基准）
#   --rebuild              强制重新编译（默认：build 已存在则跳过）
#   --prepare-data         强制重新生成 testdata（默认：已存在则跳过）
#   --no-verify-metric / --no-warmup / --no-verify   透传给服务的开关
#   -h, --help             显示帮助
set -euo pipefail

# ---------------------------------------------------------------------------
# 路径定位（相对脚本所在目录，兼容任意 cwd）
# ---------------------------------------------------------------------------
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_ROOT="$(cd "$HERE/.." && pwd)"
RECSDK_ROOT="$(cd "$SERVICE_ROOT/../../.." && pwd)"   # .../FrmBranch/RecSDK

# ---------------------------------------------------------------------------
# 默认值
# ---------------------------------------------------------------------------
# ============================================================================
# benchmark 仓根目录（唯一需要按环境修改的地方）
# 模型包 / 特征字典 / golden 均相对它引用；也可用 --benchmark-dir 运行时覆盖。
# 本机默认：/workspace/RecSDK/benchmark
# ============================================================================
BENCH_ROOT="/workspace/RecSDK/benchmark"

CARD=1
DEVICE=0
MODEL="$BENCH_ROOT/models/dlrm_meta/dlrm/dlrm_aoti_npu.pt2"   # 默认取自 BENCH_ROOT，--model 可覆盖
GOLDEN_DIR="$SERVICE_ROOT/testdata/golden/bin"
METRIC_DIR="$SERVICE_ROOT/testdata/golden/metric"
THRESHOLD="1e-4"
BATCHES="B1,B32,B128"
METRIC_BATCH="1024"
REBUILD=0
PREPARE_DATA=0
NO_VERIFY=0          # --no-verify：跳过 golden 对拍（不需要 golden 数据）
NO_VERIFY_METRIC=0   # --no-verify-metric：跳过端到端指标（不需要 metric 数据）
EXTRA_ARGS=()

usage() {
  # 动态提取头部连续注释行作为帮助文本（不依赖硬编码行号窗口）
  awk 'NR>1 && /^#/{print substr($0,2); next} NR>1{exit}' "$0"
  exit "${1:-0}"
}

# ---------------------------------------------------------------------------
# 参数解析
# ---------------------------------------------------------------------------
while [ $# -gt 0 ]; do
  case "$1" in
    --card)            CARD="${2:?--card 需要参数}"; shift 2 ;;
    --device)          DEVICE="${2:?--device 需要参数}"; shift 2 ;;
    --model)           MODEL="${2:?--model 需要参数}"; MODEL_SET=1; shift 2 ;;
    --golden-bin-dir)  GOLDEN_DIR="${2:?--golden-bin-dir 需要参数}"; shift 2 ;;
    --metric-dir)      METRIC_DIR="${2:?--metric-dir 需要参数}"; shift 2 ;;
    --threshold)       THRESHOLD="${2:?--threshold 需要参数}"; shift 2 ;;
    --batches)         BATCHES="${2:?--batches 需要参数}"; shift 2 ;;
    --metric-batch)    METRIC_BATCH="${2:?--metric-batch 需要参数}"; shift 2 ;;
    --benchmark-dir)   BENCH_ROOT="${2:?--benchmark-dir 需要参数}"; shift 2 ;;  # 模型默认路径随之联动
    --rebuild)         REBUILD=1; shift ;;
    --prepare-data)    PREPARE_DATA=1; shift ;;
    --no-verify-metric) EXTRA_ARGS+=(--no-verify-metric); NO_VERIFY_METRIC=1; shift ;;
    --no-warmup)       EXTRA_ARGS+=(--no-warmup); shift ;;
    --no-verify)       EXTRA_ARGS+=(--no-verify); NO_VERIFY=1; shift ;;
    -h|--help)         usage ;;
    *) echo "未知参数: $1" >&2; usage 2 ;;  # 参数错误以非 0 退出（-h 仍为 0）
  esac
done

# --benchmark-dir 传入后，未显式指定 --model 时模型路径随之联动
if [ "${MODEL_SET:-0}" != 1 ]; then
  MODEL="$BENCH_ROOT/models/dlrm_meta/dlrm/dlrm_aoti_npu.pt2"
fi

# ---------------------------------------------------------------------------
# 环境：CANN + torch venv
# ---------------------------------------------------------------------------
echo "==> 加载 CANN 环境 + torch venv"
source /usr/local/Ascend/cann/set_env.sh                 # 必须，否则 torch_npu 报 libhccl.so
source /opt/buildtools/torch_v1_pt2.10.0/bin/activate    # torch 2.10 venv
python3 -c "import torch, torch_npu" 2>/dev/null \
  || { echo "[错误] torch_npu 不可用，请确认容器环境（torch 2.10 + torch_npu 2.10.0.post7）" >&2; exit 3; }

# ---------------------------------------------------------------------------
# 步骤 1：编译构建推理服务（build 不存在或 --rebuild 时执行）
# ---------------------------------------------------------------------------
SERVICE_BIN="$SERVICE_ROOT/build/dlrm_infer_service"
if [ "$REBUILD" = 1 ] || [ ! -x "$SERVICE_BIN" ]; then
  echo "==> [1/3] 编译推理服务（CMAKE_BUILD_TYPE=Release）"
  rm -rf "$SERVICE_ROOT/build"
  mkdir -p "$SERVICE_ROOT/build"
  cd "$SERVICE_ROOT/build"
  # 编译器：直接使用容器 PATH 中已有的 gcc/g++（容器默认即 gcc 11.2.0，已验证可编可跑）。
  # 用户若在自己的环境里想换工具链，可自行 export CC/CXX 后再执行本脚本。
  echo "    CC=${CC:-$(command -v gcc)}, CXX=${CXX:-$(command -v g++)}"
  cmake .. -DCMAKE_BUILD_TYPE=Release
  # 并行度固定 -j8：本仓源码量小，8 路足够；nproc 在 384 核机器上高达 384，
  # NFS 挂载下过载并行会触发 "opening dependency file ... No such file" 竞争失败。
  # touch 消除 NFS 时钟偏移（Clock skew）导致的 make 误判。
  find . -type f -exec touch {} + 2>/dev/null || true
  make -j8
  cd "$RECSDK_ROOT"
else
  echo "==> [1/3] 编译已存在，跳过（--rebuild 可强制重编）: $SERVICE_BIN"
fi

# ---------------------------------------------------------------------------
# 步骤 2：准备输入数据（仅对启用的验证项检查；--no-verify/--no-verify-metric
# 跳过对应数据的准备，保证"只推理不比对"的降级路径可用）
# ---------------------------------------------------------------------------
NEED_BIN=1; [ "$NO_VERIFY" = 1 ] && NEED_BIN=0
NEED_METRIC=1; [ "$NO_VERIFY_METRIC" = 1 ] && NEED_METRIC=0
if [ "$PREPARE_DATA" = 1 ] \
   || { [ "$NEED_BIN" = 1 ] && [ ! -f "$GOLDEN_DIR/manifest.json" ]; } \
   || { [ "$NEED_METRIC" = 1 ] && [ ! -f "$METRIC_DIR/manifest.json" ]; }; then
  echo "==> [2/3] 准备测试数据（benchmark 根目录: $BENCH_ROOT）"
  BENCHMARK_DIR="$BENCH_ROOT" bash "$HERE/prepare_testdata.sh"
else
  echo "==> [2/3] testdata 已存在或已按开关跳过（--prepare-data 可强制重新生成）"
fi

# ---------------------------------------------------------------------------
# 步骤 3：运行推理服务
# ---------------------------------------------------------------------------
echo "==> [3/3] 运行推理服务（物理卡=$CARD, 逻辑 device=$DEVICE）"
# 注意：容器 ENV 自带 ASCEND_RT_VISIBLE_DEVICES=0..7，必须显式覆盖为用户指定卡
export ASCEND_RT_VISIBLE_DEVICES="$CARD"
TP=/opt/buildtools/torch_v1_pt2.10.0/lib/python3.11/site-packages
export LD_LIBRARY_PATH="$TP/torch/lib:$TP/torch_npu/lib:${LD_LIBRARY_PATH:-}"

# 校验输入存在（提前报错，避免跑到一半才发现；跳过的验证项不校验其数据）
if [ ! -e "$MODEL" ]; then
  echo "[错误] 未找到 $MODEL" >&2
  exit 2
fi
if [ "$NEED_BIN" = 1 ] && [ ! -f "$GOLDEN_DIR/manifest.json" ]; then
  echo "[错误] 未找到 $GOLDEN_DIR/manifest.json（golden 对拍已启用）" >&2
  exit 2
fi
if [ "$NEED_METRIC" = 1 ] && [ ! -f "$METRIC_DIR/manifest.json" ]; then
  echo "[错误] 未找到 $METRIC_DIR/manifest.json（端到端指标已启用）" >&2
  exit 2
fi

echo "    模型 : $MODEL"
echo "    golden: $GOLDEN_DIR"
echo "    metric: $METRIC_DIR"
exec "$SERVICE_BIN" \
  --model "$MODEL" \
  --golden-bin-dir "$GOLDEN_DIR" \
  --metric-dir "$METRIC_DIR" \
  --device "$DEVICE" \
  --threshold "$THRESHOLD" \
  --batches "$BATCHES" \
  --metric-batch "$METRIC_BATCH" \
  "${EXTRA_ARGS[@]}"
