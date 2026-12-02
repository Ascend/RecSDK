#!/usr/bin/env bash
set -Eeo pipefail
trap 'rc=$?; printf "[ERROR] file=%s line=%s exit=%s command=%s\n" "${BASH_SOURCE[0]:-$0}" "$LINENO" "$rc" "$BASH_COMMAND" >&2; exit "$rc"' ERR
echo "[INFO] Loading /workspace/nightly/build-env.sh"
source /workspace/nightly/build-env.sh
echo "[INFO] Loaded build environment: kind=$BUILD_KIND arch=$BUILD_ARCH"
case "$BUILD_KIND" in
  mxrec)
    echo "[INFO] Loading /usr/local/Ascend/ascend-toolkit/set_env.sh"
    # CANN probes optional driver fields; keep the legacy pipeline behavior while sourcing.
    set +o pipefail
    . /usr/local/Ascend/ascend-toolkit/set_env.sh
    set -o pipefail
    echo "[INFO] Loaded Ascend toolkit environment"
    export LD_LIBRARY_PATH="/usr/local/python3.7.5/lib:${LD_LIBRARY_PATH:-}"
    unset CC CXX LDFLAGS
    cd /workspace/RecSDK
    python3.7 setup.py ;;
  mxrec_v2)
    echo "[INFO] Loading /usr/local/Ascend/ascend-toolkit/set_env.sh"
    # CANN probes optional driver fields; keep the legacy pipeline behavior while sourcing.
    set +o pipefail
    . /usr/local/Ascend/ascend-toolkit/set_env.sh
    set -o pipefail
    echo "[INFO] Loaded Ascend toolkit environment; loading /etc/profile"
    . /etc/profile
    echo "[INFO] Loaded /etc/profile"
    unset CC CXX LDFLAGS
    cd /workspace/RecSDK/training/tf_rec_v2
    python3.7 setup.py ;;
  torchrec)
    cd /workspace/RecSDK/training/torch_rec_v1/torchrec_npu
    dos2unix *.sh && chmod +x *.sh
    for release in 1.2.0 1.5.0; do
      rm -rf -- /workspace/RecSDK/training/torch_rec_v1/torchrec_npu/torchrec
      unzip -q "torchrec-release-v${release}.zip"
      mv "torchrec-release-v${release}" torchrec
      bash "build_whl_torchrec${release}.sh"
      mv torchrec/Ascend-mindxsdk-torchrec* /workspace/RecSDK/training/torch_rec_v1/
    done ;;
  torchrec_v2)
    echo "[INFO] Loading /usr/local/Ascend/ascend-toolkit/set_env.sh"
    # CANN probes optional driver fields; keep the legacy pipeline behavior while sourcing.
    set +o pipefail
    . /usr/local/Ascend/ascend-toolkit/set_env.sh
    set -o pipefail
    echo "[INFO] Loaded Ascend toolkit environment"
    export CMAKE_POLICY_VERSION_MINIMUM=3.5
    echo "[INFO] Loading /etc/profile"
    . /etc/profile
    echo "[INFO] Loaded /etc/profile"
    cd /workspace/RecSDK/training/torch_rec_v2/dynamic_emb
    python3 setup.py bdist_wheel ;;
  hybrid_torchrec)
    echo "[INFO] Loading /usr/local/Ascend/ascend-toolkit/set_env.sh"
    # CANN probes optional driver fields; keep the legacy pipeline behavior while sourcing.
    set +o pipefail
    . /usr/local/Ascend/ascend-toolkit/set_env.sh
    set -o pipefail
    echo "[INFO] Loaded Ascend toolkit environment"
    if [ "$arch_type" = X86 ]; then export PATH=/usr/local/bin/cmake:$PATH CC=/usr/bin/gcc CXX=/usr/bin/g++; fi
    mkdir -p /home/cache
    cd /workspace/RecSDK/training/torch_rec_v1/hybrid_torchrec
    dos2unix *.sh && chmod +x *.sh
    for pt in 2.7.1 2.10.0; do
      echo "[INFO] Loading /opt/buildtools/torch_v1_pt${pt}/bin/activate"
      . "/opt/buildtools/torch_v1_pt${pt}/bin/activate"
      echo "[INFO] Activated PyTorch $pt environment"
      bash build_whl.sh
      deactivate
    done
    mv Ascend-mindxsdk-hybrid-torchrec* /workspace/RecSDK/training/torch_rec_v1/ ;;
  ops_*)
    chip="${BUILD_KIND#ops_}"; [ "$chip" != A2_TF ] || chip=A2-TF
    if [ "$chip" = A5 ]; then
      mkdir -p /home/cache
      export CCACHE_DIR=/home/cache
      echo "[INFO] Loading /usr/local/set_cann_env.sh a5"
      . /usr/local/set_cann_env.sh a5
      echo "[INFO] Loaded A5 CANN environment"
      install -m 755 /workspace/libascend_hal.so /usr/local/Ascend/driver/lib64/driver/libascend_hal.so
      ccache -z
    else
      echo "[INFO] Loading /usr/local/Ascend/cann/set_env.sh"
      # CANN probes optional driver fields; keep the legacy pipeline behavior while sourcing.
      set +o pipefail
      . /usr/local/Ascend/cann/set_env.sh
      set -o pipefail
      echo "[INFO] Loaded CANN environment"
      if [ "$chip" = A2 ] || [ "$chip" = A3 ]; then export CATLASS_HOME=/workspace/catlass; fi
    fi
    cd /workspace/RecSDK/cust_op/ascendc_op/build
    dos2unix *.sh && chmod +x *.sh
    bash build_ai_core_op.sh "$chip"
    if [ "$chip" = A5 ]; then ccache -s; fi ;;
  kvcache)
    cd /workspace/RecSDK/inference/kvcache_manager/pytorch_v2.10.0_py311
    wheel_arch=aarch64; [ "$arch_type" != X86 ] || wheel_arch=x86_64
    pip uninstall -y torch_npu
    pip install torch_npu-2.10.0.*"${wheel_arch}".whl --no-deps
    cd ..
    echo "[INFO] Loading /usr/local/Ascend/cann/set_env.sh"
    # CANN probes optional driver fields; keep the legacy pipeline behavior while sourcing.
    set +o pipefail
    . /usr/local/Ascend/cann/set_env.sh
    set -o pipefail
    echo "[INFO] Loaded CANN environment"
    mkdir -p /usr/local/Ascend/driver
    python3 -m pip install pybind11
    python3 setup.py bdist_wheel ;;
esac
