#!/usr/bin/env bash
set -eo pipefail
source /workspace/nightly/build-env.sh
dependency_path="$OBS_DEP_PATH"
if [ "$BUILD_KIND" = kvcache ]; then
  dependency_path=/workspace/RecSDK/inference/kvcache_manager/pytorch_v2.10.0_py311/
fi
if [ -n "$dependency_path" ]; then
  mkdir -p "$dependency_path"
  shopt -s globstar nullglob dotglob
  for file in /workspace/nightly/dependencies/**/*; do
    [ ! -f "$file" ] || cp -- "$file" "$dependency_path"
  done
fi
case "$BUILD_KIND" in
  mxrec|mxrec_v2|torchrec_v2)
    public_download https://github.com/huaweicloud/huaweicloud-sdk-c-obs/archive/refs/tags/v3.23.9.zip /workspace/opensource/huaweicloud-sdk-c-obs-3.23.9.zip
    public_download https://github.com/pybind/pybind11/archive/refs/tags/v2.10.3.zip /workspace/opensource/pybind11-2.10.3.zip ;;
esac
case "$BUILD_KIND" in
  mxrec_v2)
    cd /workspace/RecSDK/training/tf_rec_v2/third_party
    for spec in googletest-1.13.0.zip:googletest-1.13.0:googletest pybind11-2.10.3.zip:pybind11-2.10.3:pybind11 spdlog-1.12.0.zip:spdlog-1.12.0:spdlog emock-master.zip:emock-master:emock; do
      IFS=: read -r archive unpack target <<< "$spec"
      unzip -q "$archive"
      mkdir -p "$target"
      cp -a "$unpack/." "$target/"
    done ;;
  ops_A5) ;;
  ops_*)
    cd /workspace/RecSDK/cust_op/ascendc_op/build/scripts/onnx_plugin
    tar -xf json-3.9.1.tar.gz
    cp json-3.9.1/single_include/nlohmann/json.hpp ./ ;;
  kvcache)
    cd /workspace/RecSDK/inference/kvcache_manager
    cd pytorch_v2.10.0_py311
    tar -xzf pytorch_v2.10.0-26.2.0_py311.tar.gz ;;
esac
