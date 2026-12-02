#!/usr/bin/env bash
set -eo pipefail
mkdir -p /workspace/opensource /workspace/nightly
rm -rf -- /workspace/nightly/dependencies
cat > /workspace/nightly/build-env.sh <<'SH'
umask 022
export PATH=/usr/local/python3.11.0/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/python3.11.0/lib:/usr/local/python3.7.5/lib:/usr/local/Ascend/driver/driver/lib64:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}
arch_type=ARM; [ "$BUILD_ARCH" != x86 ] || arch_type=X86
export arch_type
# Package patterns and baseline names follow the old templates/scripts.
BASELINE_NAME=; BASELINE_SERVICE=
case "$BUILD_KIND" in
  mxrec)
    PACKAGE_DIR=/workspace/RecSDK/output; PACKAGE_GLOB='Ascend-*.tar.gz'
    BASELINE_SERVICE=RecSDK; BASELINE_NAME=Ascend-mindxsdk-RecSDK_srcbaseline.txt ;;
  mxrec_v2)
    PACKAGE_DIR=/workspace/RecSDK/training/tf_rec_v2/output; PACKAGE_GLOB='Ascend-*.tar.gz' ;;
  torchrec)
    PACKAGE_DIR=/workspace/RecSDK/training/torch_rec_v1; PACKAGE_GLOB='Ascend-mindxsdk-torchrec-1.2.0*.tar.gz Ascend-mindxsdk-torchrec-1.5.0*.tar.gz'
    BASELINE_SERVICE=torchrec; BASELINE_NAME=Ascend-mindxsdk-torchrec_v1.1.0_srcbaseline.txt ;;
  hybrid_torchrec)
    PACKAGE_DIR=/workspace/RecSDK/training/torch_rec_v1; PACKAGE_GLOB='Ascend-mindxsdk-hybrid-torchrec-1.2.0*.tar.gz Ascend-mindxsdk-hybrid-torchrec-1.5.0*.tar.gz'
    BASELINE_SERVICE=hybrid-torchrec; BASELINE_NAME=Ascend-mindxsdk-hybrid-torchrec_v1.1.0_srcbaseline.txt ;;
  torchrec_v2)
    PACKAGE_DIR=/workspace/RecSDK/training/torch_rec_v2/output; PACKAGE_GLOB='Ascend-mindxsdk-dynamic-emb*.tar.gz' ;;
  kvcache)
    PACKAGE_DIR=/workspace/RecSDK/inference/kvcache_manager/dist; PACKAGE_GLOB='recsys_kvcache*.whl' ;;
  ops_*)
    chip="${BUILD_KIND#ops_}"; [ "$chip" != A2_TF ] || chip=A2
    PACKAGE_DIR=/workspace/RecSDK/cust_op/ascendc_op/output; PACKAGE_GLOB="Ascend-recsdk-npu-ops-${chip}*.tar.gz"
    if [ "$BUILD_KIND" != ops_A5 ]; then
      BASELINE_SERVICE=mxrec-add-ons; BASELINE_NAME=Ascend-mindxsdk-mxrec-add-ons_srcbaseline.txt
    fi ;;
  *) echo "Unsupported build kind: $BUILD_KIND" >&2; exit 1 ;;
esac
export PACKAGE_DIR PACKAGE_GLOB BASELINE_NAME BASELINE_SERVICE
public_download() {
  local attempt download_status
  # Older curl does not retry connection errors such as Unexpected EOF.
  for attempt in 1 2 3 4 5 6; do
    echo "Downloading $1 (attempt $attempt/6)"
    if curl --fail --location --connect-timeout 30 --speed-limit 1 --speed-time 60 "$1" -o "$2"; then
      return 0
    else
      download_status=$?
    fi
    echo "Download failed with curl exit code $download_status" >&2
    if [ "$attempt" -eq 6 ]; then return "$download_status"; fi
    sleep 5
  done
}
SH
obs_keys=; obs_path=
case "$BUILD_KIND" in
  mxrec_v2)
    obs_keys=$(printf 'blueImageDependency/%s\n' googletest-1.13.0.zip pybind11-2.10.3.zip spdlog-1.12.0.zip emock-master.zip)
    obs_path=/workspace/RecSDK/training/tf_rec_v2/third_party/ ;;
  torchrec)
    obs_keys=$(printf 'blueImageDependency/%s\n' torchrec-release-v1.2.0.zip torchrec-release-v1.5.0.zip)
    obs_path=/workspace/RecSDK/training/torch_rec_v1/torchrec_npu/ ;;
  ops_A5)
    obs_keys="blueImageDependency/libascend_hal.so/$BUILD_ARCH/libascend_hal.so"
    obs_path=/workspace/ ;;
  ops_*)
    obs_keys=blueImageDependency/json-3.9.1.tar.gz
    obs_path=/workspace/RecSDK/cust_op/ascendc_op/build/scripts/onnx_plugin/ ;;
esac
{
  printf 'obs_path=%s\n' "$obs_path"
  echo 'obs_keys<<BUILD_OBS_KEYS'
  printf '%s\n' "$obs_keys"
  echo BUILD_OBS_KEYS
} >> "$ATOMGIT_OUTPUT"
