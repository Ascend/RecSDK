#!/usr/bin/env bash
set -euo pipefail
cd -P "${ATOMGIT_WORKSPACE:?}"
[[ "$PWD" != / && -d RecSDK && ! -L RecSDK ]]
[[ "$SOURCE_REPO" =~ ^[A-Za-z0-9_-][A-Za-z0-9_.-]*/[A-Za-z0-9_-][A-Za-z0-9_.-]*$ ]]
[[ "$SOURCE_SHA" =~ ^[0-9a-f]{40}$ && "$(git -C RecSDK rev-parse HEAD)" == "$SOURCE_SHA" ]]
arch="$(uname -m)"
case "$BUILD_ARCH:$arch" in
    arm:aarch64|x86:x86_64) ;;
    *) exit 1 ;;
esac
out="$PWD/artifacts"
mkdir "$out"
cd RecSDK
umask 022

install_npu() (
    set -e
    local ver="$1" batch
    case "$ver" in
        2.7.1) batch=20260327.4 ;;
        2.10.0) batch=20260522.1 ;;
        *) exit 1 ;;
    esac
    local tmp
    tmp="$(mktemp -d)"
    trap 'rm -rf -- "$tmp"' EXIT
    cd "$tmp"
    wget -O npu.tar.gz "https://pytorch-package.obs.cn-north-4.myhuaweicloud.com/pta/Daily/v$ver/$batch/pytorch_v${ver}_py311.tar.gz"
    tar -xzf npu.tar.gz
    shopt -s nullglob
    local wheels=(torch_npu-"$ver".*-cp311-cp311-*_"$arch".whl)
    [[ ${#wheels[@]} == 1 ]]
    # Equal version numbers do not guarantee the same daily build.
    python -m pip install --no-deps --force-reinstall "${wheels[0]}"
    python - "${wheels[0]}" <<'PY'
import sys
from email.parser import BytesParser
from importlib.metadata import distribution
from pathlib import Path
from zipfile import ZipFile

with ZipFile(sys.argv[1]) as wheel:
    metadata, = (name for name in wheel.namelist() if name.endswith(".dist-info/METADATA"))
    expected = BytesParser().parsebytes(wheel.read(metadata))["Version"]
installed = distribution("torch-npu")
location = Path(installed.locate_file("")).resolve()
print("torch-npu", installed.version, "at", location, "using", sys.executable)
if installed.version != expected or Path(sys.prefix).resolve() not in location.parents:
    sys.exit("Unexpected torch-npu version or environment for " + sys.argv[1])
PY
)

build_wrapper() (
    set +u
    if [[ "$PACKAGE" == torch_rec_* ]]; then
        if [[ "$PACKAGE" == torch_rec_v2 ]]; then
            source /opt/buildtools/torch_v2_pt2.7.1/bin/activate
            install_npu 2.7.1
            deactivate
        fi
        export LD_LIBRARY_PATH="/usr/local/python3.11.0/lib/:$LD_LIBRARY_PATH"
        export PATH="/usr/local/python3.11.0/bin:$PATH"
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
    else
        command -v curl >/dev/null || { apt-get update && apt-get install -y curl; }
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
        chmod +x build/{build_tf1,build_tf2,move_whl_file_2_pkg_dir}.sh
        if [[ "$PACKAGE" == tf_rec_v2 ]]; then
            source /etc/profile
            export PATH="$PATH:/usr/local/python3.7.5/bin"
            export LD_LIBRARY_PATH="/usr/local/python3.7.5/lib:/usr/local/Ascend/driver/driver/lib64:/usr/local/Ascend/driver/lib64/driver:$LD_LIBRARY_PATH"
            chmod +x training/tf_rec_v2/ci/scripts/{build_tf1,move_whl_file_2_pkg_dir}.sh
        fi
        unset CC CXX LDFLAGS
    fi
    case "$PACKAGE" in
        tf_rec_v1|tf_rec_v2|torch_rec_v1|torch_rec_v2)
            # Scope the CodeArts GitHub rewrite to this wrapper and its children.
            local rewrite="url.https://gh-proxy.test.osinfra.cn/https://github.com/.insteadOf=https://github.com/"
            export GIT_CONFIG_PARAMETERS="${GIT_CONFIG_PARAMETERS:+$GIT_CONFIG_PARAMETERS }'$rewrite'"
            ;;
    esac
    cd "build/build_wrapper/$PACKAGE"
    bash build_wrapper.sh
)

build_ops() (
    set +u
    export LD_LIBRARY_PATH="/usr/local/python3.11.0/lib/:$LD_LIBRARY_PATH"
    export PATH="/usr/local/python3.11.0/bin:$PATH"
    if [[ "$PACKAGE" == 2.7.1 ]]; then
        source /usr/local/set_cann_env.sh a5
    else
        source /usr/local/Ascend/cann/set_env.sh
    fi
    source "/opt/buildtools/torch_v2_pt$PACKAGE/bin/activate"
    pip install scikit-build decorator scipy attrs psutil cmake coverage pyyaml
    install_npu "$PACKAGE"
    if ! command -v ninja >/dev/null; then
        python -m pip install ninja
    fi
    ninja --version
    cd cust_op
    chmod +x ./*.sh
    git submodule update --init --recursive
    ./build_whl.sh
)

verify_package() {
    if [[ "$1" == *.tar.gz ]]; then tar -tzf "$1" >/dev/null; fi
    python3 - "$1" "$PACKAGE" "$arch" <<'PY'
import sys
import tarfile
import zipfile
from pathlib import PurePosixPath

def verify_wheel(data, name):
    with zipfile.ZipFile(data) as wheel:
        files = set(wheel.namelist())
        metadata = [f for f in files if f.count("/") == 1 and f.endswith(".dist-info/METADATA")]
        if len(metadata) != 1:
            sys.exit("Missing or ambiguous wheel METADATA: " + name)
        prefix = metadata[0].rsplit("/", 1)[0]
        for item in ("METADATA", "WHEEL", "RECORD"):
            path = prefix + "/" + item
            if path not in files or wheel.getinfo(path).file_size == 0:
                sys.exit("Missing or empty " + item + " in " + name)
        if wheel.testzip() is not None:
            sys.exit("Invalid wheel: " + name)


archive, package, arch = sys.argv[1:]
if archive.endswith(".whl"):
    verify_wheel(archive, archive)
    sys.exit(0)

required = {
    "tf_rec_v1": {"tf1_whl": ("mx_rec",), "tf2_whl": ("mx_rec",)},
    "tf_rec_v2": {"tf1_whl": ("mxrec_for_lingqu",)},
    "torch_rec_v1": {
        "pt2.7_whl": ("torchrec", "hybrid_torchrec"),
        "pt2.10_whl": ("torchrec", "hybrid_torchrec"),
    },
    "torch_rec_v2": {"pt2.7_whl": ("torchrec", "dynamic_emb")},
}[package]
expected = {(folder, name) for folder, names in required.items() for name in names}
seen = set()
with tarfile.open(archive, "r:gz") as bundle:
    for entry in bundle:
        path = PurePosixPath(entry.name)
        if not entry.isfile() or path.suffix != ".whl":
            continue
        key = (path.parent.name, path.name.split("-", 1)[0])
        if key in expected:
            if key in seen:
                sys.exit("Duplicate component: " + entry.name)
            seen.add(key)
        platforms = path.stem.rsplit("-", 1)[-1].split(".")
        if not any(tag == "any" or tag.endswith("_" + arch) for tag in platforms):
            sys.exit("Unexpected wheel architecture: " + entry.name)
        with bundle.extractfile(entry) as data:
            verify_wheel(data, entry.name)
missing = expected - seen
if missing:
    sys.exit("Missing wheels in {}: {}".format(
        archive, ", ".join(folder + "/" + name for folder, name in sorted(missing))))
PY
}

case "$PACKAGE" in
    tf_rec_v[12]|torch_rec_v[12])
        build_wrapper
        file="build/output/$PACKAGE-26.3.0-linux_$arch.tar.gz"
        [[ -s "$file" && ! -L "$file" ]]
        verify_package "$file"
        indent='    '
        ;;
    2.10.0|2.7.1)
        build_ops
        file="cust_op/dist/rec_cust_ops-$PACKAGE-cp311-cp311-linux_$arch.whl"
        [[ -s "$file" && ! -L "$file" ]]
        verify_package "$file"
        indent=''
        ;;
    *) exit 1 ;;
esac
dest="$out/${file##*/}"
cp -- "$file" "$dest"
digest="$(sha256sum "$dest")"
stamp="$(date -u +%Y%m%d%H%M%S)"
cat > "$dest.json" <<EOF
${indent}{
${indent}    "sha256Sum": "${digest%% *}",
${indent}    "repoInfo": [{
${indent}        "repoUrl": "http://gitcode.com/${SOURCE_REPO}.git",
${indent}        "repoBranch": "* release_v26.3.0",
${indent}        "commitId": "$SOURCE_SHA"
${indent}        }],
${indent}    "buildTime": "$stamp"
${indent}}
EOF
