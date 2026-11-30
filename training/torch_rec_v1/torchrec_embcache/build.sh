#!/usr/bin/env bash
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

set -e

SCRIPT_PATH=$(cd $(dirname $0); pwd)
version_file="${SCRIPT_PATH}/version.txt"

if [ -n "${BUILD_VERSION}" ]; then
  VERSION="${BUILD_VERSION}"
elif [ ! -f "${version_file}" ]; then
  VERSION="1.2.0"
else
  VERSION=$(head -n 1 "${version_file}")
fi
ARCH=$(uname -m)

package_name="Ascend-mindxsdk-torchrec-embcache-"${VERSION}"-linux-"${ARCH}".tar.gz"
if [ -f "${package_name}" ]; then
  rm "${package_name}"
fi


function prepare_deps()
{
    # Check if pybind11 is already installed before installing
    if python3 -c "import pybind11" 2>/dev/null; then
        echo "pybind11 already installed, skipping installation."
    else
        echo "pybind11 not found, installing..."
        python3 -m pip install pybind11
    fi

    local securec_dir="${SCRIPT_PATH}/src/3rdparty/securec"
    if [ ! -d "$securec_dir" ]; then
        echo "Cloning huawei_secure_c..."
        cd "${SCRIPT_PATH}/src/3rdparty"
        git clone -b master https://gitee.com/Janisa/huawei_secure_c.git securec
        cd -
    else
        echo "securec directory already exists, skipping clone."
    fi
}

function check_ret_fn()
{
    if [ $? -ne 0 ]; then
        echo "[FAIL] $@ failed" 1>&2
        exit 1
    else
        echo "[SUCCESS] $@ successful"
    fi
}

function build_with_cmake_func()
{
    # 禁用PyTorch后端自动加载。防止环境中有TorchNPU但未刷新CANN环境变量时导入torch模块失败
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0
    if [ -e "${SCRIPT_PATH}/src/cmake_build" ]; then
        rm -rf ${SCRIPT_PATH}/src/cmake_build
    fi
    mkdir -p ${SCRIPT_PATH}/src/cmake_build
    cd ${SCRIPT_PATH}/src/cmake_build
    torch_path=$(python3 -m pip show torch 2>/dev/null | grep -E "^Location:" | awk '{print $2}')/torch/share/cmake
    torch_cxx11_abi=`python3 -c 'import torch;print(int(torch._C._GLIBCXX_USE_CXX11_ABI))'`
    cmake ../ \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="${torch_path}" \
    -DTORCH_CXX11_ABI="${torch_cxx11_abi}"

    make -j8
    make install

    check_ret_fn "build torchrec_embcache"
    cd -
}

function build_whl_pkg_with_setup_func()
{
    rm -rf build
    rm -rf dist
    rm -rf *.egg-info

    rm -f src/torchrec_embcache/*.so*
    cp src/cmake_build/torchrec_embcache/csrc/embcache_pybind.so src/torchrec_embcache/

    python3 setup.py bdist_wheel --plat-name linux_"${ARCH}"
    check_ret_fn "python3 setup.py bdist_wheel"
}

prepare_deps
build_with_cmake_func
build_whl_pkg_with_setup_func
