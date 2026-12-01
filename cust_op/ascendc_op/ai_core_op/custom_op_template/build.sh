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

#!/bin/bash
if [ -z "$BASE_LIBS_PATH" ]; then
    if [ -z "$ASCEND_HOME_PATH" ]; then
        if [ -z "$ASCEND_AICPU_PATH" ]; then
            echo "please set env."
            exit 1
        else
            export ASCEND_HOME_PATH=$ASCEND_AICPU_PATH
        fi
    else
        export ASCEND_HOME_PATH=$ASCEND_HOME_PATH
    fi
else
    export ASCEND_HOME_PATH=$BASE_LIBS_PATH
fi
echo "using ASCEND_HOME_PATH: $ASCEND_HOME_PATH"
script_path=$(realpath $(dirname $0))

BUILD_DIR="build_out"
HOST_NATIVE_DIR="host_native_tiling"
mkdir -p build_out
rm -rf build_out/*

ENABLE_CROSS="-DENABLE_CROSS_COMPILE=True"
ENABLE_BINARY="-DENABLE_BINARY_PACKAGE=True"
ENABLE_LIBRARY="-DASCEND_PACK_SHARED_LIBRARY=True"
cmake_version=$(cmake --version | grep "cmake version" | awk '{print $3}')

target=package
if [ "$1"x != ""x ]; then target=$1; fi

if command -v ccache &> /dev/null; then
    # CMake 层面也让编译器走 ccache launcher
    echo "[INFO] ccache found, enabling compiler cache..."
    export PATH
    export CCACHE_DIR CCACHE_MAXSIZE CCACHE_COMPRESS CCACHE_HASHDIR \
            CCACHE_SLOPPINESS CCACHE_COMPILERCHECK CCACHE_BASEDIR \
            CC_COMPILER_LAUNCHER CXX_COMPILER_LAUNCHER
    export CMAKE_C_COMPILER_LAUNCHER=ccache
    export CMAKE_CXX_COMPILER_LAUNCHER=ccache
fi

# 内部编译并发数：默认 $(nproc) 吃满机器；当外层同时编译多个算子时，可通过
# RECSDK_OP_BUILD_JOBS=N 限制单算子线程数，避免 CPU/内存过度超订。
: "${RECSDK_OP_BUILD_JOBS:=$(nproc)}"

cmake -S . -B "$BUILD_DIR" --preset=default
cmake --build "$BUILD_DIR" --target binary -j${RECSDK_OP_BUILD_JOBS}
cmake --build "$BUILD_DIR" --target $target -j${RECSDK_OP_BUILD_JOBS}
