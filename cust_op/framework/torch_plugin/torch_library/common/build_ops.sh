#!/bin/bash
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
rm -rf build
mkdir -p build

# 默认A2
if [ "$#" -eq 0 ]; then
    BUILD_VER="v220"
    echo "No version specified, using default: ${BUILD_VER}"
elif [ "$#" -eq 1 ]; then
    BUILD_VER=${1}
else
    echo "ERROR: Too many arguments. Usage: 'bash $0 [v220|c310]'"
    echo "If no argument is provided, default is c310"
    exit 1
fi

# 验证版本参数
if [ "${BUILD_VER}" == "v220" ] || [ "${BUILD_VER}" == "c310" ]; then
    echo "BUILD_VER: ${BUILD_VER}"
else
    echo "ERROR: Unknown BUILD_VER:${BUILD_VER}"
    echo "Supported versions: v220, c310"
    exit 1
fi

cmake -B build -DBUILD_VER="${BUILD_VER}"

cmake --build build -j
chmod 550 ./build/*.so

# 删除 compile_commands.json 中的 -fabi-version=11 选项并拷贝到 RecSDK 根目录
if [ -f "./build/compile_commands.json" ]; then
    sed -i 's/-fabi-version=11 //g' ./build/compile_commands.json
    script_path=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    recsdk_root=$(cd "$script_path/../../../../.." && pwd)
    cp ./build/compile_commands.json "$recsdk_root/"
fi

# 默认放在python3,site-package目录下
PACKAGE_PATH=$(python3 -c "import sysconfig; print(sysconfig.get_path('purelib'))")
if [ -d "$PACKAGE_PATH" ]; then
  echo "build to: $PACKAGE_PATH"
  cp -a ./build/*.so ${PACKAGE_PATH}/
else
  echo "build to: ${PWD}/build"
fi
