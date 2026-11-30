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

VERSION="1.5.0-npu"
ARCH=$(uname -m)

current_dir="$(pwd)"
package_name="Ascend-mindxsdk-torchrec-"${VERSION}"-linux-"${ARCH}".tar.gz"

# 依赖torchrec源码,版本固定为1.5.0，为避免网络不稳定问题，请提前下载好并切换到指定commit_id。
# git clone -b release/v1.5.0 https://github.com/pytorch/torchrec.git
# cd torchrec && git checkout 4002d8bc326f2864982a3d11dd4f01c59dce6457
cd torchrec
# patch
cp ../torchrec1.5.0_npu.patch ./ && dos2unix torchrec1.5.0_npu.patch
git init
git apply torchrec1.5.0_npu.patch

# 编译安装包
if [ -f "${package_name}" ]; then
  rm "${package_name}"
fi
python3 setup.py bdist_wheel --plat-name linux_"${ARCH}"
cp requirements.txt dist/
tar -czvf "${package_name}" -C dist .
