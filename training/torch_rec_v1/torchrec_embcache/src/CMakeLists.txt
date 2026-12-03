# Copyright 2025 Huawei Technologies Co., Ltd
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
# ==============================================================================

cmake_minimum_required(VERSION 3.10)
project(embedding_cache LANGUAGES CXX C)

# 禁用 RPATH/RUNPATH（安全编译要求，构建/安装产物均不带）
set(CMAKE_SKIP_RPATH TRUE)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 关闭 IPO/LTO：pybind11 会为 GCC 注入专有参数 -flto=auto，写入 compile_commands.json 后
# clang-tidy（pre-commit hook）无法识别，会报 clang-diagnostic-error 导致检查失败
if(NOT DEFINED CMAKE_INTERPROCEDURAL_OPTIMIZATION)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)
endif()

# 设置构建类型默认值
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release")
endif()

# 全局编译选项配置
set(COMMON_FLAGS
    -Wall
    -fPIC
    -fms-extensions
    -Wunused-variable
    -Wunused-value
    -Wcast-align
    -Wcast-qual
    -Winvalid-pch
    -Wwrite-strings
    -Wsign-compare
    -Wfloat-equal
    -Wextra
)

# 将列表转换为空格分隔的字符串
list(JOIN COMMON_FLAGS " " COMMON_FLAGS_STR)

if(CMAKE_BUILD_TYPE STREQUAL "Release")
    message(STATUS "====== Build Type: Release")
    add_link_options(-Wl,-z,relro,-z,now)
    set(CMAKE_CXX_FLAGS "${COMMON_FLAGS_STR} -O3 -D_FORTIFY_SOURCE=2 -fstack-protector-all -fstack-protector-strong -s")
    set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -Wl,-z,relro -Wl,-z,now -Wl,-z,noexecstack")
elseif(CMAKE_BUILD_TYPE STREQUAL "Debug")
    message(STATUS "====== Build Type: Debug")
    set(CMAKE_CXX_FLAGS "${COMMON_FLAGS_STR} -ffunction-sections -O0 -g2 -ggdb -fno-omit-frame-pointer -fno-stack-protector")
elseif(CMAKE_BUILD_TYPE STREQUAL "UT")
    message(STATUS "====== Build Type: UT")
    set(CXX_FLAGS "${COMMON_FLAGS_STR} -g -fsanitize=address -fsanitize-recover=address,all -fno-omit-frame-pointer -fstack-protector-all")
else()
    message(FATAL_ERROR "Unsupported build type: ${CMAKE_BUILD_TYPE}")
endif()

# 安装路径
if(NOT CMAKE_INSTALL_PREFIX)
    set(CMAKE_INSTALL_PREFIX "${CMAKE_CURRENT_SOURCE_DIR}/cmake_build/install")
    message(STATUS "CMAKE_INSTALL_PREFIX set to default: ${CMAKE_INSTALL_PREFIX}")
endif()


add_subdirectory(3rdparty)

# for securec
include_directories(${PROJECT_SOURCE_DIR}/3rdparty/securec/include)
link_directories(${PROJECT_SOURCE_DIR}/3rdparty/securec/lib)

# 主项目配置
add_subdirectory(torchrec_embcache)
