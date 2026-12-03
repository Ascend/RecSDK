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

# Python3
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(PYBIND11_FINDPYTHON ON)

# Force CMake to find Python libraries from the same location as Python interpreter
# This prevents mixing different Python installations (e.g. conda/env + system)
set(Python3_FIND_STRATEGY LOCATION)

find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
find_package(Torch REQUIRED)

# pybind11
execute_process(
    COMMAND python3 -m pybind11 --cmakedir
    OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
set(pybind11_DIR "${PYBIND11_CMAKE_DIR}")
find_package(pybind11 REQUIRED)

find_package(Threads REQUIRED)

if(NOT DEFINED TORCH_CXX11_ABI)
    execute_process(
            COMMAND python3 -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))"
            OUTPUT_VARIABLE TORCH_CXX11_ABI
            OUTPUT_STRIP_TRAILING_WHITESPACE
    )
endif()
message(STATUS "TORCH_CXX11_ABI: ${TORCH_CXX11_ABI}")

file(GLOB_RECURSE SOURCES
        ./common/*.cpp
        ./emb_table/*.cpp
        ./embedding_cache/*.cpp
        ./hash_table/*.cpp
        ./feature_filter/*.cpp
        ./ops/*.cpp
        ./utils/*.cpp
        ./file_system/*.cpp
        ./bind.cpp
)

pybind11_add_module(embcache_pybind ${SOURCES})
target_compile_definitions(embcache_pybind PRIVATE _GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI})

# 链接 PyTorch 库
find_library(TORCH_PYTHON_LIBRARY torch_python PATH "${TORCH_INSTALL_PREFIX}/lib")

target_link_libraries(embcache_pybind PRIVATE
        pybind11::module
        ${TORCH_LIBRARIES}
        ${TORCH_PYTHON_LIBRARY}
        securec
)

find_package(OpenMP REQUIRED)
target_link_libraries(embcache_pybind PRIVATE OpenMP::OpenMP_CXX)

target_include_directories(embcache_pybind PRIVATE
        .
        ${Python3_INCLUDE_DIRS}
)

message("CMAKE_INSTALL_PREFIX:${CMAKE_INSTALL_PREFIX}")
set_target_properties(embcache_pybind PROPERTIES PREFIX "" SUFFIX ".so")
install(TARGETS embcache_pybind
        LIBRARY DESTINATION ${CMAKE_INSTALL_PREFIX}
        RUNTIME DESTINATION ${CMAKE_INSTALL_PREFIX}
)

if (${CMAKE_BUILD_TYPE} MATCHES "UT")
    message(STATUS "CMAKE_BUILD_TYPE:UT")
    add_subdirectory(ut)
endif ()
