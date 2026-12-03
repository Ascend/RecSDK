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

file(GLOB_RECURSE SRCS compute/*.cpp ${REC_BASE_SRC_INCLUDE_DIR}/*.h ${REC_BASE_COMMON_DIR}/*)

add_library(kunpeng OBJECT ${SRCS})
target_link_directories(kunpeng
        PUBLIC
)

target_link_libraries(kunpeng
        -Wl,--start-group
        -Wl,--end-group
        )

target_include_directories(kunpeng
        PUBLIC
        ${PROJECT_SOURCE_DIR}/src/include
        ${PROJECT_SOURCE_DIR}/src/common
)
