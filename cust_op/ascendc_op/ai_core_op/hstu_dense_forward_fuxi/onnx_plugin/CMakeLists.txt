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

aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} plugin_srcs)
add_library(cust_onnx_parsers SHARED ${plugin_srcs})
target_compile_definitions(cust_onnx_parsers PRIVATE google=ascend_private)
target_link_libraries(cust_onnx_parsers PRIVATE intf_pub graph)
install(TARGETS cust_onnx_parsers
        LIBRARY DESTINATION packages/vendors/${vendor_name}/framework/tensorflow
)
