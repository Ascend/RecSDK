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
# ==============================================================================

npu_op_kernel_options(ascendc_kernels ALL
        OPTIONS "--cce-long-call=true"
)

if (ENABLE_CATLASS AND CATLASS_HOME)
    if (ASCEND_COMPUTE_UNIT STREQUAL "ascend950")
        npu_op_kernel_options(ascendc_kernels ALL
            OPTIONS
                --cce-long-call=true
                -DCATLASS_ARCH=3510
                -DCATLASS_BISHENG_ARCH=a5
                -DUSE_TLA=1
                -DARCH_CODE=Ascend950
                -DCATLASS_ARCH_A5_ENABLED=1
                -DENABLE_CV_COMM_VIA_SSBUF=true
                -DCATLASS_HOME=${CATLASS_HOME}
                -I${CATLASS_HOME}/include
        )
    else()
        npu_op_kernel_options(ascendc_kernels ALL
            OPTIONS
                --cce-long-call=true
                -DCATLASS_ARCH=2201
                -DCATLASS_BISHENG_ARCH=a2
                -DUSE_TLA=0
                -DARCH_CODE=AtlasA2
                -DCATLASS_ARCH_A2_ENABLED=1
                -DENABLE_CV_COMM_VIA_SSBUF=true
                -DCATLASS_HOME=${CATLASS_HOME}
                -I${CATLASS_HOME}/include
        )
    endif()
endif()

npu_op_kernel_sources(ascendc_kernels
        KERNEL_DIR ./
)

npu_op_kernel_library(ascendc_kernels
        SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}/
        TILING_LIBRARY cust_optiling
)

npu_op_package_add(${package_name}
        LIBRARY ascendc_kernels
)

if (WITH_ONNX)
    install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../../${vendor_name}.json
        DESTINATION packages/vendors/${vendor_name}/op_impl/ai_core/tbe/${vendor_name}_impl/dynamic
    )
endif()
