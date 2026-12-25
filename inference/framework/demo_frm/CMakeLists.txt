cmake_minimum_required(VERSION 3.18)
project(dlrm_infer_service CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- 依赖定位（可配置，避免硬编码工具链路径）----
# 统一优先级：用户显式传入（-Dxxx=） > 环境变量 > Python find_spec 探测
# （只定位、不 import，避免触发 torch_npu 后端加载） > 容器默认路径最后兜底。
find_package(Python3 COMPONENTS Interpreter QUIET)

function(_py_pkg_dir PKG OUT)
  if(NOT Python3_EXECUTABLE)
    set(${OUT} "" PARENT_SCOPE)
    return()
  endif()
  execute_process(
    COMMAND ${Python3_EXECUTABLE} -c
      "import importlib.util, os; s=importlib.util.find_spec('${PKG}'); print(os.path.dirname(s.origin) if s and s.origin else '', end='')"
    OUTPUT_VARIABLE _dir RESULT_VARIABLE _rc ERROR_QUIET)
  if(_rc EQUAL 0 AND _dir)
    string(STRIP "${_dir}" _dir)
    set(${OUT} "${_dir}" PARENT_SCOPE)
  else()
    set(${OUT} "" PARENT_SCOPE)
  endif()
endfunction()

# ---- libtorch ----
set(TORCH_HINT "" CACHE PATH "libtorch 安装目录（含 share/cmake/Torch）")
if(NOT TORCH_HINT AND DEFINED ENV{TORCH_HOME})
  set(TORCH_HINT "$ENV{TORCH_HOME}")
endif()
if(NOT TORCH_HINT)
  _py_pkg_dir(torch TORCH_HINT)
endif()
if(NOT TORCH_HINT)
  # 容器内默认路径（recsdk 镜像），仅作最后兜底
  set(TORCH_HINT "/opt/buildtools/torch_v1_pt2.10.0/lib/python3.11/site-packages/torch")
endif()
message(STATUS "TORCH_HINT=${TORCH_HINT}")

find_package(Torch REQUIRED PATHS "${TORCH_HINT}/share/cmake/Torch")
if(NOT Torch_FOUND)
  message(FATAL_ERROR "未找到 Torch，请通过 -DTORCH_HINT=<torch 安装目录> 指定")
endif()
message(STATUS "Torch found at: ${TORCH_INSTALL_PREFIX}")

# ---- torch_npu（不写死绝对路径：显式 > 环境变量 > 与 torch 同 site-packages > 探测）----
set(TORCH_NPU_ROOT "" CACHE PATH "torch_npu 安装目录")
if(NOT TORCH_NPU_ROOT AND DEFINED ENV{TORCH_NPU_ROOT})
  set(TORCH_NPU_ROOT "$ENV{TORCH_NPU_ROOT}")
endif()
if(NOT TORCH_NPU_ROOT)
  get_filename_component(_TORCH_SITE_DIR "${TORCH_HINT}" DIRECTORY)
  if(EXISTS "${_TORCH_SITE_DIR}/torch_npu")
    set(TORCH_NPU_ROOT "${_TORCH_SITE_DIR}/torch_npu")
  endif()
endif()
if(NOT TORCH_NPU_ROOT)
  _py_pkg_dir(torch_npu TORCH_NPU_ROOT)
endif()
if(NOT TORCH_NPU_ROOT)
  message(FATAL_ERROR "未找到 torch_npu，请通过 -DTORCH_NPU_ROOT=<torch_npu 安装目录> 指定")
endif()
message(STATUS "TORCH_NPU_ROOT=${TORCH_NPU_ROOT}")

# AOTI 包加载路径会 dlopen libtorch_python.so（需要 Python 运行时符号），
# 纯 C++ 进程需链接 libtorch_python + libpython（仅符号解析，不运行 Python 代码）。
find_package(Python3 COMPONENTS Development REQUIRED)

# ---- 服务 ----
add_library(dlrm_infer_lib STATIC
  src/config.cpp
  src/golden_io.cpp
  src/model_loader.cpp
  src/inference_service.cpp
  src/precision_check.cpp
)
target_include_directories(dlrm_infer_lib PUBLIC
  src
  ${Python3_INCLUDE_DIRS}
  ${TORCH_INSTALL_PREFIX}/include
  ${TORCH_NPU_ROOT}/include
)
target_link_directories(dlrm_infer_lib PUBLIC
  ${TORCH_INSTALL_PREFIX}/lib
  ${TORCH_NPU_ROOT}/lib
)
# libpython 用 --no-as-needed 强制保留：本进程不直接引用 Python 符号，但运行时
# dlopen libtorch_python.so 需要它提供 Python C-API 符号（libtorch_npu→libtorch_python 链）。
target_link_libraries(dlrm_infer_lib PUBLIC "${TORCH_LIBRARIES}" torch_npu
                      -Wl,--no-as-needed ${Python3_LIBRARIES} -Wl,--as-needed)

add_executable(dlrm_infer_service src/main.cpp)
target_link_libraries(dlrm_infer_service PRIVATE dlrm_infer_lib)

# ---- 测试 ----
enable_testing()
add_executable(test_dlrm_infer tests/test_dlrm_infer.cpp)
target_link_libraries(test_dlrm_infer PRIVATE dlrm_infer_lib)
add_test(NAME golden_matches COMMAND test_dlrm_infer)
