cmake_minimum_required(VERSION 3.18)
project(ascend_prof CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- 采集插件库 ----
add_library(ascend_prof SHARED
  src/config_output.cpp
  src/config_parse.cpp
  src/config_perf.cpp
  src/config_util.cpp
  src/logger.cpp
  src/profiler_manager.cpp
  src/profiling_control.cpp
  src/window_controller.cpp
  src/control_server.cpp
)
target_include_directories(ascend_prof PUBLIC include PRIVATE src include/ascend_prof)
target_compile_options(ascend_prof PRIVATE -Wall -Wextra -Werror)

# ---- 单测（可选，无需 NPU） ----
include(CTest)
if(BUILD_TESTING)
  include(FetchContent)
  FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.14.0
  )
  FetchContent_MakeAvailable(googletest)
  add_executable(test_config tests/test_config.cpp src/config_output.cpp src/config_parse.cpp src/config_perf.cpp src/config_util.cpp)
  target_include_directories(test_config PRIVATE include src)
  target_link_libraries(test_config PRIVATE GTest::gtest_main pthread)
  add_test(NAME config COMMAND test_config)

  add_executable(test_logger tests/test_logger.cpp src/logger.cpp src/config_output.cpp src/config_parse.cpp src/config_perf.cpp src/config_util.cpp)
  target_include_directories(test_logger PRIVATE include src)
  target_link_libraries(test_logger PRIVATE GTest::gtest_main pthread)
  add_test(NAME logger COMMAND test_logger)

  add_executable(test_state_machine
    tests/test_state_machine.cpp
    src/profiler_manager.cpp
    src/profiling_control.cpp
    src/window_controller.cpp
    src/config_output.cpp
    src/config_parse.cpp
    src/config_perf.cpp
    src/config_util.cpp
    src/logger.cpp
  )
  target_include_directories(test_state_machine PRIVATE include src include/ascend_prof tests)
  target_link_libraries(test_state_machine PRIVATE GTest::gtest_main pthread)
  add_test(NAME state_machine COMMAND test_state_machine)

  add_executable(test_control_server
    tests/test_control_server.cpp
    src/control_server.cpp
    src/profiler_manager.cpp
    src/profiling_control.cpp
    src/window_controller.cpp
    src/config_output.cpp
    src/config_parse.cpp
    src/config_perf.cpp
    src/config_util.cpp
    src/logger.cpp
  )
  target_include_directories(test_control_server PRIVATE include src include/ascend_prof tests)
  target_link_libraries(test_control_server PRIVATE GTest::gtest_main pthread)
  add_test(NAME control_server COMMAND test_control_server)
endif()
