cmake_minimum_required(VERSION 3.18)
project(ascend_prof CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 采集插件库
add_library(ascend_prof SHARED
  src/config_output.cpp
  src/config_parse.cpp
  src/config_perf.cpp
  src/config_util.cpp
)
target_include_directories(ascend_prof PUBLIC include PRIVATE src)
target_compile_options(ascend_prof PRIVATE -Wall -Wextra -Werror)
