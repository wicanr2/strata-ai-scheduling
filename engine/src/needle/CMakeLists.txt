# strata-needle：Needle 3 工具呼叫模型的 CPU 引擎，權重直接 mmap 出貨的 .cact。
# 獨立專案：`cmake -S engine/src/needle -B build-needle`；或在 engine 樹內以 -DSTRATA_BUILD_NEEDLE=ON 建置。
cmake_minimum_required(VERSION 3.18)
project(strata_needle LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
get_filename_component(_needle_engine "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
find_package(Threads REQUIRED)

# System 1 共用的 CPU dense 運算（GEMM 含 CQ 權重、RoPE、因果注意力）
if(NOT TARGET strata_cpu_dense)
  add_library(strata_cpu_dense STATIC ${_needle_engine}/src/kernels/cpu/dense.cpp)
  target_include_directories(strata_cpu_dense PUBLIC ${_needle_engine}/include)
  target_link_libraries(strata_cpu_dense PUBLIC Threads::Threads)
endif()

add_library(needle_core STATIC needle_model.cpp)
target_include_directories(needle_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${_needle_engine}/include)
target_link_libraries(needle_core PUBLIC strata_cpu_dense)

add_executable(strata-needle needle_main.cpp)
target_link_libraries(strata-needle PRIVATE needle_core)
