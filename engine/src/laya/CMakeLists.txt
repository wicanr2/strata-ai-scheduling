# strata-laya：Laya 決策模型（ModernBERT／mmBERT 編碼器＋決策頭）的 CPU 引擎。
# 獨立專案：`cmake -S engine/src/laya -B build-laya`；或在 engine 樹內以 -DSTRATA_BUILD_LAYA=ON 建置。
cmake_minimum_required(VERSION 3.18)
project(strata_laya LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
get_filename_component(_laya_engine "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
find_package(Threads REQUIRED)

# System 1 共用的 CPU dense 運算（GEMM、LayerNorm、RoPE、雙向注意力）
if(NOT TARGET strata_cpu_dense)
  add_library(strata_cpu_dense STATIC ${_laya_engine}/src/kernels/cpu/dense.cpp)
  target_include_directories(strata_cpu_dense PUBLIC ${_laya_engine}/include)
  target_link_libraries(strata_cpu_dense PUBLIC Threads::Threads)
endif()

add_library(laya_core STATIC laya_model.cpp)
target_include_directories(laya_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${_laya_engine}/include)
target_link_libraries(laya_core PUBLIC strata_cpu_dense)

add_executable(strata-laya laya_main.cpp)
target_link_libraries(strata-laya PRIVATE laya_core)

# dense.cpp 的打包 GEMM 與分塊注意力的單元測試
add_executable(strata-dense-test ${_laya_engine}/src/kernels/cpu/dense_fast_test.cpp)
target_link_libraries(strata-dense-test PRIVATE strata_cpu_dense)
