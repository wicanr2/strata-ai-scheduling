# strata-gemma4：Gemma 4 E4B（System 2 底座）文字部分的 CUDA 引擎。
# 獨立專案：`cmake -S engine/src/gemma4 -B build-gemma4 -DCMAKE_CUDA_ARCHITECTURES=89`；或在 engine 樹內以 -DSTRATA_BUILD_GEMMA4=ON 建置。
cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 89)
endif()
project(strata_gemma4 LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
get_filename_component(_g4_engine "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
find_package(CUDAToolkit REQUIRED)

# 不開 fast-math：sincosf、tanhf、expf 要完整精度，數值才對得上 HF 的 FP32 前向
add_library(gemma4_core STATIC gemma4_model.cpp gemma4_kernels.cu)
target_include_directories(gemma4_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${_g4_engine}/include)
target_link_libraries(gemma4_core PUBLIC CUDA::cudart)
target_compile_options(gemma4_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(strata-gemma4 gemma4_main.cpp)
target_link_libraries(strata-gemma4 PRIVATE gemma4_core)
