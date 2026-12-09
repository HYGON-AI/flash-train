# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.29)

project(das-train-ops-python LANGUAGES CXX)

# An unset build type silently compiles without optimization; default to Release
# unless the caller picks a type.
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE
      Release
      CACHE STRING "Build type" FORCE)
endif()
# Torch 2.14 headers require C++20.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# DTK's clang ships no clang-scan-deps for C++20 module scanning.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

find_package(das-train-ops CONFIG REQUIRED)
find_package(pybind11 3.0 CONFIG REQUIRED)
find_package(Torch CONFIG REQUIRED)

# TorchConfig on HCU declares no torch_python target.
find_library(DASTOPS_TORCH_PYTHON_LIBRARY torch_python
             HINTS "${TORCH_INSTALL_PREFIX}/lib" REQUIRED)

get_target_property(DASTOPS_SDK_LIBRARY_TYPE das-train-ops::das_train_ops TYPE)

pybind11_add_module(das_train_ops_torch torch/das_train_ops_torch.cpp
                    torch/moe.cpp)
# The HCU torch wheel ships no C10CUDAConfig.cmake.h header.
target_compile_definitions(das_train_ops_torch
                           PRIVATE C10_CUDA_NO_CMAKE_CONFIGURE_FILE)
# HCU torch pulls in glog, and with it libunwind, ahead of libgcc_s. When Python
# does not load libgcc_s itself, a C++ exception raised through the module
# aborts the process; linking libgcc_s first keeps unwinding on libgcc.
target_link_options(
  das_train_ops_torch PRIVATE "LINKER:--push-state,--no-as-needed" "-lgcc_s"
  "LINKER:--pop-state")
target_link_libraries(
  das_train_ops_torch PRIVATE das-train-ops::das_train_ops torch
                              "${DASTOPS_TORCH_PYTHON_LIBRARY}")

install(TARGETS das_train_ops_torch LIBRARY DESTINATION das_train_ops/pytorch)

if(DASTOPS_SDK_LIBRARY_TYPE STREQUAL "SHARED_LIBRARY")
  install(FILES "$<TARGET_FILE:das-train-ops::das_train_ops>"
          DESTINATION das_train_ops)
endif()
