# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.29)

project(flash-train-python LANGUAGES CXX)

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

find_package(flash-train CONFIG REQUIRED)
find_package(pybind11 3.0 CONFIG REQUIRED)
find_package(Torch CONFIG REQUIRED)

# TorchConfig on HCU declares no torch_python target.
find_library(FTRAIN_TORCH_PYTHON_LIBRARY torch_python
             HINTS "${TORCH_INSTALL_PREFIX}/lib" REQUIRED)

get_target_property(FTRAIN_SDK_LIBRARY_TYPE flash-train::flash_train TYPE)

pybind11_add_module(flash_train_torch torch/flash_train_torch.cpp torch/moe.cpp)
# The HCU torch wheel ships no C10CUDAConfig.cmake.h header.
target_compile_definitions(flash_train_torch
                           PRIVATE C10_CUDA_NO_CMAKE_CONFIGURE_FILE)
# HCU torch pulls in glog, and with it libunwind, ahead of libgcc_s. When Python
# does not load libgcc_s itself, a C++ exception raised through the module
# aborts the process; linking libgcc_s first keeps unwinding on libgcc.
target_link_options(
  flash_train_torch PRIVATE "LINKER:--push-state,--no-as-needed" "-lgcc_s"
  "LINKER:--pop-state")
target_link_libraries(
  flash_train_torch PRIVATE flash-train::flash_train torch
                            "${FTRAIN_TORCH_PYTHON_LIBRARY}")

install(TARGETS flash_train_torch LIBRARY DESTINATION flash_train/pytorch)

if(FTRAIN_SDK_LIBRARY_TYPE STREQUAL "SHARED_LIBRARY")
  install(FILES "$<TARGET_FILE:flash-train::flash_train>"
          DESTINATION flash_train)
endif()
