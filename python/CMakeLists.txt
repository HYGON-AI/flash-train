# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.29)

project(flash-train-python LANGUAGES CXX)

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/flash-train-python-vars.cmake")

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

if(FTRAIN_PYTHON_BUILD_TORCH)
  add_subdirectory(torch)
endif()
