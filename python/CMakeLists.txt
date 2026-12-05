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
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(das-train-ops CONFIG REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

get_target_property(DASTOPS_SDK_LIBRARY_TYPE das-train-ops::das_train_ops TYPE)

pybind11_add_module(das_train_ops_torch torch/das_train_ops_torch.cpp
                    torch/moe.cpp)
target_link_libraries(das_train_ops_torch PRIVATE das-train-ops::das_train_ops)

install(TARGETS das_train_ops_torch LIBRARY DESTINATION das_train_ops/pytorch)

if(DASTOPS_SDK_LIBRARY_TYPE STREQUAL "SHARED_LIBRARY")
  install(FILES "$<TARGET_FILE:das-train-ops::das_train_ops>"
          DESTINATION das_train_ops)
endif()
