# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.29)

set(FTRAIN_LIB_VERSION_FILE "${CMAKE_CURRENT_SOURCE_DIR}/../VERSION.txt")
set_property(
  DIRECTORY
  APPEND
  PROPERTY CMAKE_CONFIGURE_DEPENDS "${FTRAIN_LIB_VERSION_FILE}")
file(STRINGS "${FTRAIN_LIB_VERSION_FILE}" FTRAIN_LIB_PROJECT_VERSION LIMIT_COUNT 1)
project(
  flash-train
  VERSION ${FTRAIN_LIB_PROJECT_VERSION}
  LANGUAGES CXX)

list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/flash-train-vars.cmake")

if(NOT FTRAIN_PLATFORM_HYGON_HIP)
  message(FATAL_ERROR "Must enable one of options 'FTRAIN_PLATFORM_HYGON_HIP'")
endif()

# An unset build type silently compiles without optimization; default to
# Release unless the caller picks a type.
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if(FTRAIN_BUILD_SHARED_LIBS)
  set(FTRAIN_LIBRARY_TYPE SHARED)
else()
  set(FTRAIN_LIBRARY_TYPE STATIC)
endif()
list(PREPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
set(FTRAIN_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/flash_train")
# set(CMAKE_SKIP_RPATH True)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(FTRAIN_PLATFORM_HYGON_HIP)
  set(CMAKE_HIP_ARCHITECTURES "${FTRAIN_HYGON_HIP_ARCHS}")
  enable_language(HIP)
  set(CMAKE_HIP_STANDARD 17)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  set(CMAKE_HIP_EXTENSIONS OFF)
  set(CMAKE_HIP_VISIBILITY_PRESET hidden)
  find_package(hip CONFIG REQUIRED)
  find_package(ROCTX MODULE REQUIRED)
endif()

find_package(Threads REQUIRED)

configure_file("${PROJECT_SOURCE_DIR}/include/flash_train/control.h.in"
               "${PROJECT_BINARY_DIR}/include/flash_train/control.h" @ONLY)
configure_file("${PROJECT_SOURCE_DIR}/include/flash_train/version.h.in"
               "${PROJECT_BINARY_DIR}/include/flash_train/version.h" @ONLY)

add_subdirectory(src)

if(FTRAIN_BUILD_TESTS)
  enable_testing()

  if(NOT TARGET GTest::gtest)
    include(FetchContent)
    FetchContent_Declare(
      googletest
      URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz
      URL_HASH
        SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE EXCLUDE_FROM_ALL)
    FetchContent_MakeAvailable(googletest)

    if(FTRAIN_PLATFORM_HYGON_HIP)
      foreach(ftrain_gtest_target IN ITEMS gtest gtest_main gmock gmock_main)
        target_compile_options(${ftrain_gtest_target}
                               PRIVATE -Wno-return-type-void-func)
      endforeach()
    endif()
  endif()
  add_subdirectory(tests)
endif()

if(FTRAIN_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()

if(FTRAIN_BUILD_WHEEL)
  add_subdirectory(python)
endif()

# Auto install according to developer configurations. A wheel build
# (FTRAIN_BUILD_WHEEL, set by pyproject or derived from a framework
# binding) keeps the C SDK rules off: the wheel is collected from whatever
# install rules exist, so only the python/ rules may fire there.
if(FTRAIN_INSTALL AND NOT FTRAIN_BUILD_WHEEL)
  include("${PROJECT_SOURCE_DIR}/cmake/flash_trainInstall.cmake")
endif()
