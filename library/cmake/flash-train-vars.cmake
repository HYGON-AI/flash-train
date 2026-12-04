# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

option(FTRAIN_BUILD_SHARED_LIBS "Build flash-train as a shared library" ON)
option(
  FTRAIN_GEN_SDK_INSTALL_RULES
  "Generate install rules for the C SDK (library, headers and CMake package files)"
  OFF)
option(FTRAIN_BUILD_TESTS "Build flash-train tests" OFF)
option(FTRAIN_PLATFORM_HYGON_HIP "flash-train for hygon hip platform" OFF)
set(FTRAIN_HYGON_HIP_ARCHS
    "gfx936;gfx938;gfx946"
    CACHE STRING "Hygon hip architectures built by the library")
