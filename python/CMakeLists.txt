# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# The torch binding layer's root: the extension module on the flash_train SDK, the package it is installed
# into, and the layer's tests. The SDK is found as a CMake package: where FTRAIN_ROOT, CMAKE_PREFIX_PATH or
# flash_train_DIR names, else in the build tree of the sibling library/ directory. scikit-build-core builds
# the wheel from these rules with ../build-python as the build directory, as cmake -S python -B
# build-python does by hand.

cmake_minimum_required(VERSION 3.29)

# Torch 2.14's headers need C++20 and a compiler that takes them with the DTK's: DTK's aicc, the SDK's HIP
# compiler. A caller's -D choice stands.
if(NOT CMAKE_CXX_COMPILER)
    find_program(
        CMAKE_CXX_COMPILER
        NAMES aicc
        HINTS "$ENV{FTRAIN_AICC}" "$ENV{DTK_ROOT}/bin" "$ENV{ROCM_PATH}/bin" /opt/dtk*/bin
        REQUIRED)
endif()

project(flash_train_python LANGUAGES CXX)

option(FTRAIN_PYTHON_BUILD_TESTS "Build the torch binding layer's tests" ${PROJECT_IS_TOP_LEVEL})

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE
        Release
        CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/lib)
# Torch 2.14 headers require C++20.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# DTK's clang ships no clang-scan-deps for C++20 module scanning.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# The SDK: FTRAIN_ROOT names an installed prefix or a build tree, as CMAKE_PREFIX_PATH and flash_train_DIR
# do, searched before the build tree of the sibling library/ directory, which stands otherwise.
if(NOT "$ENV{FTRAIN_ROOT}" STREQUAL "")
    list(PREPEND CMAKE_PREFIX_PATH "$ENV{FTRAIN_ROOT}")
endif()
find_package(flash_train CONFIG QUIET HINTS "${CMAKE_CURRENT_SOURCE_DIR}/../build")
if(NOT flash_train_FOUND)
    message(
        FATAL_ERROR
            "flash_train, the C SDK, was not found. Build it first (cmake -S library -B build and cmake --build "
            "build, from the project's root), or name where it is with FTRAIN_ROOT, CMAKE_PREFIX_PATH or "
            "flash_train_DIR.")
endif()

# Torch's and pybind11's CMake packages come from the Python the package is built for: beside each module,
# where its wheel put them; Torch_DIR and pybind11_DIR, when given, stand.
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
if(NOT Torch_DIR)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c
                "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'share', 'cmake'))"
        OUTPUT_VARIABLE FTRAIN_TORCH_CMAKE_PREFIX
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY)
    list(APPEND CMAKE_PREFIX_PATH "${FTRAIN_TORCH_CMAKE_PREFIX}")
endif()
if(NOT pybind11_DIR)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE FTRAIN_PYBIND11_CMAKE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY)
    list(APPEND CMAKE_PREFIX_PATH "${FTRAIN_PYBIND11_CMAKE_DIR}")
endif()
find_package(Torch REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

# Omit system gflags/glog exported by Torch's c10 target from this binding.
if(TARGET c10)
    get_target_property(FTRAIN_C10_LINK_LIBRARIES c10 INTERFACE_LINK_LIBRARIES)
    if(FTRAIN_C10_LINK_LIBRARIES)
        list(REMOVE_ITEM FTRAIN_C10_LINK_LIBRARIES gflags glog::glog)
        set_target_properties(c10 PROPERTIES INTERFACE_LINK_LIBRARIES "${FTRAIN_C10_LINK_LIBRARIES}")
    endif()
endif()

# This HCU TorchConfig defines no torch_python imported target.
find_library(FTRAIN_TORCH_PYTHON_LIBRARY torch_python HINTS "${TORCH_INSTALL_PREFIX}/lib" REQUIRED)

pybind11_add_module(
    flash_train_torch
    torch/src/dsa.cpp
    torch/src/error.cpp
    torch/src/flash_train_torch.cpp
    torch/src/gdn.cpp
    torch/src/kda.cpp
    torch/src/mhc.cpp)
target_include_directories(flash_train_torch PRIVATE torch/include)
target_compile_definitions(flash_train_torch PRIVATE C10_CUDA_NO_CMAKE_CONFIGURE_FILE)
# The HCU torch exports glog, which drags libunwind in as a direct dependency of this module, ahead of
# libgcc_s. Under a Python that does not load libgcc_s itself (e.g. the /usr/local Python 3.12 of the dtk2610
# Megatron images) the module's _Unwind_Resume then binds to libunwind while libstdc++'s personality routine
# uses libgcc, and every C++ exception (TORCH_CHECK) aborts the process instead of raising. Naming libgcc_s
# first keeps the whole unwind on libgcc.
target_link_options(flash_train_torch PRIVATE "LINKER:--push-state,--no-as-needed" "-lgcc_s"
                    "LINKER:--pop-state")
target_link_libraries(flash_train_torch PRIVATE flash_train::flash_train torch
                                                   "${FTRAIN_TORCH_PYTHON_LIBRARY}")

# scikit-build-core collects the wheel from these rules. The package's root holds libflash_train.so, which
# flash_train/__init__.py loads before the extension is imported.
install(TARGETS flash_train_torch LIBRARY DESTINATION flash_train)
install(FILES $<TARGET_FILE:flash_train::flash_train> DESTINATION flash_train)
install(DIRECTORY flash_train/
        DESTINATION flash_train
        FILES_MATCHING
        PATTERN "*.py"
        PATTERN "py.typed"
        PATTERN "__pycache__" EXCLUDE)
# The license goes into the wheel's metadata directory: scikit-build-core's own globs reach python/ only.
if(SKBUILD_METADATA_DIR)
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../LICENSE.txt" DESTINATION "${SKBUILD_METADATA_DIR}/licenses")
endif()

if(FTRAIN_PYTHON_BUILD_TESTS)
    enable_testing()

    # The package as the tests import it: the extension and the SDK's library staged whenever the module is
    # built, and the Python sources on every build, all below the build directory.
    set(FTRAIN_TEST_PACKAGE "${PROJECT_BINARY_DIR}/package")
    add_custom_command(
        TARGET flash_train_torch
        POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "${FTRAIN_TEST_PACKAGE}/flash_train"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:flash_train_torch>
                "${FTRAIN_TEST_PACKAGE}/flash_train"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:flash_train::flash_train>
                "${FTRAIN_TEST_PACKAGE}/flash_train"
        COMMENT "Staging the flash_train binaries for the tests"
        VERBATIM)
    add_custom_target(
        flash_train_test_sources ALL
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/flash_train"
                "${FTRAIN_TEST_PACKAGE}/flash_train"
        COMMENT "Staging the flash_train Python sources for the tests"
        VERBATIM)
    add_dependencies(flash_train_test_sources flash_train_torch)

    add_test(NAME flash_train.pytorch
             COMMAND "${Python3_EXECUTABLE}" -m pytest -q -p no:cacheprovider
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/pytorch")
    set_tests_properties(
        flash_train.pytorch
        PROPERTIES LABELS "python"
                   RESOURCE_LOCK hip_devices
                   TIMEOUT 3000
                   WORKING_DIRECTORY "${PROJECT_BINARY_DIR}"
                   ENVIRONMENT_MODIFICATION "PYTHONPATH=path_list_prepend:${FTRAIN_TEST_PACKAGE}")
endif()
