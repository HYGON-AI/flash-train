# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# The C SDK's root: the library, its installation and its tests. The HIP sources build with DTK's aicc.
cmake_minimum_required(VERSION 3.29)

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../VERSION.txt" FTRAIN_PROJECT_VERSION)
string(STRIP "${FTRAIN_PROJECT_VERSION}" FTRAIN_PROJECT_VERSION)

# The compilers, before project() enables the languages: the HIP one is DTK's aicc, and the C++ one the
# clang beside it, which links HIP's offload code. A caller's -D choice stands.
if(NOT CMAKE_HIP_COMPILER)
    find_program(
        CMAKE_HIP_COMPILER
        NAMES aicc
        HINTS "$ENV{FTRAIN_AICC}" "$ENV{DTK_ROOT}/bin" "$ENV{ROCM_PATH}/bin" /opt/dtk*/bin
        REQUIRED)
endif()
get_filename_component(FTRAIN_DTK_BIN "${CMAKE_HIP_COMPILER}" DIRECTORY)
if(NOT CMAKE_CXX_COMPILER)
    find_program(
        CMAKE_CXX_COMPILER
        NAMES clang++
        HINTS "${FTRAIN_DTK_BIN}/../aillvm/bin"
        NO_DEFAULT_PATH
        REQUIRED)
endif()
get_filename_component(FTRAIN_DTK_ROOT "${FTRAIN_DTK_BIN}" DIRECTORY)

# The architectures the sources outside a gfx936/ or gfx938/ directory build for. gfx946 needs a DTK with
# its device library, which 26.10 lacks: FTRAIN_HCU_ARCHS names gfx936;gfx938 there.
set(FTRAIN_HCU_ARCHS
    "gfx936;gfx938;gfx946"
    CACHE STRING "Hygon architectures the sources outside a gfx936/ or gfx938/ directory build for")
set(CMAKE_HIP_ARCHITECTURES "${FTRAIN_HCU_ARCHS}")

project(
    flash_train
    VERSION ${FTRAIN_PROJECT_VERSION}
    LANGUAGES CXX HIP)

option(FTRAIN_BUILD_SHARED_LIBS "Build flash_train as a shared library" ON)
option(FTRAIN_INSTALL "Generate installation rules" ${PROJECT_IS_TOP_LEVEL})
option(FTRAIN_BUILD_TESTS "Build flash_train tests" OFF)
mark_as_advanced(FTRAIN_INSTALL)

include(GNUInstallDirs)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE
        Release
        CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/lib)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
list(PREPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
set(FTRAIN_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/flash_train")
# The package's files in the build tree, at the paths they are installed to.
set(FTRAIN_BUILD_CMAKEDIR "${PROJECT_BINARY_DIR}/${FTRAIN_INSTALL_CMAKEDIR}")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(CMAKE_HIP_VISIBILITY_PRESET hidden)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

find_package(hip CONFIG REQUIRED HINTS "${FTRAIN_DTK_ROOT}")

configure_file("${PROJECT_SOURCE_DIR}/include/flash_train/control.h.in"
               "${PROJECT_BINARY_DIR}/include/flash_train/control.h" @ONLY)
configure_file("${PROJECT_SOURCE_DIR}/include/flash_train/version.h.in"
               "${PROJECT_BINARY_DIR}/include/flash_train/version.h" @ONLY)

# The sources: every host source and every kernel source of the tree. A kernel source under gfx936/ or
# gfx938/ builds for its own architecture whatever FTRAIN_HCU_ARCHS holds; its wrapper is a host source.
file(GLOB_RECURSE FTRAIN_HOSTS CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/src/*.cpp")
file(GLOB_RECURSE FTRAIN_KERNELS CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/src/*.hip")
file(GLOB_RECURSE FTRAIN_GFX936_KERNELS CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/src/*/gfx936/*.hip")
file(GLOB_RECURSE FTRAIN_GFX938_KERNELS CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/src/*/gfx938/*.hip")
list(REMOVE_ITEM FTRAIN_KERNELS ${FTRAIN_GFX936_KERNELS} ${FTRAIN_GFX938_KERNELS})
file(GLOB_RECURSE FTRAIN_PUBLIC_HEADERS CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/include/flash_train/*.h")

if(FTRAIN_BUILD_SHARED_LIBS)
    set(FTRAIN_LIBRARY_TYPE SHARED)
else()
    set(FTRAIN_LIBRARY_TYPE STATIC)
endif()

# The kernels under a gfx936/ or gfx938/ directory, each in an object library of its own architecture: the
# library's other HIP sources build for FTRAIN_HCU_ARCHS.
foreach(FTRAIN_ARCH IN ITEMS gfx936 gfx938)
    string(TOUPPER "${FTRAIN_ARCH}" FTRAIN_ARCH_UPPER)
    if(FTRAIN_${FTRAIN_ARCH_UPPER}_KERNELS)
        add_library(flash_train_${FTRAIN_ARCH}_kernels OBJECT ${FTRAIN_${FTRAIN_ARCH_UPPER}_KERNELS})
        set_target_properties(
            flash_train_${FTRAIN_ARCH}_kernels PROPERTIES HIP_ARCHITECTURES "${FTRAIN_ARCH}"
                                                         POSITION_INDEPENDENT_CODE ON)
        target_link_libraries(flash_train_${FTRAIN_ARCH}_kernels PRIVATE hip::host)
        list(APPEND FTRAIN_ARCH_OBJECTS $<TARGET_OBJECTS:flash_train_${FTRAIN_ARCH}_kernels>)
    endif()
endforeach()

add_library(
    flash_train ${FTRAIN_LIBRARY_TYPE}
    ${FTRAIN_HOSTS}
    ${FTRAIN_KERNELS}
    ${FTRAIN_ARCH_OBJECTS}
    ${FTRAIN_PUBLIC_HEADERS})
add_library(flash_train::flash_train ALIAS flash_train)
# The host sources of the GDN records include their kernels' headers from the architecture directories.
target_include_directories(
    flash_train
    PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
           $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>
           $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src/include>
           $<INSTALL_INTERFACE:include>
    PRIVATE ${PROJECT_SOURCE_DIR}/src/gdn ${PROJECT_SOURCE_DIR}/src/gdn2)
target_link_libraries(flash_train PUBLIC hip::host)
set_target_properties(flash_train PROPERTIES CXX_VISIBILITY_PRESET hidden HIP_VISIBILITY_PRESET hidden)
if(NOT FTRAIN_BUILD_SHARED_LIBS)
    target_compile_definitions(flash_train PUBLIC FTRAIN_STATIC)
endif()

# The register allocation options for the BF16 sparse attention backward: without them the backend gives
# up on the file's inline assembly.
set(FTRAIN_SPARSE_BWD_REGALLOC -mllvm -enable-num-vgprs-768=true -mllvm -max-vgprs=256)
if(gfx938 IN_LIST FTRAIN_HCU_ARCHS)
    list(APPEND FTRAIN_SPARSE_BWD_REGALLOC -mllvm -lcr-max-depth=1 -mllvm -exhaustive-register-search=false)
endif()
set_source_files_properties(
    "${PROJECT_SOURCE_DIR}/src/dsa/sparse_attn_bwd/bf16_sparse_attn_bwd.hip"
    PROPERTIES COMPILE_OPTIONS "${FTRAIN_SPARSE_BWD_REGALLOC}")

if(FTRAIN_INSTALL)
    include("${PROJECT_SOURCE_DIR}/cmake/flash_trainInstall.cmake")
    # The build tree is a package too, before any install: a consumer finds it with the build directory as a
    # prefix, as it would an installed one.
    export(EXPORT flash_trainTargets FILE "${FTRAIN_BUILD_CMAKEDIR}/flash_trainTargets.cmake" NAMESPACE flash_train::)
endif()

if(FTRAIN_BUILD_TESTS)
    enable_testing()
    if(NOT TARGET GTest::gtest)
        find_package(GTest QUIET)
        if(NOT GTest_FOUND)
            include(FetchContent)
            FetchContent_Declare(
                googletest
                URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz
                URL_HASH
                    SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c
                DOWNLOAD_EXTRACT_TIMESTAMP TRUE EXCLUDE_FROM_ALL)
            FetchContent_MakeAvailable(googletest)
        endif()
    endif()
    add_subdirectory(tests)
endif()
