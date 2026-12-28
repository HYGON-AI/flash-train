# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# The package: the library with the public headers, and a CMake package that finds it as flash_train::flash_train.
# The package's files are generated below the build directory at the paths they are installed to, so the build
# tree serves as a prefix before any install.

include(CMakePackageConfigHelpers)

install(
  TARGETS flash_train
  EXPORT flash_trainTargets
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" COMPONENT Runtime
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT Runtime
          NAMELINK_COMPONENT Development
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT Development)
install(
  DIRECTORY "${PROJECT_SOURCE_DIR}/include/flash_train"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  COMPONENT Development
  FILES_MATCHING PATTERN "*.h")
install(
  FILES "${PROJECT_BINARY_DIR}/include/flash_train/control.h"
        "${PROJECT_BINARY_DIR}/include/flash_train/version.h"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/flash_train"
  COMPONENT Development)

configure_package_config_file("${PROJECT_SOURCE_DIR}/cmake/flash_trainConfig.cmake.in"
                               "${FTRAIN_BUILD_CMAKEDIR}/flash_trainConfig.cmake"
                               INSTALL_DESTINATION "${FTRAIN_INSTALL_CMAKEDIR}")

write_basic_package_version_file("${FTRAIN_BUILD_CMAKEDIR}/flash_trainConfigVersion.cmake"
                                 VERSION "${PROJECT_VERSION}" COMPATIBILITY "SameMajorVersion")

install(
  EXPORT flash_trainTargets
  FILE flash_trainTargets.cmake
  NAMESPACE flash_train::
  DESTINATION "${FTRAIN_INSTALL_CMAKEDIR}"
  COMPONENT Development)

install(
  FILES "${FTRAIN_BUILD_CMAKEDIR}/flash_trainConfig.cmake"
        "${FTRAIN_BUILD_CMAKEDIR}/flash_trainConfigVersion.cmake"
  DESTINATION "${FTRAIN_INSTALL_CMAKEDIR}"
  COMPONENT Development)
