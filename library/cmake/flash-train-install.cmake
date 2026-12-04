# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
set(FTRAIN_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/flash-train")
set(FTRAIN_BINARY_CMAKEDIR "${PROJECT_BINARY_DIR}/cmake/flash-train")
install(
  TARGETS flash_train
  EXPORT flash-train-targets
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" COMPONENT Runtime
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
          COMPONENT Runtime
          NAMELINK_COMPONENT Development
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
          COMPONENT Development
          FILE_SET HEADERS
          DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
          COMPONENT Development)

configure_package_config_file(
  "${PROJECT_SOURCE_DIR}/cmake/flash-train-config.cmake.in"
  "${FTRAIN_BINARY_CMAKEDIR}/flash-train-config.cmake"
  INSTALL_DESTINATION "${FTRAIN_INSTALL_CMAKEDIR}")

write_basic_package_version_file(
  "${FTRAIN_BINARY_CMAKEDIR}/flash-train-config-version.cmake"
  VERSION "${PROJECT_VERSION}"
  COMPATIBILITY "SameMajorVersion")

install(
  EXPORT flash-train-targets
  FILE flash-train-targets.cmake
  NAMESPACE flash-train::
  DESTINATION "${FTRAIN_INSTALL_CMAKEDIR}"
  COMPONENT Development)

install(
  FILES "${FTRAIN_BINARY_CMAKEDIR}/flash-train-config.cmake"
        "${FTRAIN_BINARY_CMAKEDIR}/flash-train-config-version.cmake"
  DESTINATION "${FTRAIN_INSTALL_CMAKEDIR}"
  COMPONENT Development)

if(FTRAIN_PLATFORM_HYGON_HIP AND NOT FTRAIN_BUILD_SHARED_LIBS)
  install(
    FILES "${PROJECT_SOURCE_DIR}/cmake/FindROCTX.cmake"
    DESTINATION "${FTRAIN_INSTALL_CMAKEDIR}"
    COMPONENT Development)
endif()
