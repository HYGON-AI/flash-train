# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# Each test file an executable with the support's main, the generic Primitive against the host references and
# the other Primitives against it; ctest runs the executables one at a time, each on the devices alone.

foreach(FTRAIN_GROUP IN ITEMS dsa mhc gdn kda)
    file(GLOB FTRAIN_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${FTRAIN_GROUP}/*.cpp")
    foreach(FTRAIN_SOURCE IN LISTS FTRAIN_SOURCES)
        get_filename_component(FTRAIN_NAME "${FTRAIN_SOURCE}" NAME_WE)
        set(FTRAIN_TARGET flash_train_test_${FTRAIN_GROUP}_${FTRAIN_NAME})
        add_executable(${FTRAIN_TARGET} "${FTRAIN_SOURCE}" support/test_main.cpp)
        target_link_libraries(${FTRAIN_TARGET} PRIVATE flash_train hip::host GTest::gtest)
        target_include_directories(${FTRAIN_TARGET} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/support")
        target_compile_options(${FTRAIN_TARGET} PRIVATE -Wall -Wextra)
        add_test(NAME "${FTRAIN_GROUP}.${FTRAIN_NAME}" COMMAND ${FTRAIN_TARGET})
        set_tests_properties(
            "${FTRAIN_GROUP}.${FTRAIN_NAME}"
            PROPERTIES LABELS "${FTRAIN_GROUP}"
                       RESOURCE_LOCK hip_devices
                       TIMEOUT 3000
                       ENVIRONMENT "FTRAIN_SKIP_FINDS=1")
    endforeach()
endforeach()
