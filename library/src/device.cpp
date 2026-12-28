// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <hip/hip_runtime_api.h>

#include "flash_train/error.hpp"
#include "flash_train/device.hpp"

namespace ftrain {
namespace {

// The device at index id.
Device readDevice(int id) {
    hipDeviceProp_t properties{};
    FTRAIN_CHECK_HIP(hipGetDeviceProperties, &properties, id);
    int bytes = 0;
    FTRAIN_CHECK_HIP(hipDeviceGetAttribute, &bytes, hipDeviceAttributeMaxSharedMemoryPerBlock, id);
    int per_processor = 0;
    FTRAIN_CHECK_HIP(hipDeviceGetAttribute, &per_processor, hipDeviceAttributeMaxSharedMemoryPerMultiprocessor, id);
    const std::string name = properties.gcnArchName;
    return Device{id,
                  name.substr(0, name.find(':')),
                  static_cast<std::size_t>(bytes),
                  static_cast<std::size_t>(per_processor),
                  static_cast<std::uint64_t>(properties.maxGridSize[0])};
}

// Every HIP device by index.
std::vector<Device> readDevices() {
    int count = 0;
    FTRAIN_CHECK_HIP(hipGetDeviceCount, &count);
    std::vector<Device> list;
    list.reserve(static_cast<std::size_t>(count));
    for (int id = 0; id < count; ++id) { list.push_back(readDevice(id)); }
    return list;
}

// Every HIP device by index, each read once: devices do not change while the process runs.
const std::vector<Device>& devices() {
    static const std::vector<Device> table = readDevices();
    return table;
}

}  // namespace

const Device& currentDevice() {
    int id                           = 0;
    const std::vector<Device>& table = devices();
    FTRAIN_CHECK_HIP(hipGetDevice, &id);
    FTRAIN_REQUIRE(id >= 0 && static_cast<std::size_t>(id) < table.size(),
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "%s: HIP device %d does not exist (%zu devices in the process)",
                   __func__,
                   id,
                   table.size());
    return table[static_cast<std::size_t>(id)];
}

}  // namespace ftrain
