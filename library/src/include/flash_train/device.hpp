// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DEVICE_HPP_
#define FTRAIN_DEVICE_HPP_

#include <cstddef>
#include <string>

namespace ftrain {

// One HIP device and what a support rule reads of it.
struct Device final {
    // The device's index.
    int id = -1;

    // The device's gcnArchName up to its first ':', such as "gfx938".
    std::string arch;

    // The device's shared memory per block in bytes.
    std::size_t shared_memory = 0;
};

// The calling thread's current device at the time of the call, one object per device read once.
// Throws Exception with FTRAIN_STATUS_INTERNAL_ERROR when a HIP call fails or the process has no
// such device.
const Device& currentDevice();

}  // namespace ftrain

#endif
