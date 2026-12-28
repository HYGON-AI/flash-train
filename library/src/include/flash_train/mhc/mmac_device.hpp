// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_MMAC_DEVICE_HPP_
#define FTRAIN_MHC_MMAC_DEVICE_HPP_

#include <cstdint>
#include <string_view>

// Whether the device code is built for an architecture that has the MMAC path the mHC kernels take.
#if defined(__gfx92a__) || defined(__gfx936__) || defined(__gfx938__) || defined(__gfx946__) || defined(__gfx948__)
#    define FTRAIN_MHC_SUPPORTED_DEVICE 1
#else
#    define FTRAIN_MHC_SUPPORTED_DEVICE 0
#endif

namespace ftrain {
namespace mhc {

// Whether arch, a gcnArchName up to its first ':', is one the MMAC path runs on.
inline bool supportsArchitecture(std::string_view arch) noexcept {
    return arch == "gfx92a" || arch == "gfx936" || arch == "gfx938" || arch == "gfx946" || arch == "gfx948";
}

}  // namespace mhc
}  // namespace ftrain

#endif
