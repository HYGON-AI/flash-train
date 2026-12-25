// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_MMAC_DEVICE_HPP_
#define FTRAIN_DSA_MMAC_DEVICE_HPP_

// Whether the device code is built for an architecture that has the MMAC path the DSA kernels take.
#if defined(__gfx92a__) || defined(__gfx936__) || defined(__gfx938__) || defined(__gfx946__) || defined(__gfx948__)
#    define FTRAIN_DSA_SUPPORTED_DEVICE 1
#else
#    define FTRAIN_DSA_SUPPORTED_DEVICE 0
#endif

#endif
