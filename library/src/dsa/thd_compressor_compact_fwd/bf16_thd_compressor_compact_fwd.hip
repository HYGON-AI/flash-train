// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_bf16.h>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/thd_compressor_compact_fwd/compact_fwd_kernel.hpp"
#include "flash_train/dsa/thd_compressor_compact_fwd/bf16_thd_compressor_compact_fwd.hpp"

namespace ftrain {
namespace dsa {

void launchBf16ThdCompressorCompactFwd(const ThdCompressorCompactFwdLaunchArgs& args, hipStream_t stream) {
    launchThdCompressorCompactFwd<__hip_bfloat16>(args, stream);
}

}  // namespace dsa
}  // namespace ftrain
