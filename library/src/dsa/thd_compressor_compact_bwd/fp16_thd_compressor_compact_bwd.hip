// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_fp16.h>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/thd_compressor_compact_bwd/compact_bwd_kernel.hpp"
#include "flash_train/dsa/thd_compressor_compact_bwd/fp16_thd_compressor_compact_bwd.hpp"

namespace ftrain {
namespace dsa {

void launchFp16ThdCompressorCompactBwd(const ThdCompressorCompactBwdLaunchArgs& args, hipStream_t stream) {
    launchThdCompressorCompactBwd<__half>(args, stream);
}

}  // namespace dsa
}  // namespace ftrain
