// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_fp16.h>

#include "compact_bwd_kernel.hpp"
#include "flash_train/primitive/hygon/thd_compressor_compact_bwd/fp16_thd_compressor_compact_bwd.hpp"

namespace ftrain {

void launchFp16ThdCompressorCompactBwd(const ThdCompressorCompactBwdLaunchArgs& args, FTrainStream stream) {
    launchThdCompressorCompactBwd<__half>(args, stream);
}

}  // namespace ftrain
