// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_fp16.h>

#include "compact_fwd_kernel.hpp"
#include "flash_train/primitive/hygon/thd_compressor_compact_fwd/fp16_thd_compressor_compact_fwd.hpp"

namespace ftrain {

void launchFp16ThdCompressorCompactFwd(const ThdCompressorCompactFwdLaunchArgs& args, FTrainStream stream) {
    launchThdCompressorCompactFwd<__half>(args, stream);
}

}  // namespace ftrain
