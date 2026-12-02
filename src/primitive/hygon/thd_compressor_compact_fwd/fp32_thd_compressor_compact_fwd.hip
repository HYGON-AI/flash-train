// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "compact_fwd_kernel.hpp"
#include "flash_train/primitive/hygon/thd_compressor_compact_fwd/fp32_thd_compressor_compact_fwd.hpp"

namespace ftrain {

void launchFp32ThdCompressorCompactFwd(const ThdCompressorCompactFwdLaunchArgs& args, FTrainStream stream) {
    launchThdCompressorCompactFwd<float>(args, stream);
}

}  // namespace ftrain
