// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "compact_bwd_kernel.hpp"
#include "flash_train/primitive/hygon/thd_compressor_compact_bwd/fp32_thd_compressor_compact_bwd.hpp"

namespace ftrain {

void launchFp32ThdCompressorCompactBwd(const ThdCompressorCompactBwdLaunchArgs& args, FTrainStream stream) {
    launchThdCompressorCompactBwd<float>(args, stream);
}

}  // namespace ftrain
