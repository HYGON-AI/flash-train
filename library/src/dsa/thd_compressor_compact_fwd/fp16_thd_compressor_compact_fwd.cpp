// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/thd_compressor_compact_fwd/fp16_thd_compressor_compact_fwd.hpp"

namespace ftrain {
namespace dsa {

bool Fp16ThdCompressorCompactFwd::isApplicable(const ThdCompressorCompactFwdProblem& problem) {
    if (problem.getHiddenDataType() != FTRAIN_DATA_TYPE_FP16) { return false; }
    return true;
}

std::uint64_t Fp16ThdCompressorCompactFwd::getRequiredWorkspaceBytes() const noexcept { return 0; }

Fp16ThdCompressorCompactFwd::Fp16ThdCompressorCompactFwd(const ThdCompressorCompactFwdProblem& problem) {
    args_.emplace(problem);
}

void Fp16ThdCompressorCompactFwd::execute(void*, uint64_t, hipStream_t stream) const {
    launchFp16ThdCompressorCompactFwd(*args_, stream);
}

}  // namespace dsa
}  // namespace ftrain
