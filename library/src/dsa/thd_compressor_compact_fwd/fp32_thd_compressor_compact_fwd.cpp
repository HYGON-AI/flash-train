// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/thd_compressor_compact_fwd/fp32_thd_compressor_compact_fwd.hpp"

namespace ftrain {
namespace dsa {

bool Fp32ThdCompressorCompactFwd::isApplicable(const ThdCompressorCompactFwdProblem& problem) {
    if (problem.getHiddenDataType() != FTRAIN_DATA_TYPE_FP32) { return false; }
    return true;
}

std::uint64_t Fp32ThdCompressorCompactFwd::getRequiredWorkspaceBytes() const noexcept { return 0; }

Fp32ThdCompressorCompactFwd::Fp32ThdCompressorCompactFwd(const ThdCompressorCompactFwdProblem& problem) {
    args_.emplace(problem);
}

void Fp32ThdCompressorCompactFwd::execute(void*, uint64_t, hipStream_t stream) const {
    launchFp32ThdCompressorCompactFwd(*args_, stream);
}

}  // namespace dsa
}  // namespace ftrain
