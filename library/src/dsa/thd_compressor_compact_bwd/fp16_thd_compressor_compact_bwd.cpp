// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/thd_compressor_compact_bwd/fp16_thd_compressor_compact_bwd.hpp"

namespace ftrain {
namespace dsa {

bool Fp16ThdCompressorCompactBwd::isApplicable(const ThdCompressorCompactBwdProblem& problem) {
    if (problem.getGradCompactDataType() != FTRAIN_DATA_TYPE_FP16) { return false; }
    return true;
}

std::uint64_t Fp16ThdCompressorCompactBwd::getRequiredWorkspaceBytes() const noexcept { return 0; }

Fp16ThdCompressorCompactBwd::Fp16ThdCompressorCompactBwd(const ThdCompressorCompactBwdProblem& problem) {
    args_.emplace(problem);
}

void Fp16ThdCompressorCompactBwd::execute(void*, uint64_t, hipStream_t stream) const {
    launchFp16ThdCompressorCompactBwd(*args_, stream);
}

}  // namespace dsa
}  // namespace ftrain
