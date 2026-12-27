// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/thd_compressor_compact_bwd/bf16_thd_compressor_compact_bwd.hpp"

namespace ftrain {
namespace dsa {

ThdCompressorCompactBwdLaunchArgs::ThdCompressorCompactBwdLaunchArgs(const ThdCompressorCompactBwdProblem& problem)
    : grad_compact(problem.getGradCompact()), cu_seqlens(problem.getCuSeqlens()), grad_hidden(problem.getGradHidden()),
      grad_halo(problem.getGradHalo()), num_sequences(problem.getNumSequences()),
      global_start(problem.getGlobalStart()), local_rows(problem.getLocalRows()), ratio(problem.getRatio()),
      compressor_halo(problem.getCompressorHalo()), halo_rows(problem.getHaloRows()), capacity(problem.getCapacity()),
      row_bytes(problem.getRowBytes()) {}

bool Bf16ThdCompressorCompactBwd::isApplicable(const ThdCompressorCompactBwdProblem& problem) {
    if (problem.getGradCompactDataType() != FTRAIN_DATA_TYPE_BF16) { return false; }
    return true;
}

std::uint64_t Bf16ThdCompressorCompactBwd::getRequiredWorkspaceBytes() const noexcept { return 0; }

Bf16ThdCompressorCompactBwd::Bf16ThdCompressorCompactBwd(const ThdCompressorCompactBwdProblem& problem) {
    args_.emplace(problem);
}

void Bf16ThdCompressorCompactBwd::execute(void*, uint64_t, hipStream_t stream) const {
    launchBf16ThdCompressorCompactBwd(*args_, stream);
}

}  // namespace dsa
}  // namespace ftrain
