// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <memory>

#include "flash_train/primitive/hygon/thd_compressor_compact_bwd/bf16_thd_compressor_compact_bwd.hpp"

namespace ftrain {

ThdCompressorCompactBwdLaunchArgs::ThdCompressorCompactBwdLaunchArgs(const ThdCompressorCompactBwdProblem& problem)
    : grad_compact(problem.getGradCompact()), cu_seqlens(problem.getCuSeqlens()), grad_hidden(problem.getGradHidden()),
      grad_halo(problem.getGradHalo()), num_sequences(problem.getNumSequences()),
      global_start(problem.getGlobalStart()), local_rows(problem.getLocalRows()), ratio(problem.getRatio()),
      compressor_halo(problem.getCompressorHalo()), halo_rows(problem.getHaloRows()), capacity(problem.getCapacity()),
      row_bytes(problem.getRowBytes()) {}

const char* Bf16ThdCompressorCompactBwd::getName() const noexcept { return "Bf16ThdCompressorCompactBwd"; }

std::unique_ptr<PrimitiveBase> Bf16ThdCompressorCompactBwd::clone() const {
    return std::make_unique<Bf16ThdCompressorCompactBwd>(*this);
}

Result Bf16ThdCompressorCompactBwd::isApplicable(const ThdCompressorCompactBwdProblem& problem,
                                                 const Constraints&) const {
    if (problem.getNumericType() != FTRAIN_NUMERIC_TYPE_BF16) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "THD layout precision does not match the primitive");
    }
    return Result{};
}

std::uint64_t Bf16ThdCompressorCompactBwd::getRequiredWorkspaceBytes() const noexcept { return 0; }

void Bf16ThdCompressorCompactBwd::configure(const ThdCompressorCompactBwdProblem& problem) { args_.emplace(problem); }

void Bf16ThdCompressorCompactBwd::executeImpl(const Resources& resources) {
    launchBf16ThdCompressorCompactBwd(*args_, resources.getStream());
}

}  // namespace ftrain
