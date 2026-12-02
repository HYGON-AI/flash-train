// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <memory>

#include "flash_train/primitive/hygon/thd_compressor_compact_fwd/bf16_thd_compressor_compact_fwd.hpp"

namespace ftrain {

ThdCompressorCompactFwdLaunchArgs::ThdCompressorCompactFwdLaunchArgs(const ThdCompressorCompactFwdProblem& problem)
    : hidden(problem.getHidden()), halo(problem.getHalo()), cu_seqlens(problem.getCuSeqlens()),
      compact(problem.getCompact()), group_ids(problem.getGroupIds()), positions(problem.getPositions()),
      local_cu(problem.getLocalCu()), local_cu_comp(problem.getLocalCuComp()),
      global_cu_comp(problem.getGlobalCuComp()), num_sequences(problem.getNumSequences()),
      global_start(problem.getGlobalStart()), local_rows(problem.getLocalRows()), ratio(problem.getRatio()),
      compressor_halo(problem.getCompressorHalo()), halo_rows(problem.getHaloRows()), capacity(problem.getCapacity()),
      row_bytes(problem.getRowBytes()) {}

const char* Bf16ThdCompressorCompactFwd::getName() const noexcept { return "Bf16ThdCompressorCompactFwd"; }

std::unique_ptr<PrimitiveBase> Bf16ThdCompressorCompactFwd::clone() const {
    return std::make_unique<Bf16ThdCompressorCompactFwd>(*this);
}

Result Bf16ThdCompressorCompactFwd::isApplicable(const ThdCompressorCompactFwdProblem& problem,
                                                 const Constraints&) const {
    if (problem.getNumericType() != FTRAIN_NUMERIC_TYPE_BF16) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "THD layout precision does not match the primitive");
    }
    return Result{};
}

std::uint64_t Bf16ThdCompressorCompactFwd::getRequiredWorkspaceBytes() const noexcept { return 0; }

void Bf16ThdCompressorCompactFwd::configure(const ThdCompressorCompactFwdProblem& problem) { args_.emplace(problem); }

void Bf16ThdCompressorCompactFwd::executeImpl(const Resources& resources) {
    launchBf16ThdCompressorCompactFwd(*args_, resources.getStream());
}

}  // namespace ftrain
