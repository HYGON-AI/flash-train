// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/thd_compressor_compact_fwd/bf16_thd_compressor_compact_fwd.hpp"

namespace ftrain {
namespace dsa {

ThdCompressorCompactFwdLaunchArgs::ThdCompressorCompactFwdLaunchArgs(const ThdCompressorCompactFwdProblem& problem)
    : hidden(problem.getHidden()), halo(problem.getHalo()), cu_seqlens(problem.getCuSeqlens()),
      compact(problem.getCompact()), group_ids(problem.getGroupIds()), positions(problem.getPositions()),
      local_cu(problem.getLocalCu()), local_cu_comp(problem.getLocalCuComp()),
      global_cu_comp(problem.getGlobalCuComp()), num_sequences(problem.getNumSequences()),
      global_start(problem.getGlobalStart()), local_rows(problem.getLocalRows()), ratio(problem.getRatio()),
      compressor_halo(problem.getCompressorHalo()), halo_rows(problem.getHaloRows()), capacity(problem.getCapacity()),
      row_bytes(problem.getRowBytes()) {}

bool Bf16ThdCompressorCompactFwd::isApplicable(const ThdCompressorCompactFwdProblem& problem) {
    if (problem.getHiddenDataType() != FTRAIN_DATA_TYPE_BF16) { return false; }
    return true;
}

std::uint64_t Bf16ThdCompressorCompactFwd::getRequiredWorkspaceBytes() const noexcept { return 0; }

Bf16ThdCompressorCompactFwd::Bf16ThdCompressorCompactFwd(const ThdCompressorCompactFwdProblem& problem) {
    args_.emplace(problem);
}

void Bf16ThdCompressorCompactFwd::execute(void*, uint64_t, hipStream_t stream) const {
    launchBf16ThdCompressorCompactFwd(*args_, stream);
}

}  // namespace dsa
}  // namespace ftrain
