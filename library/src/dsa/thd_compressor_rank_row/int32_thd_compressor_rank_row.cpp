// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/thd_compressor_rank_row/int32_thd_compressor_rank_row.hpp"

namespace ftrain {
namespace dsa {

ThdCompressorRankRowLaunchArgs::ThdCompressorRankRowLaunchArgs(const ThdCompressorRankRowProblem& problem)
    : cu_seqlens(problem.getCuSeqlens()), cu_seqlens_comp(problem.getCuSeqlensComp()), rank_rows(problem.getRankRows()),
      num_sequences(problem.getNumSequences()), local_rows(problem.getLocalRows()), cp_size(problem.getCpSize()),
      ratio(problem.getRatio()), compressor_halo(problem.getCompressorHalo()), capacity(problem.getCapacity()),
      mapped_rows(problem.getMappedRows()) {}

bool Int32ThdCompressorRankRow::isApplicable([[maybe_unused]] const ThdCompressorRankRowProblem& problem) {
    return true;
}

std::uint64_t Int32ThdCompressorRankRow::getRequiredWorkspaceBytes() const noexcept { return 0; }

Int32ThdCompressorRankRow::Int32ThdCompressorRankRow(const ThdCompressorRankRowProblem& problem) {
    args_.emplace(problem);
}

void Int32ThdCompressorRankRow::execute(void*, uint64_t, hipStream_t stream) const {
    launchThdCompressorRankRow(*args_, stream);
}

}  // namespace dsa
}  // namespace ftrain
