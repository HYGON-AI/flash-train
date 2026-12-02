// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <memory>

#include "flash_train/primitive/hygon/thd_compressor_rank_row/int32_thd_compressor_rank_row.hpp"

namespace ftrain {

ThdCompressorRankRowLaunchArgs::ThdCompressorRankRowLaunchArgs(const ThdCompressorRankRowProblem& problem)
    : cu_seqlens(problem.getCuSeqlens()), cu_seqlens_comp(problem.getCuSeqlensComp()), rank_rows(problem.getRankRows()),
      num_sequences(problem.getNumSequences()), local_rows(problem.getLocalRows()), cp_size(problem.getCpSize()),
      ratio(problem.getRatio()), compressor_halo(problem.getCompressorHalo()), capacity(problem.getCapacity()),
      mapped_rows(problem.getMappedRows()) {}

const char* Int32ThdCompressorRankRow::getName() const noexcept { return "Int32ThdCompressorRankRow"; }

std::unique_ptr<PrimitiveBase> Int32ThdCompressorRankRow::clone() const {
    return std::make_unique<Int32ThdCompressorRankRow>(*this);
}

Result Int32ThdCompressorRankRow::isApplicable(const ThdCompressorRankRowProblem&, const Constraints&) const {
    return Result{};
}

std::uint64_t Int32ThdCompressorRankRow::getRequiredWorkspaceBytes() const noexcept { return 0; }

void Int32ThdCompressorRankRow::configure(const ThdCompressorRankRowProblem& problem) { args_.emplace(problem); }

void Int32ThdCompressorRankRow::executeImpl(const Resources& resources) {
    launchThdCompressorRankRow(*args_, resources.getStream());
}

}  // namespace ftrain
