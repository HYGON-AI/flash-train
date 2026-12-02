// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <memory>

#include "flash_train/primitive/hygon/thd_attention_indices/int32_thd_attention_indices.hpp"

namespace ftrain {

ThdAttentionIndicesLaunchArgs::ThdAttentionIndicesLaunchArgs(const ThdAttentionIndicesProblem& problem)
    : indices{problem.getCuSeqlens(),
              problem.getCuUnpadded(),
              problem.getCuCompressed(),
              problem.getCompressedTopk(),
              problem.getSeqToRankRow(),
              problem.getIndices(),
              problem.getTopkLength(),
              problem.getPhysicalRows(),
              problem.getPaddingMask(),
              problem.getWindowIndices(),
              problem.getNumSequences(),
              problem.getGlobalStart(),
              problem.getWindowHalo(),
              problem.getWindowSize(),
              problem.getRatio(),
              problem.getCompressedWidth(),
              problem.getSequenceMajorRows(),
              problem.getCompressedRows(),
              problem.getCompressedBase(),
              problem.getTotalWidth(),
              problem.getCompressedIsSequenceMajor(),
              problem.getCompressedTopkIsPhysical(),
              problem.getMaskPaddingRows()},
      local_rows(problem.getLocalRows()), for_indexer_loss(problem.getForIndexerLoss()) {}

const char* Int32ThdAttentionIndices::getName() const noexcept { return "Int32ThdAttentionIndices"; }

std::unique_ptr<PrimitiveBase> Int32ThdAttentionIndices::clone() const {
    return std::make_unique<Int32ThdAttentionIndices>(*this);
}

Result Int32ThdAttentionIndices::isApplicable(const ThdAttentionIndicesProblem& problem, const Constraints&) const {
    if (problem.getInt64Prefix()) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "THD layout precision does not match the primitive");
    }
    return Result{};
}

std::uint64_t Int32ThdAttentionIndices::getRequiredWorkspaceBytes() const noexcept { return 0; }

void Int32ThdAttentionIndices::configure(const ThdAttentionIndicesProblem& problem) { args_.emplace(problem); }

void Int32ThdAttentionIndices::executeImpl(const Resources& resources) {
    launchInt32ThdAttentionIndices(*args_, resources.getStream());
}

}  // namespace ftrain
