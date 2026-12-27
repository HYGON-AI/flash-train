// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/thd_attention_indices/int32_thd_attention_indices.hpp"

namespace ftrain {
namespace dsa {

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

bool Int32ThdAttentionIndices::isApplicable(const ThdAttentionIndicesProblem& problem) {
    if (problem.getInt64Prefix()) { return false; }
    return true;
}

std::uint64_t Int32ThdAttentionIndices::getRequiredWorkspaceBytes() const noexcept { return 0; }

Int32ThdAttentionIndices::Int32ThdAttentionIndices(const ThdAttentionIndicesProblem& problem) {
    args_.emplace(problem);
}

void Int32ThdAttentionIndices::execute(void*, uint64_t, hipStream_t stream) const {
    launchInt32ThdAttentionIndices(*args_, stream);
}

}  // namespace dsa
}  // namespace ftrain
