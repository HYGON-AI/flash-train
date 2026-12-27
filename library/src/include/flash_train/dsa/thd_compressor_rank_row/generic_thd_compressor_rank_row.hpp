// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_THD_COMPRESSOR_RANK_ROW_GENERIC_THD_COMPRESSOR_RANK_ROW_HPP_
#define FTRAIN_DSA_THD_COMPRESSOR_RANK_ROW_GENERIC_THD_COMPRESSOR_RANK_ROW_HPP_

#include <cstdint>

#include "flash_train/dsa/thd_compressor_rank_row.hpp"

namespace ftrain {
namespace dsa {

// The THD compressor rank map for any problem the constructor takes: a plain kernel with one thread to
// a compressed row, which finds the row's sequence and its group as develop's kernel does, in a binary
// search and a division. A Plan takes it first, before the finds add theirs.
class GenericThdCompressorRankRow final : public Primitive {
  public:
    static const char* name() { return "GenericThdCompressorRankRow"; }

    // Takes every problem: the constructor has required every buffer in INT32 and bounded every extent.
    static bool isApplicable(const ThdCompressorRankRowProblem& problem);

    explicit GenericThdCompressorRankRow(const ThdCompressorRankRowProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const int32_t* cu_seqlens_;
    const int32_t* cu_seqlens_comp_;
    int32_t* rank_rows_;
    int num_sequences_;
    int local_rows_;
    int cp_size_;
    int ratio_;
    int compressor_halo_;
    int capacity_;
    int mapped_rows_;
};

}  // namespace dsa
}  // namespace ftrain

#endif
