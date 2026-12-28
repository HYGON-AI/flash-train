// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_INDEXER_TOPK_GENERIC_INDEXER_TOPK_HPP_
#define FTRAIN_DSA_INDEXER_TOPK_GENERIC_INDEXER_TOPK_HPP_

#include <cstdint>

#include "flash_train/dsa/indexer_topk.hpp"

namespace ftrain {
namespace dsa {

// The Indexer top-K for any problem the constructor takes: a plain kernel with a block to a row, which
// counts the ranks' bits from the top down to find the row's taken-th greatest value, then lists the
// selection, by score when the call asks for values and by column otherwise. A Plan takes it first,
// before the finds add theirs.
class GenericIndexerTopK final : public Primitive {
  public:
    static const char* name() { return "GenericIndexerTopK"; }

    // Takes every problem: the constructor has required FP32 of the scores and INT32 of the rest.
    static bool isApplicable(const IndexerTopKProblem& problem);

    explicit GenericIndexerTopK(const IndexerTopKProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const float* input_;
    const int32_t* seq_lens_;
    int32_t* out_indices_;
    float* out_values_;
    uint64_t num_rows_;
    uint64_t num_columns_;
    uint64_t top_k_;
    uint64_t num_sequences_;
    uint64_t next_n_;
};

}  // namespace dsa
}  // namespace ftrain

#endif
