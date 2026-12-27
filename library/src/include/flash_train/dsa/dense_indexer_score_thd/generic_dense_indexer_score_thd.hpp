// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_DENSE_INDEXER_SCORE_THD_GENERIC_DENSE_INDEXER_SCORE_THD_HPP_
#define FTRAIN_DSA_DENSE_INDEXER_SCORE_THD_GENERIC_DENSE_INDEXER_SCORE_THD_HPP_

#include <cstdint>

#include "flash_train/dsa/dense_indexer_score_thd.hpp"

namespace ftrain {
namespace dsa {

// The THD dense indexer score for any problem whose q, k and w it can read: a plain kernel with one
// wave per score, then one block per row reducing its scores into the denominator, in 64-bit offsets. A
// Plan takes it first, before the finds add theirs.
class GenericDenseIndexerScoreThd final : public Primitive {
  public:
    static const char* name() { return "GenericDenseIndexerScoreThd"; }

    // Whether q, k and w are each in FP32, FP16 or BF16.
    static bool isApplicable(const DenseIndexerScoreThdProblem& problem);

    explicit GenericDenseIndexerScoreThd(const DenseIndexerScoreThdProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const void* q_;
    const void* k_;
    const void* w_;
    const int* cu_seqlens_q_;
    const int* cu_seqlens_kv_;
    const int* q_causal_offsets_;
    float* out_;
    float* denom_;
    uint64_t total_k_;
    uint64_t score_stride_;
    uint64_t sequences_;
    uint64_t heads_;
    uint64_t head_dim_;
    uint64_t ratio_;
    float scale_;
    FTrainDataType query_type_;
    FTrainDataType key_type_;
    FTrainDataType weights_type_;
    uint64_t rows_;
};

}  // namespace dsa
}  // namespace ftrain

#endif
