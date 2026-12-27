// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_SPARSE_ATTN_FWD_INDEXER_GENERIC_SPARSE_ATTN_FWD_INDEXER_HPP_
#define FTRAIN_DSA_SPARSE_ATTN_FWD_INDEXER_GENERIC_SPARSE_ATTN_FWD_INDEXER_HPP_

#include <cstdint>

#include "flash_train/dsa/sparse_attn_fwd_indexer.hpp"

namespace ftrain {
namespace dsa {

// The sparse attention forward with indexer outputs for any problem whose q, kv and out it can read: a
// plain kernel with one wave per (token, head) pair walking the selected entries, in 64-bit offsets. A
// Plan takes it first, before the finds add theirs.
class GenericSparseAttnFwdIndexer final : public Primitive {
  public:
    static const char* name() { return "GenericSparseAttnFwdIndexer"; }

    // Whether q, kv and out are each in FP32, FP16 or BF16. The value dimension is at most the value
    // columns a wave's lanes accumulate: 1024.
    static bool isApplicable(const SparseAttnFwdIndexerProblem& problem);

    explicit GenericSparseAttnFwdIndexer(const SparseAttnFwdIndexerProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const void* q_;
    const void* kv_;
    const float* attn_sink_;
    const int* topk_indices_;
    const int* topk_length_;
    void* out_;
    float* lse_;
    float* max_logits_;
    float* lse_indexer_;
    uint64_t tokens_;
    uint64_t heads_;
    uint64_t head_dim_;
    uint64_t value_dim_;
    uint64_t kv_tokens_;
    uint64_t selection_width_;
    uint64_t indexer_topk_;
    float scale_;
    FTrainDataType query_type_;
    FTrainDataType kv_type_;
    FTrainDataType out_type_;
    uint64_t rows_;
};

}  // namespace dsa
}  // namespace ftrain

#endif
