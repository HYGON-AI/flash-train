// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_SPARSE_ATTN_TARGET_GENERIC_SPARSE_ATTN_TARGET_HPP_
#define FTRAIN_DSA_SPARSE_ATTN_TARGET_GENERIC_SPARSE_ATTN_TARGET_HPP_

#include <cstdint>

#include "flash_train/dsa/sparse_attn_target.hpp"

namespace ftrain {
namespace dsa {

// The sparse attention target for any problem whose q and k it can read: a plain kernel with one wave
// per selected entry, the block then dividing the row by its sum, in 64-bit offsets. A Plan takes it
// first, before the finds add theirs.
class GenericSparseAttnTarget final : public Primitive {
  public:
    static const char* name() { return "GenericSparseAttnTarget"; }

    // Whether q and k are each in FP32, FP16 or BF16.
    static bool isApplicable(const SparseAttnTargetProblem& problem);

    explicit GenericSparseAttnTarget(const SparseAttnTargetProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const void* q_;
    const void* k_;
    const float* lse_;
    const int* topk_indices_;
    float* target_;
    uint64_t batch_;
    uint64_t query_length_;
    uint64_t key_length_;
    uint64_t heads_;
    uint64_t head_dim_;
    uint64_t selection_width_;
    float scale_;
    bool topk_indices_global_;
    FTrainDataType query_type_;
    FTrainDataType key_type_;
    uint64_t rows_;
};

}  // namespace dsa
}  // namespace ftrain

#endif
