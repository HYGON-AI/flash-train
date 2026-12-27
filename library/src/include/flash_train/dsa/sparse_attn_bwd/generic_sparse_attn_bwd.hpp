// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_SPARSE_ATTN_BWD_GENERIC_SPARSE_ATTN_BWD_HPP_
#define FTRAIN_DSA_SPARSE_ATTN_BWD_GENERIC_SPARSE_ATTN_BWD_HPP_

#include <cstdint>

#include "flash_train/dsa/sparse_attn_bwd.hpp"

namespace ftrain {
namespace dsa {

// The sparse attention backward for any problem whose q, kv and dout it can read: a plain kernel with
// one wave per (token, head) pair walking the selected entries twice for dq, one with a wave per head
// for dsink, and one whose waves gather single kv rows' gradients in a fixed order for dkv, all in
// 64-bit offsets and bitwise reproducible. A Plan takes it first, before the finds add theirs.
class GenericSparseAttnBwd final : public Primitive {
  public:
    static const char* name() { return "GenericSparseAttnBwd"; }

    // Whether q, kv and dout are each in FP32, FP16 or BF16. dq is in q's dtype, dkv in kv's and dout
    // in out's. The head dimension is at most the head columns a wave's lanes accumulate: 1024.
    static bool isApplicable(const SparseAttnBwdProblem& problem);

    explicit GenericSparseAttnBwd(const SparseAttnBwdProblem& problem);

    // The bytes of workspace execute reads for the call.
    uint64_t getRequiredWorkspaceBytes() const override;

    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const void* q_;
    const void* kv_;
    const void* dout_;
    const float* lse_;
    const float* attn_sink_;
    const int* topk_indices_;
    const int* topk_length_;
    void* dq_;
    void* dkv_;
    float* dsink_;
    uint64_t tokens_;
    uint64_t heads_;
    uint64_t head_dim_;
    uint64_t value_dim_;
    uint64_t kv_tokens_;
    uint64_t selection_width_;
    uint64_t pairs_;
    float scale_;
    FTrainDataType query_type_;
    FTrainDataType kv_type_;
    FTrainDataType out_type_;
    uint64_t workspace_bytes_;
};

}  // namespace dsa
}  // namespace ftrain

#endif
