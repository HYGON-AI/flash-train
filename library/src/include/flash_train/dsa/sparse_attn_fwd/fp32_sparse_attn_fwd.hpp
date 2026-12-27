// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_SPARSE_ATTN_FWD_FP32_SPARSE_ATTN_FWD_HPP_
#define FTRAIN_DSA_SPARSE_ATTN_FWD_FP32_SPARSE_ATTN_FWD_HPP_

#include <cstdint>

#include "flash_train/dsa/sparse_attn_fwd.hpp"

namespace ftrain {
namespace dsa {

bool fp32SparseAttnFwdLaunchFits(int width, int columns);

bool fp32SparseAttnFwdSparseAttnFusedSupported();
using Fp32SparseAttnFwdLaunch = bool (*)(hipStream_t stream, const void* q, const void* kv, const float* attn_sink,
                                         const int* topk_indices, void* out, float* lse, const int* topk_length,
                                         int tokens, int heads, int head_dim, int value_dim, int kv_tokens,
                                         int selection_width, float softmax_scale);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<int WIDTH>
bool launchFp32SparseAttnFwd(hipStream_t stream, const void* q, const void* kv, const float* attn_sink,
                             const int* topk_indices, void* out, float* lse, const int* topk_length, int tokens,
                             int heads, int head_dim, int value_dim, int kv_tokens, int selection_width,
                             float softmax_scale);

// One dtype chain of the SparseAttnFwd family: the ported fused MMAC sparse
// attention forward, no workspace.
class Fp32SparseAttnFwd final : public Primitive {
  public:
    static const char* name() noexcept { return "Fp32SparseAttnFwd"; }

    static bool isApplicable(const SparseAttnFwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Fp32SparseAttnFwd(const SparseAttnFwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    Fp32SparseAttnFwdLaunch launch_ = nullptr;

    const void* q_           = nullptr;
    const void* kv_          = nullptr;
    const float* attn_sink_  = nullptr;
    const int* topk_indices_ = nullptr;
    const int* topk_length_  = nullptr;
    void* out_               = nullptr;
    float* lse_              = nullptr;
    int tokens_              = 0;
    int heads_               = 0;
    int head_dim_            = 0;
    int value_dim_           = 0;
    int kv_tokens_           = 0;
    int selection_width_     = 0;
    float softmax_scale_     = 0.0F;
};

}  // namespace dsa
}  // namespace ftrain

#endif
