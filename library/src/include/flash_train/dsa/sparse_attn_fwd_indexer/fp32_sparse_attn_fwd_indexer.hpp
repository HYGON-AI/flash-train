// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_SPARSE_ATTN_FWD_INDEXER_FP32_SPARSE_ATTN_FWD_INDEXER_HPP_
#define FTRAIN_DSA_SPARSE_ATTN_FWD_INDEXER_FP32_SPARSE_ATTN_FWD_INDEXER_HPP_

#include <cstdint>

#include "flash_train/dsa/sparse_attn_fwd_indexer.hpp"

namespace ftrain {
namespace dsa {

bool fp32SparseAttnFwdIndexerLaunchFits(int width, int columns);

bool fp32SparseAttnFwdIndexerSparseAttnFusedSupported();
using Fp32SparseAttnFwdIndexerLaunch = bool (*)(hipStream_t stream, const void* q, const void* kv,
                                                const float* attn_sink, const int* topk_indices, void* out,
                                                float* max_logits, float* lse, float* lse_indexer,
                                                const int* topk_length, int indexer_topk, int tokens, int heads,
                                                int head_dim, int value_dim, int kv_tokens, int selection_width,
                                                float softmax_scale);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<int WIDTH>
bool launchFp32SparseAttnFwdIndexer(hipStream_t stream, const void* q, const void* kv, const float* attn_sink,
                                    const int* topk_indices, void* out, float* max_logits, float* lse,
                                    float* lse_indexer, const int* topk_length, int indexer_topk, int tokens, int heads,
                                    int head_dim, int value_dim, int kv_tokens, int selection_width,
                                    float softmax_scale);

// One dtype chain of the SparseAttnFwdIndexer family: the ported fused MMAC
// sparse attention forward with the indexer statistics, no workspace.
class Fp32SparseAttnFwdIndexer final : public Primitive {
  public:
    static const char* name() noexcept { return "Fp32SparseAttnFwdIndexer"; }

    static bool isApplicable(const SparseAttnFwdIndexerProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Fp32SparseAttnFwdIndexer(const SparseAttnFwdIndexerProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    Fp32SparseAttnFwdIndexerLaunch launch_ = nullptr;

    const void* q_           = nullptr;
    const void* kv_          = nullptr;
    const float* attn_sink_  = nullptr;
    const int* topk_indices_ = nullptr;
    const int* topk_length_  = nullptr;
    void* out_               = nullptr;
    float* max_logits_       = nullptr;
    float* lse_              = nullptr;
    float* lse_indexer_      = nullptr;
    int indexer_topk_        = 0;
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
