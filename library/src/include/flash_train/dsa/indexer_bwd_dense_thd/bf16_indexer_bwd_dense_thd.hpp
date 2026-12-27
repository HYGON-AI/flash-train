// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_INDEXER_BWD_DENSE_THD_BF16_INDEXER_BWD_DENSE_THD_HPP_
#define FTRAIN_DSA_INDEXER_BWD_DENSE_THD_BF16_INDEXER_BWD_DENSE_THD_HPP_

#include <cstdint>

#include "flash_train/dsa/indexer_bwd_dense_thd.hpp"
#include "flash_train/dsa/indexer_bwd_dense/bf16_indexer_bwd_dense.hpp"

namespace ftrain {
namespace dsa {

bool bf16IndexerBwdDenseThdLaunchFits(int heads, int width, int columns, int queries);

bool bf16IndexerBwdDenseThdDenseMmacSupported();
void bf16IndexerBwdDenseThdZeroWorkspace(hipStream_t stream, void* memory, std::uint64_t bytes);
using Bf16IndexerBwdDenseThdLaunch = bool (*)(hipStream_t stream, const void* index_q, const void* weights,
                                              const void* index_k, const float* attn_score, const float* attn_l1norm,
                                              float* index_score, const float* index_lse, void* dq, void* dw, void* dk,
                                              float* dk_float, int* done_count, const int* cu_seqlens_q,
                                              const int* cu_seqlens_k, const int* q_causal_offsets, int total_q,
                                              int total_k, int max_seqlen_kv, int heads, int head_dim,
                                              int num_sequences, int ratio, float sm_scale, float loss_coeff,
                                              DenseIndexerGradLoss grad_loss);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<class Implementation, int WIDTH, bool HAS_PAIR, bool HAS_PROOF>
bool launchBf16IndexerBwdDenseThd(hipStream_t stream, const void* index_q, const void* weights, const void* index_k,
                                  const float* attn_score, const float* attn_l1norm, float* index_score,
                                  const float* index_lse, void* dq, void* dw, void* dk, float* dk_float,
                                  int* done_count, const int* cu_seqlens_q, const int* cu_seqlens_k,
                                  const int* q_causal_offsets, int total_q, int total_k, int max_seqlen_kv, int heads,
                                  int head_dim, int num_sequences, int ratio, float sm_scale, float loss_coeff,
                                  DenseIndexerGradLoss grad_loss);

// One dtype chain of the IndexerBwdDenseThd family: the ported packed-batch
// dense indexer backward with its FP32 dk accumulator and completion counter.
template<class Implementation>
class Bf16IndexerBwdDenseThdBase : public Primitive {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr bool kFused     = false;
    static constexpr bool kPair      = false;
    static constexpr bool kProof     = false;
    static constexpr bool kOrdered   = false;
    static constexpr bool kShortWide = false;
    static constexpr bool kTwoWave   = false;

    static const char* name() noexcept { return Implementation::kName; }

    static bool isApplicable(const IndexerBwdDenseThdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Bf16IndexerBwdDenseThdBase(const IndexerBwdDenseThdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    Bf16IndexerBwdDenseThdLaunch launch_ = nullptr;

    const void* index_q_       = nullptr;
    const void* weights_       = nullptr;
    const void* index_k_       = nullptr;
    const float* attn_score_   = nullptr;
    const float* attn_l1norm_  = nullptr;
    const float* index_lse_    = nullptr;
    const int* cu_seqlens_q_   = nullptr;
    const int* cu_seqlens_k_   = nullptr;
    const int* causal_offsets_ = nullptr;
    float* score_gradient_     = nullptr;
    void* dq_                  = nullptr;
    void* dw_                  = nullptr;
    void* dk_                  = nullptr;
    int total_q_               = 0;
    int total_k_               = 0;
    int max_seqlen_kv_         = 0;
    int heads_                 = 0;
    int head_dim_              = 0;
    int num_sequences_         = 0;
    int ratio_                 = 0;
    float sm_scale_            = 0.0F;
    float loss_coeff_          = 0.0F;
    DenseIndexerGradLoss grad_loss_;
    std::uint64_t workspace_bytes_   = 0;
    std::uint64_t dk_float_offset_   = 0;
    std::uint64_t done_count_offset_ = 0;
};

class Bf16IndexerBwdDenseThd final : public Bf16IndexerBwdDenseThdBase<Bf16IndexerBwdDenseThd> {
  public:
    using Bf16IndexerBwdDenseThdBase<Bf16IndexerBwdDenseThd>::Bf16IndexerBwdDenseThdBase;
    static constexpr const char* kName = "Bf16IndexerBwdDenseThd";
    static constexpr bool kFused       = true;
};

constexpr int kBf16IndexerBwdDenseThdOrderedQueryChunk = 128;

class Bf16IndexerBwdDenseThdOrdered final : public Bf16IndexerBwdDenseThdBase<Bf16IndexerBwdDenseThdOrdered> {
  public:
    using Bf16IndexerBwdDenseThdBase<Bf16IndexerBwdDenseThdOrdered>::Bf16IndexerBwdDenseThdBase;
    static constexpr const char* kName = "Bf16IndexerBwdDenseThdOrdered";
    static constexpr bool kOrdered     = true;
    static constexpr bool kFused       = true;
};

class Bf16IndexerBwdDenseThdShortWide final : public Bf16IndexerBwdDenseThdBase<Bf16IndexerBwdDenseThdShortWide> {
  public:
    using Bf16IndexerBwdDenseThdBase<Bf16IndexerBwdDenseThdShortWide>::Bf16IndexerBwdDenseThdBase;
    static constexpr const char* kName = "Bf16IndexerBwdDenseThdShortWide";
    static constexpr bool kShortWide   = true;
    static constexpr bool kOrdered     = true;
    static constexpr bool kFused       = true;
};

class Bf16IndexerBwdDenseThdTwoWave final : public Bf16IndexerBwdDenseThdBase<Bf16IndexerBwdDenseThdTwoWave> {
  public:
    using Bf16IndexerBwdDenseThdBase<Bf16IndexerBwdDenseThdTwoWave>::Bf16IndexerBwdDenseThdBase;
    static constexpr const char* kName = "Bf16IndexerBwdDenseThdTwoWave";
    static constexpr bool kTwoWave     = true;
};

class Bf16IndexerBwdDenseThdTwoWavePair final : public Bf16IndexerBwdDenseThdBase<Bf16IndexerBwdDenseThdTwoWavePair> {
  public:
    using Bf16IndexerBwdDenseThdBase<Bf16IndexerBwdDenseThdTwoWavePair>::Bf16IndexerBwdDenseThdBase;
    static constexpr const char* kName = "Bf16IndexerBwdDenseThdTwoWavePair";
    static constexpr bool kTwoWave     = true;
    static constexpr bool kPair        = true;
};

class Bf16IndexerBwdDenseThdWide final
    : public TypedIndexerBwdDenseWide<Bf16IndexerBwdDenseThdWide, IndexerBwdDenseThdProblem, FTRAIN_DATA_TYPE_BF16,
                                      false> {
  public:
    using TypedIndexerBwdDenseWide<Bf16IndexerBwdDenseThdWide, IndexerBwdDenseThdProblem, FTRAIN_DATA_TYPE_BF16,
                                   false>::TypedIndexerBwdDenseWide;
    static constexpr const char* kName = "Bf16IndexerBwdDenseThdWide";
};

class Bf16IndexerBwdDenseThdWideOrdered final
    : public TypedIndexerBwdDenseWide<Bf16IndexerBwdDenseThdWideOrdered, IndexerBwdDenseThdProblem,
                                      FTRAIN_DATA_TYPE_BF16, true> {
  public:
    using TypedIndexerBwdDenseWide<Bf16IndexerBwdDenseThdWideOrdered, IndexerBwdDenseThdProblem, FTRAIN_DATA_TYPE_BF16,
                                   true>::TypedIndexerBwdDenseWide;
    static constexpr const char* kName = "Bf16IndexerBwdDenseThdWideOrdered";
};

}  // namespace dsa
}  // namespace ftrain

#endif
