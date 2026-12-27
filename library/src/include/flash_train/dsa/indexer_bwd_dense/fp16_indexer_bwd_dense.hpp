// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_INDEXER_BWD_DENSE_FP16_INDEXER_BWD_DENSE_HPP_
#define FTRAIN_DSA_INDEXER_BWD_DENSE_FP16_INDEXER_BWD_DENSE_HPP_

#include <cstdint>

#include "flash_train/dsa/indexer_bwd_dense.hpp"
#include "flash_train/dsa/indexer_bwd_dense_thd.hpp"
#include "flash_train/dsa/indexer_bwd_dense/bf16_indexer_bwd_dense.hpp"

namespace ftrain {
namespace dsa {

bool fp16IndexerBwdDenseLaunchFits(int heads, int width, int columns, int queries);

bool fp16IndexerBwdDenseDenseMmacSupported();
void fp16IndexerBwdDenseZeroWorkspace(hipStream_t stream, void* memory, std::uint64_t bytes);
using Fp16IndexerBwdDenseLaunch = bool (*)(hipStream_t stream, const void* index_q, const void* weights,
                                           const void* index_k, const float* attn_score, const float* attn_l1norm,
                                           float* index_score, const float* index_lse, void* dq, void* dw, void* dk,
                                           float* dk_float, int* done_count, int batch, int query_length,
                                           int key_length, int heads, int head_dim, int ratio, float sm_scale,
                                           float loss_coeff, float grad_loss);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<int WIDTH>
bool launchFp16IndexerBwdDense(hipStream_t stream, const void* index_q, const void* weights, const void* index_k,
                               const float* attn_score, const float* attn_l1norm, float* index_score,
                               const float* index_lse, void* dq, void* dw, void* dk, float* dk_float, int* done_count,
                               int batch, int query_length, int key_length, int heads, int head_dim, int ratio,
                               float sm_scale, float loss_coeff, float grad_loss);

// One dtype chain of the IndexerBwdDense family: the ported dense indexer
// backward with its FP32 dk accumulator and completion counter.
class Fp16IndexerBwdDense final : public Primitive {
  public:
    static const char* name() noexcept { return "Fp16IndexerBwdDense"; }

    static bool isApplicable(const IndexerBwdDenseProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Fp16IndexerBwdDense(const IndexerBwdDenseProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    Fp16IndexerBwdDenseLaunch launch_ = nullptr;

    const void* index_q_             = nullptr;
    const void* weights_             = nullptr;
    const void* index_k_             = nullptr;
    const float* attn_score_         = nullptr;
    const float* attn_l1norm_        = nullptr;
    const float* index_lse_          = nullptr;
    float* score_gradient_           = nullptr;
    void* dq_                        = nullptr;
    void* dw_                        = nullptr;
    void* dk_                        = nullptr;
    int batch_                       = 0;
    int query_length_                = 0;
    int key_length_                  = 0;
    int heads_                       = 0;
    int head_dim_                    = 0;
    int ratio_                       = 0;
    float sm_scale_                  = 0.0F;
    float loss_coeff_                = 0.0F;
    float grad_loss_                 = 0.0F;
    std::uint64_t workspace_bytes_   = 0;
    std::uint64_t dk_float_offset_   = 0;
    std::uint64_t done_count_offset_ = 0;
};

class Fp16IndexerBwdDenseWide final
    : public TypedIndexerBwdDenseWide<Fp16IndexerBwdDenseWide, IndexerBwdDenseProblem, FTRAIN_DATA_TYPE_FP16, false> {
  public:
    using TypedIndexerBwdDenseWide<Fp16IndexerBwdDenseWide, IndexerBwdDenseProblem, FTRAIN_DATA_TYPE_FP16,
                                   false>::TypedIndexerBwdDenseWide;
    static constexpr const char* kName = "Fp16IndexerBwdDenseWide";
};

class Fp16IndexerBwdDenseWideOrdered final
    : public TypedIndexerBwdDenseWide<Fp16IndexerBwdDenseWideOrdered, IndexerBwdDenseProblem, FTRAIN_DATA_TYPE_FP16,
                                      true> {
  public:
    using TypedIndexerBwdDenseWide<Fp16IndexerBwdDenseWideOrdered, IndexerBwdDenseProblem, FTRAIN_DATA_TYPE_FP16,
                                   true>::TypedIndexerBwdDenseWide;
    static constexpr const char* kName = "Fp16IndexerBwdDenseWideOrdered";
};

}  // namespace dsa
}  // namespace ftrain

#endif
