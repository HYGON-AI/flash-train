// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_INDEXER_BWD_DENSE_THD_MIXED_FP32_INDEXER_BWD_DENSE_THD_HPP_
#define FTRAIN_DSA_INDEXER_BWD_DENSE_THD_MIXED_FP32_INDEXER_BWD_DENSE_THD_HPP_

#include <cstdint>

#include "flash_train/dsa/indexer_bwd_dense_thd.hpp"
#include "flash_train/dsa/indexer_bwd_dense/bf16_indexer_bwd_dense.hpp"

namespace ftrain {
namespace dsa {

bool mixedFp32IndexerBwdDenseThdLaunchFits(int heads, int width, int columns, int queries);

// Fixed conversion launches; conversion direction is selected in the C++ translation unit.
void launchMixedFp32IndexerBwdDenseThdCastBf16ToFp32(const void* source, void* destination, std::uint64_t elements,
                                                     hipStream_t stream);
void launchMixedFp32IndexerBwdDenseThdCastFp16ToFp32(const void* source, void* destination, std::uint64_t elements,
                                                     hipStream_t stream);
void launchMixedFp32IndexerBwdDenseThdCastFp32ToBf16(const void* source, void* destination, std::uint64_t elements,
                                                     hipStream_t stream);
void launchMixedFp32IndexerBwdDenseThdCastFp32ToFp16(const void* source, void* destination, std::uint64_t elements,
                                                     hipStream_t stream);

void castMixedFp32IndexerBwdDenseThd(const void* source, void* destination, FTrainDataType source_type,
                                     FTrainDataType destination_type, std::uint64_t elements, hipStream_t stream);

bool mixedFp32IndexerBwdDenseThdDenseMmacSupported();
void mixedFp32IndexerBwdDenseThdZeroWorkspace(hipStream_t stream, void* memory, std::uint64_t bytes);
using MixedFp32IndexerBwdDenseThdLaunch = bool (*)(hipStream_t stream, const void* index_q, const void* weights,
                                                   const void* index_k, const float* attn_score,
                                                   const float* attn_l1norm, float* index_score, const float* index_lse,
                                                   void* dq, void* dw, void* dk, float* dk_float, int* done_count,
                                                   const int* cu_seqlens_q, const int* cu_seqlens_k,
                                                   const int* q_causal_offsets, int total_q, int total_k,
                                                   int max_seqlen_kv, int heads, int head_dim, int num_sequences,
                                                   int ratio, float sm_scale, float loss_coeff, float grad_loss);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<int WIDTH>
bool launchMixedFp32IndexerBwdDenseThd(hipStream_t stream, const void* index_q, const void* weights,
                                       const void* index_k, const float* attn_score, const float* attn_l1norm,
                                       float* index_score, const float* index_lse, void* dq, void* dw, void* dk,
                                       float* dk_float, int* done_count, const int* cu_seqlens_q,
                                       const int* cu_seqlens_k, const int* q_causal_offsets, int total_q, int total_k,
                                       int max_seqlen_kv, int heads, int head_dim, int num_sequences, int ratio,
                                       float sm_scale, float loss_coeff, float grad_loss);

// Mixed input storage follows upstream FP32 promotion in caller-owned workspace.
// Results retain the original port dtypes; selection checks remain in isApplicable.
class MixedFp32IndexerBwdDenseThd final : public Primitive {
  public:
    static const char* name() noexcept { return "MixedFp32IndexerBwdDenseThd"; }

    static bool isApplicable(const IndexerBwdDenseThdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit MixedFp32IndexerBwdDenseThd(const IndexerBwdDenseThdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    FTrainDataType index_q_type_             = FTRAIN_DATA_TYPE_INVALID;
    std::uint64_t index_q_elements_          = 0;
    std::uint64_t index_q_conversion_offset_ = 0;
    FTrainDataType weights_type_             = FTRAIN_DATA_TYPE_INVALID;
    std::uint64_t weights_elements_          = 0;
    std::uint64_t weights_conversion_offset_ = 0;
    FTrainDataType index_k_type_             = FTRAIN_DATA_TYPE_INVALID;
    std::uint64_t index_k_elements_          = 0;
    std::uint64_t index_k_conversion_offset_ = 0;
    FTrainDataType dq_type_                  = FTRAIN_DATA_TYPE_INVALID;
    std::uint64_t dq_elements_               = 0;
    std::uint64_t dq_conversion_offset_      = 0;
    FTrainDataType dw_type_                  = FTRAIN_DATA_TYPE_INVALID;
    std::uint64_t dw_elements_               = 0;
    std::uint64_t dw_conversion_offset_      = 0;
    FTrainDataType dk_type_                  = FTRAIN_DATA_TYPE_INVALID;
    std::uint64_t dk_elements_               = 0;
    std::uint64_t dk_conversion_offset_      = 0;

    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    MixedFp32IndexerBwdDenseThdLaunch launch_ = nullptr;

    const void* index_q_             = nullptr;
    const void* weights_             = nullptr;
    const void* index_k_             = nullptr;
    const float* attn_score_         = nullptr;
    const float* attn_l1norm_        = nullptr;
    const float* index_lse_          = nullptr;
    const int* cu_seqlens_q_         = nullptr;
    const int* cu_seqlens_k_         = nullptr;
    const int* causal_offsets_       = nullptr;
    float* score_gradient_           = nullptr;
    void* dq_                        = nullptr;
    void* dw_                        = nullptr;
    void* dk_                        = nullptr;
    int total_q_                     = 0;
    int total_k_                     = 0;
    int max_seqlen_kv_               = 0;
    int heads_                       = 0;
    int head_dim_                    = 0;
    int num_sequences_               = 0;
    int ratio_                       = 0;
    float sm_scale_                  = 0.0F;
    float loss_coeff_                = 0.0F;
    float grad_loss_                 = 0.0F;
    std::uint64_t workspace_bytes_   = 0;
    std::uint64_t dk_float_offset_   = 0;
    std::uint64_t done_count_offset_ = 0;
};

class MixedFp32IndexerBwdDenseThdWide final
    : public TypedIndexerBwdDenseWide<MixedFp32IndexerBwdDenseThdWide, IndexerBwdDenseThdProblem, FTRAIN_DATA_TYPE_FP32,
                                      false, true> {
  public:
    using TypedIndexerBwdDenseWide<MixedFp32IndexerBwdDenseThdWide, IndexerBwdDenseThdProblem, FTRAIN_DATA_TYPE_FP32,
                                   false, true>::TypedIndexerBwdDenseWide;
    static constexpr const char* kName = "MixedFp32IndexerBwdDenseThdWide";
};

class MixedFp32IndexerBwdDenseThdWideOrdered final
    : public TypedIndexerBwdDenseWide<MixedFp32IndexerBwdDenseThdWideOrdered, IndexerBwdDenseThdProblem,
                                      FTRAIN_DATA_TYPE_FP32, true, true> {
  public:
    using TypedIndexerBwdDenseWide<MixedFp32IndexerBwdDenseThdWideOrdered, IndexerBwdDenseThdProblem,
                                   FTRAIN_DATA_TYPE_FP32, true, true>::TypedIndexerBwdDenseWide;
    static constexpr const char* kName = "MixedFp32IndexerBwdDenseThdWideOrdered";
};

}  // namespace dsa
}  // namespace ftrain

#endif
