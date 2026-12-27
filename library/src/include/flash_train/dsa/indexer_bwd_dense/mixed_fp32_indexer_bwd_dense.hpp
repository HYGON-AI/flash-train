// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_INDEXER_BWD_DENSE_MIXED_FP32_INDEXER_BWD_DENSE_HPP_
#define FTRAIN_DSA_INDEXER_BWD_DENSE_MIXED_FP32_INDEXER_BWD_DENSE_HPP_

#include <cstdint>

#include "flash_train/dsa/indexer_bwd_dense.hpp"
#include "flash_train/dsa/indexer_bwd_dense_thd.hpp"
#include "flash_train/dsa/indexer_bwd_dense/bf16_indexer_bwd_dense.hpp"

namespace ftrain {
namespace dsa {

bool mixedFp32IndexerBwdDenseLaunchFits(int heads, int width, int columns, int queries);

// Fixed conversion launches; conversion direction is selected in the C++ translation unit.
void launchMixedFp32IndexerBwdDenseCastBf16ToFp32(const void* source, void* destination, std::uint64_t elements,
                                                  hipStream_t stream);
void launchMixedFp32IndexerBwdDenseCastFp16ToFp32(const void* source, void* destination, std::uint64_t elements,
                                                  hipStream_t stream);
void launchMixedFp32IndexerBwdDenseCastFp32ToBf16(const void* source, void* destination, std::uint64_t elements,
                                                  hipStream_t stream);
void launchMixedFp32IndexerBwdDenseCastFp32ToFp16(const void* source, void* destination, std::uint64_t elements,
                                                  hipStream_t stream);

void castMixedFp32IndexerBwdDense(const void* source, void* destination, FTrainDataType source_type,
                                  FTrainDataType destination_type, std::uint64_t elements, hipStream_t stream);

bool mixedFp32IndexerBwdDenseDenseMmacSupported();
void mixedFp32IndexerBwdDenseZeroWorkspace(hipStream_t stream, void* memory, std::uint64_t bytes);
using MixedFp32IndexerBwdDenseLaunch = bool (*)(hipStream_t stream, const void* index_q, const void* weights,
                                                const void* index_k, const float* attn_score, const float* attn_l1norm,
                                                float* index_score, const float* index_lse, void* dq, void* dw,
                                                void* dk, float* dk_float, int* done_count, int batch, int query_length,
                                                int key_length, int heads, int head_dim, int ratio, float sm_scale,
                                                float loss_coeff, float grad_loss);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<int WIDTH>
bool launchMixedFp32IndexerBwdDense(hipStream_t stream, const void* index_q, const void* weights, const void* index_k,
                                    const float* attn_score, const float* attn_l1norm, float* index_score,
                                    const float* index_lse, void* dq, void* dw, void* dk, float* dk_float,
                                    int* done_count, int batch, int query_length, int key_length, int heads,
                                    int head_dim, int ratio, float sm_scale, float loss_coeff, float grad_loss);

// Mixed input storage follows upstream FP32 promotion in caller-owned workspace.
// Results retain the original port dtypes; selection checks remain in isApplicable.
class MixedFp32IndexerBwdDense final : public Primitive {
  public:
    static const char* name() noexcept { return "MixedFp32IndexerBwdDense"; }

    static bool isApplicable(const IndexerBwdDenseProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit MixedFp32IndexerBwdDense(const IndexerBwdDenseProblem& problem);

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
    MixedFp32IndexerBwdDenseLaunch launch_ = nullptr;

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

class MixedFp32IndexerBwdDenseWide final
    : public TypedIndexerBwdDenseWide<MixedFp32IndexerBwdDenseWide, IndexerBwdDenseProblem, FTRAIN_DATA_TYPE_FP32,
                                      false, true> {
  public:
    using TypedIndexerBwdDenseWide<MixedFp32IndexerBwdDenseWide, IndexerBwdDenseProblem, FTRAIN_DATA_TYPE_FP32, false,
                                   true>::TypedIndexerBwdDenseWide;
    static constexpr const char* kName = "MixedFp32IndexerBwdDenseWide";
};

class MixedFp32IndexerBwdDenseWideOrdered final
    : public TypedIndexerBwdDenseWide<MixedFp32IndexerBwdDenseWideOrdered, IndexerBwdDenseProblem,
                                      FTRAIN_DATA_TYPE_FP32, true, true> {
  public:
    using TypedIndexerBwdDenseWide<MixedFp32IndexerBwdDenseWideOrdered, IndexerBwdDenseProblem, FTRAIN_DATA_TYPE_FP32,
                                   true, true>::TypedIndexerBwdDenseWide;
    static constexpr const char* kName = "MixedFp32IndexerBwdDenseWideOrdered";
};

}  // namespace dsa
}  // namespace ftrain

#endif
