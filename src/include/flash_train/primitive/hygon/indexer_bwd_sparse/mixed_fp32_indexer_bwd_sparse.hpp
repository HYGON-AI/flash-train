// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_PRIMITIVE_HYGON_INDEXER_BWD_SPARSE_MIXED_FP32_INDEXER_BWD_SPARSE_HPP_
#define FTRAIN_PRIMITIVE_HYGON_INDEXER_BWD_SPARSE_MIXED_FP32_INDEXER_BWD_SPARSE_HPP_

#include <cstdint>
#include <memory>

#include "flash_train/common.h"
#include "flash_train/family/indexer_bwd_sparse/problem.hpp"
#include "flash_train/primitive.hpp"

namespace ftrain {

bool mixedFp32IndexerBwdSparseLaunchFits(int heads, int width, int columns, int queries);

// Fixed conversion launches; conversion direction is selected in the C++ translation unit.
void launchMixedFp32IndexerBwdSparseCastBf16ToFp32(const void* source, void* destination, std::uint64_t elements,
                                                   FTrainStream stream);
void launchMixedFp32IndexerBwdSparseCastFp16ToFp32(const void* source, void* destination, std::uint64_t elements,
                                                   FTrainStream stream);
void launchMixedFp32IndexerBwdSparseCastFp32ToBf16(const void* source, void* destination, std::uint64_t elements,
                                                   FTrainStream stream);
void launchMixedFp32IndexerBwdSparseCastFp32ToFp16(const void* source, void* destination, std::uint64_t elements,
                                                   FTrainStream stream);

void castMixedFp32IndexerBwdSparse(const void* source, void* destination, FTrainNumericType source_type,
                                   FTrainNumericType destination_type, std::uint64_t elements, FTrainStream stream);

bool mixedFp32IndexerBwdSparseDenseMmacSupported();
void mixedFp32IndexerBwdSparseZeroWorkspace(FTrainStream stream, void* memory, std::uint64_t bytes);
using MixedFp32IndexerBwdSparseLaunch = bool (*)(FTrainStream stream, const void* index_q, const void* weights,
                                                 const void* index_k, float* attn_score, const float* index_score,
                                                 const int* topk_indices, void* dq, void* dw, void* dk, float* dk_float,
                                                 int* done_count, int batch, int query_length, int key_length,
                                                 int heads, int head_dim, int selection_width, float sm_scale,
                                                 float loss_coeff, float grad_loss, bool topk_indices_global);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<int WIDTH>
bool launchMixedFp32IndexerBwdSparse(FTrainStream stream, const void* index_q, const void* weights, const void* index_k,
                                     float* attn_score, const float* index_score, const int* topk_indices, void* dq,
                                     void* dw, void* dk, float* dk_float, int* done_count, int batch, int query_length,
                                     int key_length, int heads, int head_dim, int selection_width, float sm_scale,
                                     float loss_coeff, float grad_loss, bool topk_indices_global);

// Mixed input storage follows upstream FP32 promotion in caller-owned workspace.
// Results retain the original port dtypes; selection checks remain in isApplicable.
class MixedFp32IndexerBwdSparse final : public Primitive<IndexerBwdSparseProblem> {
  public:
    const char* getName() const noexcept override;
    std::unique_ptr<PrimitiveBase> clone() const override;
    Result isApplicable(const IndexerBwdSparseProblem& problem, const Constraints& constraints) const override;
    Result validateOperands(const IndexerBwdSparseProblem& problem, bool ordered_storage = false) const;
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;
    void configure(const IndexerBwdSparseProblem& problem) override;

  private:
    FTrainNumericType index_q_type_          = FTRAIN_NUMERIC_TYPE_INVALID;
    std::uint64_t index_q_elements_          = 0;
    std::uint64_t index_q_conversion_offset_ = 0;
    FTrainNumericType weights_type_          = FTRAIN_NUMERIC_TYPE_INVALID;
    std::uint64_t weights_elements_          = 0;
    std::uint64_t weights_conversion_offset_ = 0;
    FTrainNumericType index_k_type_          = FTRAIN_NUMERIC_TYPE_INVALID;
    std::uint64_t index_k_elements_          = 0;
    std::uint64_t index_k_conversion_offset_ = 0;
    FTrainNumericType dq_type_               = FTRAIN_NUMERIC_TYPE_INVALID;
    std::uint64_t dq_elements_               = 0;
    std::uint64_t dq_conversion_offset_      = 0;
    FTrainNumericType dw_type_               = FTRAIN_NUMERIC_TYPE_INVALID;
    std::uint64_t dw_elements_               = 0;
    std::uint64_t dw_conversion_offset_      = 0;
    FTrainNumericType dk_type_               = FTRAIN_NUMERIC_TYPE_INVALID;
    std::uint64_t dk_elements_               = 0;
    std::uint64_t dk_conversion_offset_      = 0;
    void executeImpl(const Resources& resources) override;
    MixedFp32IndexerBwdSparseLaunch launch_ = nullptr;

    const void* index_q_             = nullptr;
    const void* weights_             = nullptr;
    const void* index_k_             = nullptr;
    const void* index_score_         = nullptr;
    const int* topk_indices_         = nullptr;
    float* score_gradient_           = nullptr;
    void* dq_                        = nullptr;
    void* dw_                        = nullptr;
    void* dk_                        = nullptr;
    int batch_                       = 0;
    int query_length_                = 0;
    int key_length_                  = 0;
    int heads_                       = 0;
    int head_dim_                    = 0;
    int selection_width_             = 0;
    float sm_scale_                  = 0.0F;
    float loss_coeff_                = 0.0F;
    float grad_loss_                 = 0.0F;
    bool topk_indices_global_        = false;
    std::uint64_t workspace_bytes_   = 0;
    std::uint64_t dk_float_offset_   = 0;
    std::uint64_t done_count_offset_ = 0;
};

}  // namespace ftrain

#endif
