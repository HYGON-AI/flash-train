// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_SPARSE_INDEXER_PREDICT_MIXED_FP32_SPARSE_INDEXER_PREDICT_HPP_
#define FTRAIN_DSA_SPARSE_INDEXER_PREDICT_MIXED_FP32_SPARSE_INDEXER_PREDICT_HPP_

#include <cstdint>

#include "flash_train/dsa/sparse_indexer_predict.hpp"

namespace ftrain {
namespace dsa {

// Fixed conversion launches; conversion direction is selected in the C++ translation unit.
void launchMixedFp32SparseIndexerPredictCastBf16ToFp32(const void* source, void* destination, std::uint64_t elements,
                                                       hipStream_t stream);
void launchMixedFp32SparseIndexerPredictCastFp16ToFp32(const void* source, void* destination, std::uint64_t elements,
                                                       hipStream_t stream);
void launchMixedFp32SparseIndexerPredictCastFp32ToBf16(const void* source, void* destination, std::uint64_t elements,
                                                       hipStream_t stream);
void launchMixedFp32SparseIndexerPredictCastFp32ToFp16(const void* source, void* destination, std::uint64_t elements,
                                                       hipStream_t stream);

void castMixedFp32SparseIndexerPredict(const void* source, void* destination, FTrainDataType source_type,
                                       FTrainDataType destination_type, std::uint64_t elements, hipStream_t stream);

bool mixedFp32SparseIndexerPredictSparseMmacSupported();
bool mixedFp32SparseIndexerPredictSparseMmacShmFits(int query_heads, int head_dim, int selection_width);
void mixedFp32SparseIndexerPredictZeroWorkspace(hipStream_t stream, void* memory, std::uint64_t bytes);
bool launchMixedFp32SparseIndexerPredict(hipStream_t stream, const void* q, const void* k, const void* w,
                                         const int* topk_indices, float* predict, int* row_count, int batch,
                                         int query_length, int key_length, int query_heads, int head_dim,
                                         int selection_width, float sm_scale, bool topk_indices_global);

// Mixed input storage follows upstream FP32 promotion in caller-owned workspace.
// Results retain the original port dtypes; selection checks remain in isApplicable.
class MixedFp32SparseIndexerPredict final : public Primitive {
  public:
    static const char* name() noexcept { return "MixedFp32SparseIndexerPredict"; }

    static bool isApplicable(const SparseIndexerPredictProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit MixedFp32SparseIndexerPredict(const SparseIndexerPredictProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    FTrainDataType q_type_             = FTRAIN_DATA_TYPE_INVALID;
    std::uint64_t q_elements_          = 0;
    std::uint64_t q_conversion_offset_ = 0;
    FTrainDataType k_type_             = FTRAIN_DATA_TYPE_INVALID;
    std::uint64_t k_elements_          = 0;
    std::uint64_t k_conversion_offset_ = 0;
    FTrainDataType w_type_             = FTRAIN_DATA_TYPE_INVALID;
    std::uint64_t w_elements_          = 0;
    std::uint64_t w_conversion_offset_ = 0;

    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;

    const void* q_                  = nullptr;
    const void* k_                  = nullptr;
    const void* w_                  = nullptr;
    const int* topk_indices_        = nullptr;
    float* predict_                 = nullptr;
    int batch_                      = 0;
    int query_length_               = 0;
    int key_length_                 = 0;
    int query_heads_                = 0;
    int head_dim_                   = 0;
    int selection_width_            = 0;
    float sm_scale_                 = 0.0F;
    bool topk_indices_global_       = false;
    std::uint64_t workspace_bytes_  = 0;
    std::uint64_t row_count_offset_ = 0;
};

}  // namespace dsa
}  // namespace ftrain

#endif
