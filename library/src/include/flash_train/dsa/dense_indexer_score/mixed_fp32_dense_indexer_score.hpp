// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_DENSE_INDEXER_SCORE_MIXED_FP32_DENSE_INDEXER_SCORE_HPP_
#define FTRAIN_DSA_DENSE_INDEXER_SCORE_MIXED_FP32_DENSE_INDEXER_SCORE_HPP_

#include <cstdint>

#include "flash_train/dsa/dense_indexer_score.hpp"

namespace ftrain {
namespace dsa {

bool mixedFp32DenseIndexerScoreLaunchFits(int heads, int width, int keys);

// Fixed conversion launches; conversion direction is selected in the C++ translation unit.
void launchMixedFp32DenseIndexerScoreCastBf16ToFp32(const void* source, void* destination, std::uint64_t elements,
                                                    hipStream_t stream);
void launchMixedFp32DenseIndexerScoreCastFp16ToFp32(const void* source, void* destination, std::uint64_t elements,
                                                    hipStream_t stream);
void launchMixedFp32DenseIndexerScoreCastFp32ToBf16(const void* source, void* destination, std::uint64_t elements,
                                                    hipStream_t stream);
void launchMixedFp32DenseIndexerScoreCastFp32ToFp16(const void* source, void* destination, std::uint64_t elements,
                                                    hipStream_t stream);

void castMixedFp32DenseIndexerScore(const void* source, void* destination, FTrainDataType source_type,
                                    FTrainDataType destination_type, std::uint64_t elements, hipStream_t stream);

bool mixedFp32DenseIndexerScoreDenseMmacSupported();
bool launchMixedFp32DenseIndexerScore(hipStream_t stream, const void* q, const void* k, const void* w, float* out,
                                      float* denom, int batch, int query_length, int key_length, int query_heads,
                                      int kv_heads, int head_dim, int ratio, float sm_scale);

// Mixed input storage follows upstream FP32 promotion in caller-owned workspace.
// Results retain the original port dtypes; selection checks remain in isApplicable.
class MixedFp32DenseIndexerScore final : public Primitive {
  public:
    static const char* name() noexcept { return "MixedFp32DenseIndexerScore"; }

    static bool isApplicable(const DenseIndexerScoreProblem& problem);

    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit MixedFp32DenseIndexerScore(const DenseIndexerScoreProblem& problem);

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
    std::uint64_t workspace_bytes_     = 0;

    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;

    const void* q_    = nullptr;
    const void* k_    = nullptr;
    const void* w_    = nullptr;
    float* out_       = nullptr;
    float* denom_     = nullptr;
    int batch_        = 0;
    int query_length_ = 0;
    int key_length_   = 0;
    int query_heads_  = 0;
    int head_dim_     = 0;
    int ratio_        = 0;
    float sm_scale_   = 0.0F;
};

}  // namespace dsa
}  // namespace ftrain

#endif
