// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_INDEXER_FWD_MIXED_FP32_INDEXER_FWD_HPP_
#define FTRAIN_DSA_INDEXER_FWD_MIXED_FP32_INDEXER_FWD_HPP_

#include <cstdint>

#include "flash_train/dsa/indexer_fwd.hpp"

namespace ftrain {
namespace dsa {

bool mixedFp32IndexerFwdLaunchFits(int heads, int width, int keys);

// Fixed conversion launches; conversion direction is selected in the C++ translation unit.
void launchMixedFp32IndexerFwdCastBf16ToFp32(const void* source, void* destination, std::uint64_t elements,
                                             hipStream_t stream);
void launchMixedFp32IndexerFwdCastFp16ToFp32(const void* source, void* destination, std::uint64_t elements,
                                             hipStream_t stream);
void launchMixedFp32IndexerFwdCastFp32ToBf16(const void* source, void* destination, std::uint64_t elements,
                                             hipStream_t stream);
void launchMixedFp32IndexerFwdCastFp32ToFp16(const void* source, void* destination, std::uint64_t elements,
                                             hipStream_t stream);

void castMixedFp32IndexerFwd(const void* source, void* destination, FTrainDataType source_type,
                             FTrainDataType destination_type, std::uint64_t elements, hipStream_t stream);

bool mixedFp32IndexerFwdDenseMmacSupported();
void launchBf16QkFp32WeightIndexerFwd(hipStream_t stream, const void* q, const void* k, const void* w, float* scores,
                                      int batch, int queries, int keys, float scale);

bool launchMixedFp32IndexerFwd(hipStream_t stream, const void* q, const void* k, const void* w, float* scores,
                               int batch, int query_length, int key_length, int query_heads, int kv_heads, int head_dim,
                               int ratio, float sm_scale);

// Mixed input storage follows upstream FP32 promotion in caller-owned workspace.
// Results retain the original port dtypes; selection checks remain in isApplicable.
class MixedFp32IndexerFwd final : public Primitive {
  public:
    static const char* name() noexcept { return "MixedFp32IndexerFwd"; }

    static bool isApplicable(const IndexerFwdProblem& problem);

    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit MixedFp32IndexerFwd(const IndexerFwdProblem& problem);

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

    bool native_kpool_ = false;

    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;

    const void* q_    = nullptr;
    const void* k_    = nullptr;
    const void* w_    = nullptr;
    float* scores_    = nullptr;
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
