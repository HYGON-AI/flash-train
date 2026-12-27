// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_SPARSE_ATTN_FWD_MIXED_FP32_SPARSE_ATTN_FWD_HPP_
#define FTRAIN_DSA_SPARSE_ATTN_FWD_MIXED_FP32_SPARSE_ATTN_FWD_HPP_

#include <cstdint>

#include "flash_train/dsa/sparse_attn_fwd.hpp"

namespace ftrain {
namespace dsa {

bool mixedFp32SparseAttnFwdLaunchFits(int width, int columns);

// Fixed conversion launches; conversion direction is selected in the C++ translation unit.
void launchMixedFp32SparseAttnFwdCastBf16ToFp32(const void* source, void* destination, std::uint64_t elements,
                                                hipStream_t stream);
void launchMixedFp32SparseAttnFwdCastFp16ToFp32(const void* source, void* destination, std::uint64_t elements,
                                                hipStream_t stream);
void launchMixedFp32SparseAttnFwdCastFp32ToBf16(const void* source, void* destination, std::uint64_t elements,
                                                hipStream_t stream);
void launchMixedFp32SparseAttnFwdCastFp32ToFp16(const void* source, void* destination, std::uint64_t elements,
                                                hipStream_t stream);

void castMixedFp32SparseAttnFwd(const void* source, void* destination, FTrainDataType source_type,
                                FTrainDataType destination_type, std::uint64_t elements, hipStream_t stream);

bool mixedFp32SparseAttnFwdSparseAttnFusedSupported();
using MixedFp32SparseAttnFwdLaunch = bool (*)(hipStream_t stream, const void* q, const void* kv, const float* attn_sink,
                                              const int* topk_indices, void* out, float* lse, const int* topk_length,
                                              int tokens, int heads, int head_dim, int value_dim, int kv_tokens,
                                              int selection_width, float softmax_scale);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<int WIDTH>
bool launchMixedFp32SparseAttnFwd(hipStream_t stream, const void* q, const void* kv, const float* attn_sink,
                                  const int* topk_indices, void* out, float* lse, const int* topk_length, int tokens,
                                  int heads, int head_dim, int value_dim, int kv_tokens, int selection_width,
                                  float softmax_scale);

// Mixed input storage follows upstream FP32 promotion in caller-owned workspace.
// Results retain the original port dtypes; selection checks remain in isApplicable.
class MixedFp32SparseAttnFwd final : public Primitive {
  public:
    static const char* name() noexcept { return "MixedFp32SparseAttnFwd"; }

    static bool isApplicable(const SparseAttnFwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit MixedFp32SparseAttnFwd(const SparseAttnFwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    FTrainDataType q_type_               = FTRAIN_DATA_TYPE_INVALID;
    std::uint64_t q_elements_            = 0;
    std::uint64_t q_conversion_offset_   = 0;
    FTrainDataType kv_type_              = FTRAIN_DATA_TYPE_INVALID;
    std::uint64_t kv_elements_           = 0;
    std::uint64_t kv_conversion_offset_  = 0;
    FTrainDataType out_type_             = FTRAIN_DATA_TYPE_INVALID;
    std::uint64_t out_elements_          = 0;
    std::uint64_t out_conversion_offset_ = 0;
    std::uint64_t workspace_bytes_       = 0;

    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    MixedFp32SparseAttnFwdLaunch launch_ = nullptr;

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
