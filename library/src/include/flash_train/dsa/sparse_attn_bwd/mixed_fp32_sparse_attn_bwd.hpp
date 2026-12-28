// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_SPARSE_ATTN_BWD_MIXED_FP32_SPARSE_ATTN_BWD_HPP_
#define FTRAIN_DSA_SPARSE_ATTN_BWD_MIXED_FP32_SPARSE_ATTN_BWD_HPP_

#include <cstdint>

#include "flash_train/dsa/sparse_attn_bwd.hpp"

namespace ftrain {
namespace dsa {

bool mixedFp32SparseAttnBwdLaunchFits(int width, int columns);

// Fixed conversion launches; conversion direction is selected in the C++ translation unit.
void launchMixedFp32SparseAttnBwdCastBf16ToFp32(const void* source, void* destination, std::uint64_t elements,
                                                hipStream_t stream);
void launchMixedFp32SparseAttnBwdCastFp16ToFp32(const void* source, void* destination, std::uint64_t elements,
                                                hipStream_t stream);
void launchMixedFp32SparseAttnBwdCastFp32ToBf16(const void* source, void* destination, std::uint64_t elements,
                                                hipStream_t stream);
void launchMixedFp32SparseAttnBwdCastFp32ToFp16(const void* source, void* destination, std::uint64_t elements,
                                                hipStream_t stream);

void castMixedFp32SparseAttnBwd(const void* source, void* destination, FTrainDataType source_type,
                                FTrainDataType destination_type, std::uint64_t elements, hipStream_t stream);

bool mixedFp32SparseAttnBwdSparseAttnFusedSupported();
void mixedFp32SparseAttnBwdZeroWorkspace(hipStream_t stream, void* memory, std::uint64_t bytes);
using MixedFp32SparseAttnBwdLaunch = bool (*)(hipStream_t stream, const void* q, const void* kv, const void* out,
                                              const void* dout, const float* lse, const float* attn_sink,
                                              const int* topk_indices, const int* topk_length, void* dq,
                                              float* dkv_float, float* dsink, void* dkv, int* done_count, int tokens,
                                              int heads, int head_dim, int backward_width, int kv_tokens,
                                              int selection_width, float softmax_scale);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<int WIDTH, bool COMPACT>
bool launchMixedFp32SparseAttnBwd(hipStream_t stream, const void* q, const void* kv, const void* out, const void* dout,
                                  const float* lse, const float* attn_sink, const int* topk_indices,
                                  const int* topk_length, void* dq, float* dkv_float, float* dsink, void* dkv,
                                  int* done_count, int tokens, int heads, int head_dim, int backward_width,
                                  int kv_tokens, int selection_width, float softmax_scale);

// Mixed input storage follows upstream FP32 promotion in caller-owned workspace.
// Results retain the original port dtypes; selection checks remain in isApplicable.
class MixedFp32SparseAttnBwd final : public Primitive {
  public:
    static const char* name() noexcept { return "MixedFp32SparseAttnBwd"; }

    static bool isApplicable(const SparseAttnBwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit MixedFp32SparseAttnBwd(const SparseAttnBwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    FTrainDataType q_type_                = FTRAIN_DATA_TYPE_INVALID;
    std::uint64_t q_elements_             = 0;
    std::uint64_t q_conversion_offset_    = 0;
    FTrainDataType kv_type_               = FTRAIN_DATA_TYPE_INVALID;
    std::uint64_t kv_elements_            = 0;
    std::uint64_t kv_conversion_offset_   = 0;
    FTrainDataType out_type_              = FTRAIN_DATA_TYPE_INVALID;
    std::uint64_t out_elements_           = 0;
    std::uint64_t out_conversion_offset_  = 0;
    FTrainDataType dout_type_             = FTRAIN_DATA_TYPE_INVALID;
    std::uint64_t dout_elements_          = 0;
    std::uint64_t dout_conversion_offset_ = 0;
    FTrainDataType dq_type_               = FTRAIN_DATA_TYPE_INVALID;
    std::uint64_t dq_elements_            = 0;
    std::uint64_t dq_conversion_offset_   = 0;
    FTrainDataType dkv_type_              = FTRAIN_DATA_TYPE_INVALID;
    std::uint64_t dkv_elements_           = 0;
    std::uint64_t dkv_conversion_offset_  = 0;

    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    MixedFp32SparseAttnBwdLaunch launch_ = nullptr;

    const void* q_                   = nullptr;
    const void* kv_                  = nullptr;
    const void* out_                 = nullptr;
    const void* dout_                = nullptr;
    const float* lse_                = nullptr;
    const float* attn_sink_          = nullptr;
    const int* topk_indices_         = nullptr;
    const int* topk_length_          = nullptr;
    void* dq_                        = nullptr;
    void* dkv_                       = nullptr;
    float* dsink_                    = nullptr;
    int tokens_                      = 0;
    int heads_                       = 0;
    int head_dim_                    = 0;
    int backward_width_              = 0;
    int kv_tokens_                   = 0;
    int selection_width_             = 0;
    float softmax_scale_             = 0.0F;
    std::uint64_t workspace_bytes_   = 0;
    std::uint64_t dkv_float_offset_  = 0;
    std::uint64_t done_count_offset_ = 0;
};

}  // namespace dsa
}  // namespace ftrain

#endif
