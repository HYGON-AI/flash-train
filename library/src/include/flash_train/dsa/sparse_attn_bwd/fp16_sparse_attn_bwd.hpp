// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_SPARSE_ATTN_BWD_FP16_SPARSE_ATTN_BWD_HPP_
#define FTRAIN_DSA_SPARSE_ATTN_BWD_FP16_SPARSE_ATTN_BWD_HPP_

#include <cstdint>

#include "flash_train/dsa/sparse_attn_bwd.hpp"

namespace ftrain {
namespace dsa {

bool fp16SparseAttnBwdLaunchFits(int width, int columns);

bool fp16SparseAttnBwdSparseAttnFusedSupported();
void fp16SparseAttnBwdZeroWorkspace(hipStream_t stream, void* memory, std::uint64_t bytes);
using Fp16SparseAttnBwdLaunch = bool (*)(hipStream_t stream, const void* q, const void* kv, const void* out,
                                         const void* dout, const float* lse, const float* attn_sink,
                                         const int* topk_indices, const int* topk_length, void* dq, float* dkv_float,
                                         float* dsink, void* dkv, int* done_count, int tokens, int heads, int head_dim,
                                         int backward_width, int kv_tokens, int selection_width, float softmax_scale);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<int WIDTH, bool COMPACT>
bool launchFp16SparseAttnBwd(hipStream_t stream, const void* q, const void* kv, const void* out, const void* dout,
                             const float* lse, const float* attn_sink, const int* topk_indices, const int* topk_length,
                             void* dq, float* dkv_float, float* dsink, void* dkv, int* done_count, int tokens,
                             int heads, int head_dim, int backward_width, int kv_tokens, int selection_width,
                             float softmax_scale);

// One dtype chain of the SparseAttnBwd family: the ported fused MMAC sparse
// attention backward.
//
// The kernel accumulates dkv in FP32 and lets the last arriving blocks cast
// the accumulator into dkv once a completion counter reaches the total block
// count, so the Primitive owns three workspace regions -- the FP32
// accumulator, that counter plus its two internal dispatch counters, and the
// packed-stats scratch the large-D variant reads back. The upstream launcher
// clears its accumulator; the Primitive clears counters and the sink gradient
// on the stream before launch.
class Fp16SparseAttnBwd final : public Primitive {
  public:
    static const char* name() noexcept { return "Fp16SparseAttnBwd"; }

    static bool isApplicable(const SparseAttnBwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Fp16SparseAttnBwd(const SparseAttnBwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    Fp16SparseAttnBwdLaunch launch_ = nullptr;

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
