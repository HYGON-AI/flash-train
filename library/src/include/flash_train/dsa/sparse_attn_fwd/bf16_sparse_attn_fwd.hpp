// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_SPARSE_ATTN_FWD_BF16_SPARSE_ATTN_FWD_HPP_
#define FTRAIN_DSA_SPARSE_ATTN_FWD_BF16_SPARSE_ATTN_FWD_HPP_

#include <cstdint>

#include "flash_train/dsa/sparse_attn_fwd.hpp"

namespace ftrain {
namespace dsa {

const void* snapshotBf16SparseAttnKv(void* workspace, hipStream_t stream, const void* kv, std::uint64_t workspace_bytes,
                                     std::uint64_t workspace_offset = 0);

bool bf16SparseAttnFwdLaunchFits(int width, int columns);

bool bf16SparseAttnFwdSparseAttnFusedSupported();
using Bf16SparseAttnFwdLaunch = bool (*)(hipStream_t stream, const void* q, const void* kv, const float* attn_sink,
                                         const int* topk_indices, void* out, float* lse, const int* topk_length,
                                         int tokens, int heads, int head_dim, int value_dim, int kv_tokens,
                                         int selection_width, float softmax_scale);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<class Implementation, int ND, int TOPK>
bool launchBf16SparseAttnFwd(hipStream_t stream, const void* q, const void* kv, const float* attn_sink,
                             const int* topk_indices, void* out, float* lse, const int* topk_length, int tokens,
                             int heads, int head_dim, int value_dim, int kv_tokens, int selection_width,
                             float softmax_scale);

// One dtype chain of the SparseAttnFwd family: the ported fused MMAC sparse
// attention forward, no workspace.
template<class Implementation>
class Bf16SparseAttnFwdBase : public Primitive {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr bool kFused        = false;
    static constexpr bool kDuplicate576 = false;
    static constexpr bool kMla64        = false;
    static constexpr bool kMlaMasked    = false;
    static constexpr bool kMlaTail160   = false;
    static constexpr bool kMlaTail256   = false;
    static constexpr bool kMlaPartial2  = false;
    static constexpr bool kMlaPartial4  = false;
    static constexpr bool kShortTwoPass = false;
    static constexpr bool kCsaPadded    = false;

    static const char* name() noexcept { return Implementation::kName; }

    static bool isApplicable(const SparseAttnFwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Bf16SparseAttnFwdBase(const SparseAttnFwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    Bf16SparseAttnFwdLaunch launch_ = nullptr;

    const void* q_                            = nullptr;
    const void* kv_                           = nullptr;
    const float* attn_sink_                   = nullptr;
    const int* topk_indices_                  = nullptr;
    const int* topk_length_                   = nullptr;
    void* out_                                = nullptr;
    float* lse_                               = nullptr;
    int tokens_                               = 0;
    int heads_                                = 0;
    int head_dim_                             = 0;
    int value_dim_                            = 0;
    int kv_tokens_                            = 0;
    int selection_width_                      = 0;
    float softmax_scale_                      = 0.0F;
    std::uint64_t k_snapshot_workspace_bytes_ = 0;
};

class Bf16SparseAttnFwd final : public Bf16SparseAttnFwdBase<Bf16SparseAttnFwd> {
  public:
    using Bf16SparseAttnFwdBase<Bf16SparseAttnFwd>::Bf16SparseAttnFwdBase;
    static constexpr const char* kName = "Bf16SparseAttnFwd";
    static constexpr bool kFused       = true;
};

class Bf16SparseAttnFwdMla64 final : public Bf16SparseAttnFwdBase<Bf16SparseAttnFwdMla64> {
  public:
    using Bf16SparseAttnFwdBase<Bf16SparseAttnFwdMla64>::Bf16SparseAttnFwdBase;
    static constexpr const char* kName = "Bf16SparseAttnFwdMla64";
    static constexpr bool kMla64       = true;
};

class Bf16SparseAttnFwdMlaMasked final : public Bf16SparseAttnFwdBase<Bf16SparseAttnFwdMlaMasked> {
  public:
    using Bf16SparseAttnFwdBase<Bf16SparseAttnFwdMlaMasked>::Bf16SparseAttnFwdBase;
    static constexpr const char* kName = "Bf16SparseAttnFwdMlaMasked";
    static constexpr bool kMlaMasked   = true;
};

class Bf16SparseAttnFwdMlaTail160 final : public Bf16SparseAttnFwdBase<Bf16SparseAttnFwdMlaTail160> {
  public:
    using Bf16SparseAttnFwdBase<Bf16SparseAttnFwdMlaTail160>::Bf16SparseAttnFwdBase;
    static constexpr const char* kName = "Bf16SparseAttnFwdMlaTail160";
    static constexpr bool kMlaTail160  = true;
};

class Bf16SparseAttnFwdMlaTail256 final : public Bf16SparseAttnFwdBase<Bf16SparseAttnFwdMlaTail256> {
  public:
    using Bf16SparseAttnFwdBase<Bf16SparseAttnFwdMlaTail256>::Bf16SparseAttnFwdBase;
    static constexpr const char* kName = "Bf16SparseAttnFwdMlaTail256";
    static constexpr bool kMlaTail256  = true;
};

class Bf16SparseAttnFwdMlaPartial2 final : public Bf16SparseAttnFwdBase<Bf16SparseAttnFwdMlaPartial2> {
  public:
    using Bf16SparseAttnFwdBase<Bf16SparseAttnFwdMlaPartial2>::Bf16SparseAttnFwdBase;
    static constexpr const char* kName = "Bf16SparseAttnFwdMlaPartial2";
    static constexpr bool kMlaPartial2 = true;
};

class Bf16SparseAttnFwdMlaPartial4 final : public Bf16SparseAttnFwdBase<Bf16SparseAttnFwdMlaPartial4> {
  public:
    using Bf16SparseAttnFwdBase<Bf16SparseAttnFwdMlaPartial4>::Bf16SparseAttnFwdBase;
    static constexpr const char* kName = "Bf16SparseAttnFwdMlaPartial4";
    static constexpr bool kMlaPartial4 = true;
};

class Bf16SparseAttnFwdShortTwoPass final : public Bf16SparseAttnFwdBase<Bf16SparseAttnFwdShortTwoPass> {
  public:
    using Bf16SparseAttnFwdBase<Bf16SparseAttnFwdShortTwoPass>::Bf16SparseAttnFwdBase;
    static constexpr const char* kName  = "Bf16SparseAttnFwdShortTwoPass";
    static constexpr bool kShortTwoPass = true;
};

class Bf16SparseAttnFwdCsaPadded final : public Bf16SparseAttnFwdBase<Bf16SparseAttnFwdCsaPadded> {
  public:
    using Bf16SparseAttnFwdBase<Bf16SparseAttnFwdCsaPadded>::Bf16SparseAttnFwdBase;
    static constexpr const char* kName = "Bf16SparseAttnFwdCsaPadded";
    static constexpr bool kCsaPadded   = true;
};

// D576 finite-input classifier plus guarded per-query reuse. Architecture-specific
// V prefetch/rescale scheduling is retained in the device implementation.
class Bf16SparseAttnFwdDuplicate576 final : public Bf16SparseAttnFwdBase<Bf16SparseAttnFwdDuplicate576> {
  public:
    using Bf16SparseAttnFwdBase<Bf16SparseAttnFwdDuplicate576>::Bf16SparseAttnFwdBase;
    static constexpr const char* kName  = "Bf16SparseAttnFwdDuplicate576";
    static constexpr bool kFused        = true;
    static constexpr bool kDuplicate576 = true;
};

bool launchBf16SparseAttnFwdDuplicate576(hipStream_t stream, const void* q, const void* kv, const float* sink,
                                         const int* indices, const int* lengths, void* out, float* lse, int tokens,
                                         int kv_tokens, int width, float scale, int* flags);

}  // namespace dsa
}  // namespace ftrain

#endif
