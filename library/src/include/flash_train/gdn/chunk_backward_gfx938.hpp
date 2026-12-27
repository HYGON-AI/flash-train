// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_GDN_CHUNK_BACKWARD_GFX938_HPP_
#define FTRAIN_GDN_CHUNK_BACKWARD_GFX938_HPP_

#include <cstdint>

#include "flash_train/gdn/detail.hpp"
#include "flash_train/gdn/problem.hpp"
#include "flash_train/primitive.hpp"

namespace ftrain {
namespace gdn {

// The GDN backward of the gfx938 archive entry: chunk 64, bf16, FP32 gates, every operand 16-byte aligned,
// any S >= 1 with K and V at most 128 (V = 256 on the native path): the entry pads and crops inside its
// workspace. The stage buffers come out of the workspace the caller passes, the bytes the entry reports for
// the call's shape and h0, then two 256-byte aligned buffers for the gradients of the final and the initial
// state, which the caller gives and takes in the K-first layout and the entry reads and writes V-first. The
// workspace is aligned to 16 inside execute.
class GdnChunkBackwardBf16Gfx938 final : public Primitive {
  public:
    static const char* name() noexcept { return "GdnChunkBackwardBf16Gfx938"; }

    // Whether the call is gfx938's chunk backward shape in the entry's own gate, bf16 in q, k, v, d_o, dq,
    // dk and dv with FP32 gates and gradients, every operand 16-byte aligned, and B * HV fitting an int32_t.
    static bool isApplicable(const GdnBackwardProblem& problem);

    explicit GdnChunkBackwardBf16Gfx938(const GdnBackwardProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const noexcept override { return detail::workspaceBytes(workspace_bytes_); }

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;

    const std::uint16_t* q_  = nullptr;
    const std::uint16_t* k_  = nullptr;
    const std::uint16_t* v_  = nullptr;
    const float* g_          = nullptr;
    const float* beta_       = nullptr;
    const std::uint16_t* do_ = nullptr;
    const float* h0_         = nullptr;
    const float* dht_        = nullptr;
    std::uint16_t* dq_       = nullptr;
    std::uint16_t* dk_       = nullptr;
    std::uint16_t* dv_       = nullptr;
    float* dg_               = nullptr;
    float* dbeta_            = nullptr;
    float* dh0_              = nullptr;
    int b_ = 0, s_ = 0, h_ = 0, hv_ = 0, kdim_ = 0, vdim_ = 0;
    float scale_ = 0.0F;
    // The entry's bytes, then the state transposes at their offsets; 16 more for the alignment.
    uint64_t core_bytes_      = 0;
    uint64_t dht_offset_      = 0;
    uint64_t dh0_offset_      = 0;
    uint64_t workspace_bytes_ = 0;
};

}  // namespace gdn
}  // namespace ftrain

#endif
