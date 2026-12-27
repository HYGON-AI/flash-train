// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_GDN_FOUR_FORWARD_HPP_
#define FTRAIN_GDN_FOUR_FORWARD_HPP_

#include <cstdint>

#include "flash_train/gdn/detail.hpp"
#include "flash_train/gdn/problem.hpp"
#include "flash_train/primitive.hpp"

namespace ftrain {
namespace gdn {

// The GDN forward of gfx936 in the four-kernel route: intra -> state_h -> chunk_o, FLA-style chunk 64,
// bf16, no state I/O, for long sequences. The route's intermediates, gc, w, u, v_new and the per-chunk
// states, each 256-byte aligned, come out of the workspace the caller passes, aligned to 16 inside execute.
class GdnFourForwardBf16 final : public Primitive {
  public:
    static const char* name() noexcept { return "GdnFourForwardBf16"; }

    // Whether the call is gfx936's four-kernel shape without state ports, bf16 in q, k, v and out with FP32
    // gates, every operand 16-byte aligned, and the layout's indices fit signed 32-bit integers.
    static bool isApplicable(const GdnForwardProblem& problem);

    explicit GdnFourForwardBf16(const GdnForwardProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const noexcept override { return detail::workspaceBytes(layout_bytes_); }

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;

    const std::uint16_t* q_ = nullptr;
    const std::uint16_t* k_ = nullptr;
    const std::uint16_t* v_ = nullptr;
    const float* g_         = nullptr;
    const float* beta_      = nullptr;
    std::uint16_t* out_     = nullptr;
    int b_ = 0, s_ = 0, h_ = 0, hv_ = 0, kdim_ = 0, vdim_ = 0;
    float scale_ = 0.0F;
    // The layout's bytes; the Primitive asks for 16 more.
    uint64_t layout_bytes_ = 0;
};

}  // namespace gdn
}  // namespace ftrain

#endif
