// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_GDN2_CHUNK_FORWARD_HPP_
#define FTRAIN_GDN2_CHUNK_FORWARD_HPP_

#include <cstdint>

#include "flash_train/gdn/detail.hpp"
#include "flash_train/gdn/problem.hpp"
#include "flash_train/primitive.hpp"

namespace ftrain {
namespace gdn2 {

// The GDN2 forward of the gfx936 archive entry: the three-kernel chunked route, intra -> state_h -> chunk_o,
// chunk 64, bf16 in q, k, v and out with the gates in FP32, for long sequences. The route's intermediates
// come out of the workspace the caller passes, the bytes the entry reports for the shape, aligned to 16
// inside execute.
class Gdn2ChunkForwardBf16 final : public Primitive {
  public:
    static const char* name() noexcept { return "Gdn2ChunkForwardBf16"; }

    // Whether the call is gfx936's chunk shape, S a multiple of 64 and at least 512 with K and V in {64, 128},
    // bf16 in q, k, v and out with FP32 gates, every operand 16-byte aligned, and the dimensions fit signed
    // 32-bit integers.
    static bool isApplicable(const gdn::Gdn2ForwardProblem& problem);

    explicit Gdn2ChunkForwardBf16(const gdn::Gdn2ForwardProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const noexcept override { return gdn::detail::workspaceBytes(entry_bytes_); }

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;

    const std::uint16_t* q_ = nullptr;
    const std::uint16_t* k_ = nullptr;
    const std::uint16_t* v_ = nullptr;
    const float* g_         = nullptr;
    const float* b_gate_    = nullptr;
    const float* w_         = nullptr;
    std::uint16_t* out_     = nullptr;
    int b_ = 0, s_ = 0, h_ = 0, hv_ = 0, kdim_ = 0, vdim_ = 0;
    float scale_ = 0.0F;
    // The bytes the entry carves out; the Primitive asks for 16 more when they are nonzero.
    uint64_t entry_bytes_ = 0;
};

}  // namespace gdn2
}  // namespace ftrain

#endif
