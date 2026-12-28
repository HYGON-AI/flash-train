// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_GDN2_CHUNK_BACKWARD_HPP_
#define FTRAIN_GDN2_CHUNK_BACKWARD_HPP_

#include <cstdint>

#include "flash_train/gdn/detail.hpp"
#include "flash_train/gdn/problem.hpp"
#include "flash_train/primitive.hpp"

namespace ftrain {
namespace gdn2 {

// The GDN2 backward of the gfx936 archive entry: the four-kernel chunked route, dAv -> dhu -> wy_dqkg ->
// intra, chunk 64, bf16 in q, k, v, d_o and the gradients dq, dk, dv, db and dw with FP32 gates and dg. The
// route's buffers, the forward route's among them, come out of the workspace the caller passes, the bytes
// the entry reports for the shape, aligned to 16 inside execute.
class Gdn2ChunkBackwardBf16 final : public Primitive {
  public:
    static const char* name() noexcept { return "Gdn2ChunkBackwardBf16"; }

    // Whether the call is gfx936's chunk shape, S a multiple of 64 and at least 512 with K and V in {64, 128},
    // bf16 in q, k, v, d_o, dq, dk, dv, db and dw with FP32 g, b and dg, every operand 16-byte aligned, and
    // the dimensions fit signed 32-bit integers.
    static bool isApplicable(const gdn::Gdn2BackwardProblem& problem);

    explicit Gdn2ChunkBackwardBf16(const gdn::Gdn2BackwardProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const noexcept override { return gdn::detail::workspaceBytes(entry_bytes_); }

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;

    const std::uint16_t* q_  = nullptr;
    const std::uint16_t* k_  = nullptr;
    const std::uint16_t* v_  = nullptr;
    const float* g_          = nullptr;
    const float* b_gate_     = nullptr;
    const float* w_          = nullptr;
    const std::uint16_t* do_ = nullptr;
    std::uint16_t* dq_       = nullptr;
    std::uint16_t* dk_       = nullptr;
    std::uint16_t* dv_       = nullptr;
    float* dg_               = nullptr;
    std::uint16_t* db_       = nullptr;
    std::uint16_t* dw_       = nullptr;
    int b_ = 0, s_ = 0, h_ = 0, hv_ = 0, kdim_ = 0, vdim_ = 0;
    float scale_ = 0.0F;
    // The bytes the entry carves out; the Primitive asks for 16 more when they are nonzero.
    uint64_t entry_bytes_ = 0;
};

}  // namespace gdn2
}  // namespace ftrain

#endif
