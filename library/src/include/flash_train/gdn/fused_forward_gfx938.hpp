// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_GDN_FUSED_FORWARD_GFX938_HPP_
#define FTRAIN_GDN_FUSED_FORWARD_GFX938_HPP_

#include <cstdint>

#include "flash_train/gdn/detail.hpp"
#include "flash_train/gdn/problem.hpp"
#include "flash_train/primitive.hpp"

namespace ftrain {
namespace gdn {

// The GDN forward of the gfx938 archive entry, which dispatches its fused, four-kernel and padded routes
// itself, so one candidate stands for the architecture. The entry's routes carve their intermediates out of
// the workspace the caller passes: the fused kernel needs none, the four-kernel route and the padding path
// the bytes the entry reports for the call's shape, dtypes and state ports. A workspace the caller does not
// align to 16 bytes is aligned inside execute, which the requirement's 16 spare bytes pay for.
template<class Implementation>
class GdnFusedForwardGfx938Base : public Primitive {
  public:
    static const char* name() noexcept { return Implementation::kName; }

    // Whether the call runs on gfx938 in the entry's own gate, every operand in the implementation's dtype and
    // naturally aligned, and the entry able to index it with 32-bit integers.
    static bool isApplicable(const GdnForwardProblem& problem);

    explicit GdnFusedForwardGfx938Base(const GdnForwardProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const noexcept override { return detail::workspaceBytes(entry_bytes_); }

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;

    const void* q_     = nullptr;
    const void* k_     = nullptr;
    const void* v_     = nullptr;
    const float* g_    = nullptr;
    const float* beta_ = nullptr;
    const float* h0_   = nullptr;
    void* out_         = nullptr;
    float* ht_         = nullptr;
    int b_ = 0, s_ = 0, h_ = 0, hv_ = 0, kdim_ = 0, vdim_ = 0;
    float scale_ = 0.0F;
    // The bytes the entry carves out; the Primitive asks for 16 more when they are nonzero.
    uint64_t entry_bytes_ = 0;
};

class GdnFusedForwardBf16Gfx938 final : public GdnFusedForwardGfx938Base<GdnFusedForwardBf16Gfx938> {
  public:
    using GdnFusedForwardGfx938Base::GdnFusedForwardGfx938Base;
    static constexpr const char* kName    = "GdnFusedForwardBf16Gfx938";
    static constexpr FTrainDataType kType = FTRAIN_DATA_TYPE_BF16;
};

class GdnFusedForwardFp32Gfx938 final : public GdnFusedForwardGfx938Base<GdnFusedForwardFp32Gfx938> {
  public:
    using GdnFusedForwardGfx938Base::GdnFusedForwardGfx938Base;
    static constexpr const char* kName    = "GdnFusedForwardFp32Gfx938";
    static constexpr FTrainDataType kType = FTRAIN_DATA_TYPE_FP32;
};

}  // namespace gdn
}  // namespace ftrain

#endif
