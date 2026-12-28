// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_GDN_FUSED_FORWARD_HPP_
#define FTRAIN_GDN_FUSED_FORWARD_HPP_

#include <cstdint>

#include "flash_train/gdn/detail.hpp"
#include "flash_train/gdn/problem.hpp"
#include "flash_train/primitive.hpp"

namespace ftrain {
namespace gdn {

// The GDN forward of the gfx936 fused chunk kernel, one candidate per dtype: q, k, v and out in the dtype,
// the gates in FP32, chunk 32, no workspace. The kernel computes whole V / 16 tiles, so V is a multiple
// of 16, and indexes with signed 32-bit integers.
template<class Implementation>
class GdnFusedForwardBase : public Primitive {
  public:
    static const char* name() noexcept { return Implementation::kName; }

    // Whether the call is gfx936's fused chunk shape in the implementation's dtype, every operand at its
    // elements' alignment.
    static bool isApplicable(const GdnForwardProblem& problem);

    explicit GdnFusedForwardBase(const GdnForwardProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const noexcept override { return 0; }

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void*, uint64_t workspace_bytes, hipStream_t stream) const override;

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
};

class GdnFusedForwardBf16 final : public GdnFusedForwardBase<GdnFusedForwardBf16> {
  public:
    using GdnFusedForwardBase::GdnFusedForwardBase;
    static constexpr const char* kName    = "GdnFusedForwardBf16";
    static constexpr FTrainDataType kType = FTRAIN_DATA_TYPE_BF16;
};

class GdnFusedForwardFp32 final : public GdnFusedForwardBase<GdnFusedForwardFp32> {
  public:
    using GdnFusedForwardBase::GdnFusedForwardBase;
    static constexpr const char* kName    = "GdnFusedForwardFp32";
    static constexpr FTrainDataType kType = FTRAIN_DATA_TYPE_FP32;
};

}  // namespace gdn
}  // namespace ftrain

#endif
