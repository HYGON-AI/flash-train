// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <limits>

#include "flash_train/error.hpp"
#include "flash_train/gdn/chunk_backward_gfx938.hpp"
#include "gfx938/common/flash_train_gdn_bwd_entry.h"

namespace ftrain {

// The state-layout transpose of bf16/state_transpose.hip, in ftrain::gfx938 so the combined build never
// links it with gfx936's: between the caller's K-first [B,HV,K,V] and the entry's V-first [B,HV,V,K].
namespace gfx938 {
int transposeGdnState(const float* source, float* target, int b, int hv, int k, int v, bool to_v_first,
                      hipStream_t stream);
}  // namespace gfx938

namespace gdn {

bool GdnChunkBackwardBf16Gfx938::isApplicable(const GdnBackwardProblem& problem) {
    if (problem.getDevice().arch != "gfx938") { return false; }
    constexpr std::uint64_t limit = static_cast<std::uint64_t>(std::numeric_limits<int>::max());
    if (!detail::int32Shape(problem)) { return false; }
    // The archive's own backward gate (its applicability rule is independent of the forward route; V = 256
    // only on the native path, other shapes with V <= 128 padded internally) is the single source of truth;
    // it keeps B, H, HV positive, which the product guard below divides by.
    const FlashTrainGDNChunkShape shape{static_cast<int>(problem.getB()),
                                        static_cast<int>(problem.getS()),
                                        static_cast<int>(problem.getH()),
                                        static_cast<int>(problem.getHV()),
                                        static_cast<int>(problem.getK()),
                                        static_cast<int>(problem.getV()),
                                        0};
    if (flash_train_gdn_chunk_backward_supported(shape) == 0) { return false; }
    if (problem.getB() > limit / problem.getHV()) { return false; }
    const auto valid = [&](std::size_t index, FTrainDataType expected) {
        return detail::validPort(problem.getPort(index), expected, 16);
    };
    constexpr FTrainDataType bf16 = FTRAIN_DATA_TYPE_BF16, fp32 = FTRAIN_DATA_TYPE_FP32;
    return valid(0, bf16) && valid(1, bf16) && valid(2, bf16) && valid(3, fp32) && valid(4, fp32) && valid(5, bf16) &&
           valid(8, bf16) && valid(9, bf16) && valid(10, bf16) && valid(11, fp32) && valid(12, fp32) &&
           (!problem.hasState(6) || valid(6, fp32)) && (!problem.hasState(7) || valid(7, fp32)) &&
           (!problem.hasState(13) || valid(13, fp32));
}

GdnChunkBackwardBf16Gfx938::GdnChunkBackwardBf16Gfx938(const GdnBackwardProblem& problem) {
    q_     = static_cast<const std::uint16_t*>(problem.getMemory(0));
    k_     = static_cast<const std::uint16_t*>(problem.getMemory(1));
    v_     = static_cast<const std::uint16_t*>(problem.getMemory(2));
    g_     = static_cast<const float*>(problem.getMemory(3));
    beta_  = static_cast<const float*>(problem.getMemory(4));
    do_    = static_cast<const std::uint16_t*>(problem.getMemory(5));
    h0_    = problem.hasState(6) ? static_cast<const float*>(problem.getMemory(6)) : nullptr;
    dht_   = problem.hasState(7) ? static_cast<const float*>(problem.getMemory(7)) : nullptr;
    dq_    = static_cast<std::uint16_t*>(problem.getMemory(8));
    dk_    = static_cast<std::uint16_t*>(problem.getMemory(9));
    dv_    = static_cast<std::uint16_t*>(problem.getMemory(10));
    dg_    = static_cast<float*>(problem.getMemory(11));
    dbeta_ = static_cast<float*>(problem.getMemory(12));
    dh0_   = problem.hasState(13) ? static_cast<float*>(problem.getMemory(13)) : nullptr;
    b_     = static_cast<int>(problem.getB());
    s_     = static_cast<int>(problem.getS());
    h_     = static_cast<int>(problem.getH());
    hv_    = static_cast<int>(problem.getHV());
    kdim_  = static_cast<int>(problem.getK());
    vdim_  = static_cast<int>(problem.getV());
    scale_ = problem.getScale();
    const FlashTrainGDNChunkShape shape{b_, s_, h_, hv_, kdim_, vdim_, 0};
    core_bytes_              = flash_train_gdn_chunk_backward_workspace_bytes(shape, h0_ != nullptr);
    const auto state_bytes   = static_cast<std::uint64_t>(b_) * hv_ * kdim_ * vdim_ * sizeof(float);
    const auto aligned_state = (state_bytes + 255) & ~std::uint64_t(255);
    workspace_bytes_         = core_bytes_;
    if (dht_) {
        dht_offset_       = workspace_bytes_;
        workspace_bytes_ += aligned_state;
    }
    if (dh0_) {
        dh0_offset_       = workspace_bytes_;
        workspace_bytes_ += aligned_state;
    }
}

void GdnChunkBackwardBf16Gfx938::execute(void* workspace, uint64_t, hipStream_t stream) const {
    auto* base        = static_cast<char*>(detail::alignTo16(workspace));
    auto* dht_v_first = dht_ ? reinterpret_cast<float*>(base + dht_offset_) : nullptr;
    auto* dh0_v_first = dh0_ ? reinterpret_cast<float*>(base + dh0_offset_) : nullptr;
    if (dht_ && gfx938::transposeGdnState(dht_, dht_v_first, b_, hv_, kdim_, vdim_, true, stream) != 0) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "GDN dht transpose launch failed");
    }
    const FlashTrainGDNChunkBackwardArgs args{
        q_,
        k_,
        v_,
        g_,
        beta_,
        do_,
        h0_,
        dht_v_first,
        dq_,
        dk_,
        dv_,
        dg_,
        dbeta_,
        dh0_v_first,
        {b_, s_, h_, hv_, kdim_, vdim_, 0},
        scale_
    };
    const int status =
        flash_train_gdn_chunk_bf16_backward_launch(&args, base, static_cast<std::size_t>(core_bytes_), stream);
    if (status != FLASH_TRAIN_GDN_CHUNK_SUCCESS) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "GDN chunk backward launch failed (status %d)", status);
    }
    if (dh0_ && gfx938::transposeGdnState(dh0_v_first, dh0_, b_, hv_, kdim_, vdim_, false, stream) != 0) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "GDN dh0 transpose launch failed");
    }
}

}  // namespace gdn
}  // namespace ftrain
