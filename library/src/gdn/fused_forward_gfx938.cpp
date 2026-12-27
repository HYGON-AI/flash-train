// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/gdn/detail.hpp"
#include "flash_train/gdn/fused_forward_gfx938.hpp"
#include "gfx938/common/flash_train_gdn_chunk.h"

namespace ftrain {
namespace gdn {

template<class Implementation>
bool GdnFusedForwardGfx938Base<Implementation>::isApplicable(const GdnForwardProblem& problem) {
    if (problem.getDevice().arch != "gfx938") { return false; }
    if (!detail::int32Shape(problem)) { return false; }
    constexpr std::uint64_t limit = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
    // The archive's own shape gate (any S >= 1 via the padded route, 1 <= K <= 128, HV % H == 0) is the single
    // source of truth, with one addition: its native route accepts any V but its kernel computes V / VT whole
    // tiles, so a V above the padded cap (256) that is not a multiple of 16 would be silently cropped.
    // Numerics were verified for V = 320 on this route; such V must stay a multiple of 16.
    if (problem.getV() > 256 && problem.getV() % 16 != 0) { return false; }
    const FlashTrainGDNChunkShape shape{static_cast<int>(problem.getB()),
                                        static_cast<int>(problem.getS()),
                                        static_cast<int>(problem.getH()),
                                        static_cast<int>(problem.getHV()),
                                        static_cast<int>(problem.getK()),
                                        static_cast<int>(problem.getV()),
                                        32};
    if (flash_train_gdn_chunk_supported(shape) == 0) { return false; }
    if (problem.getB() > limit / problem.getHV() ||
        static_cast<std::uint64_t>(problem.getB()) * problem.getHV() > limit / problem.getV()) {
        return false;
    }
    const FTrainDataType type = Implementation::kType;
    const auto valid          = [&](std::size_t index, FTrainDataType expected) {
        return detail::validPort(problem.getPort(index), expected, detail::naturalAlignment(expected));
    };
    if (!valid(0, type) || !valid(1, type) || !valid(2, type) || !valid(3, FTRAIN_DATA_TYPE_FP32) ||
        !valid(4, FTRAIN_DATA_TYPE_FP32) || !valid(6, type) ||
        (problem.hasState(5) && !valid(5, FTRAIN_DATA_TYPE_FP32)) ||
        (problem.hasState(7) && !valid(7, FTRAIN_DATA_TYPE_FP32))) {
        return false;
    }
    return true;
}

template<class Implementation>
GdnFusedForwardGfx938Base<Implementation>::GdnFusedForwardGfx938Base(const GdnForwardProblem& problem) {
    q_     = problem.getMemory(0);
    k_     = problem.getMemory(1);
    v_     = problem.getMemory(2);
    g_     = static_cast<const float*>(problem.getMemory(3));
    beta_  = static_cast<const float*>(problem.getMemory(4));
    h0_    = problem.hasState(5) ? static_cast<const float*>(problem.getMemory(5)) : nullptr;
    out_   = problem.getMemory(6);
    ht_    = problem.hasState(7) ? static_cast<float*>(problem.getMemory(7)) : nullptr;
    b_     = static_cast<int>(problem.getB());
    s_     = static_cast<int>(problem.getS());
    h_     = static_cast<int>(problem.getH());
    hv_    = static_cast<int>(problem.getHV());
    kdim_  = static_cast<int>(problem.getK());
    vdim_  = static_cast<int>(problem.getV());
    scale_ = problem.getScale();
    const FlashTrainGDNChunkShape shape{b_, s_, h_, hv_, kdim_, vdim_, 32};
    entry_bytes_ = flash_train_gdn_chunk_forward_workspace_bytes(
        shape, Implementation::kType == FTRAIN_DATA_TYPE_FP32 ? 4 : 2, h0_ != nullptr, ht_ != nullptr);
}

template<class Implementation>
void GdnFusedForwardGfx938Base<Implementation>::execute(void* workspace, uint64_t, hipStream_t stream) const {
    const FlashTrainGDNChunkShape shape{b_, s_, h_, hv_, kdim_, vdim_, 32};
    void* entry_workspace = entry_bytes_ == 0 ? nullptr : detail::alignTo16(workspace);
    int status;
    if constexpr (Implementation::kType == FTRAIN_DATA_TYPE_BF16) {
        status = flash_train_gdn_chunk_bf16_forward_launch(static_cast<const std::uint16_t*>(q_),
                                                           static_cast<const std::uint16_t*>(k_),
                                                           static_cast<const std::uint16_t*>(v_),
                                                           g_,
                                                           beta_,
                                                           h0_,
                                                           static_cast<std::uint16_t*>(out_),
                                                           ht_,
                                                           nullptr,
                                                           shape,
                                                           scale_,
                                                           entry_workspace,
                                                           entry_bytes_,
                                                           stream);
    } else {
        status = flash_train_gdn_chunk_fp32_forward_launch(static_cast<const float*>(q_),
                                                           static_cast<const float*>(k_),
                                                           static_cast<const float*>(v_),
                                                           g_,
                                                           beta_,
                                                           h0_,
                                                           static_cast<float*>(out_),
                                                           ht_,
                                                           nullptr,
                                                           shape,
                                                           scale_,
                                                           entry_workspace,
                                                           entry_bytes_,
                                                           stream);
    }
    if (status != FLASH_TRAIN_GDN_CHUNK_SUCCESS) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "GDN fused forward launch failed (status %d)", status);
    }
}

template class GdnFusedForwardGfx938Base<GdnFusedForwardBf16Gfx938>;
template class GdnFusedForwardGfx938Base<GdnFusedForwardFp32Gfx938>;

}  // namespace gdn
}  // namespace ftrain
