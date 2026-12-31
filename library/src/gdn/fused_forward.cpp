// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <limits>

#include "flash_train/error.hpp"
#include "flash_train/gdn/fused_forward.hpp"
#include "gfx936/common/flash_train_gdn_chunk.h"

namespace ftrain {
namespace gdn {

template<class Implementation>
bool GdnFusedForwardBase<Implementation>::isApplicable(const GdnForwardProblem& problem) {
    if (problem.getDevice().arch != "gfx936") { return false; }
    constexpr std::uint64_t limit = static_cast<std::uint64_t>(std::numeric_limits<int>::max());
    if (!detail::int32Shape(problem) || problem.getHV() == 0 || problem.getV() < 16 || problem.getS() % 32 != 0 ||
        problem.getK() > 128 || problem.getV() % 16 != 0 || problem.getB() > limit / problem.getHV() ||
        static_cast<std::uint64_t>(problem.getB()) * problem.getHV() > limit / (problem.getV() / 16)) {
        return false;
    }
    const FTrainDataType type = Implementation::kType;
    const auto valid          = [&](std::size_t index, FTrainDataType expected) {
        return detail::validPort(problem.getPort(index), expected, detail::naturalAlignment(expected));
    };
    return valid(0, type) && valid(1, type) && valid(2, type) && valid(3, FTRAIN_DATA_TYPE_FP32) &&
           valid(4, FTRAIN_DATA_TYPE_FP32) && valid(6, type) &&
           (!problem.hasState(5) || valid(5, FTRAIN_DATA_TYPE_FP32)) &&
           (!problem.hasState(7) || valid(7, FTRAIN_DATA_TYPE_FP32));
}

template<class Implementation>
GdnFusedForwardBase<Implementation>::GdnFusedForwardBase(const GdnForwardProblem& problem) {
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
}

template<class Implementation>
void GdnFusedForwardBase<Implementation>::execute(void*, uint64_t, hipStream_t stream) const {
    const FlashTrainGDNChunkShape shape{b_, s_, h_, hv_, kdim_, vdim_, 32};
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
                                                           stream);
    }
    if (status != FLASH_TRAIN_GDN_CHUNK_SUCCESS) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "GDN fused forward launch failed (status %d)", status);
    }
}

template class GdnFusedForwardBase<GdnFusedForwardBf16>;
template class GdnFusedForwardBase<GdnFusedForwardFp32>;

}  // namespace gdn
}  // namespace ftrain
