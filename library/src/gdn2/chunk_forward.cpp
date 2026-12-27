// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <limits>

#include "flash_train/error.hpp"
#include "flash_train/gdn2/chunk_forward.hpp"
#include "gfx936/common/flash_train_gdn2_chunk.h"

namespace ftrain {
namespace gdn2 {

bool Gdn2ChunkForwardBf16::isApplicable(const gdn::Gdn2ForwardProblem& problem) {
    if (problem.getDevice().arch != "gfx936") { return false; }
    constexpr std::uint64_t limit = static_cast<std::uint64_t>(std::numeric_limits<int>::max());
    if (problem.getS() < 512 || problem.getS() % 64 != 0 || (problem.getK() != 64 && problem.getK() != 128) ||
        (problem.getV() != 64 && problem.getV() != 128) || !gdn::detail::int32Shape(problem) ||
        static_cast<std::uint64_t>(problem.getB()) * problem.getHV() >
            limit / ((problem.getS() / 64) * (problem.getV() / 32))) {
        return false;
    }
    const auto valid = [&](std::size_t index, FTrainDataType expected) {
        return gdn::detail::validPort(problem.getPort(index), expected, 16);
    };
    constexpr FTrainDataType bf16 = FTRAIN_DATA_TYPE_BF16, fp32 = FTRAIN_DATA_TYPE_FP32;
    return valid(0, bf16) && valid(1, bf16) && valid(2, bf16) && valid(3, fp32) && valid(4, fp32) && valid(5, fp32) &&
           valid(6, bf16);
}

Gdn2ChunkForwardBf16::Gdn2ChunkForwardBf16(const gdn::Gdn2ForwardProblem& problem) {
    q_           = static_cast<const std::uint16_t*>(problem.getMemory(0));
    k_           = static_cast<const std::uint16_t*>(problem.getMemory(1));
    v_           = static_cast<const std::uint16_t*>(problem.getMemory(2));
    g_           = static_cast<const float*>(problem.getMemory(3));
    b_gate_      = static_cast<const float*>(problem.getMemory(4));
    w_           = static_cast<const float*>(problem.getMemory(5));
    out_         = static_cast<std::uint16_t*>(problem.getMemory(6));
    b_           = static_cast<int>(problem.getB());
    s_           = static_cast<int>(problem.getS());
    h_           = static_cast<int>(problem.getH());
    hv_          = static_cast<int>(problem.getHV());
    kdim_        = static_cast<int>(problem.getK());
    vdim_        = static_cast<int>(problem.getV());
    scale_       = problem.getScale();
    entry_bytes_ = flash_train_gdn2_chunk_workspace_bytes(b_, s_, hv_, kdim_, vdim_);
}

void Gdn2ChunkForwardBf16::execute(void* workspace, uint64_t, hipStream_t stream) const {
    const int status = flash_train_gdn2_chunk_forward_bf16(q_,
                                                           k_,
                                                           v_,
                                                           g_,
                                                           b_gate_,
                                                           w_,
                                                           out_,
                                                           b_,
                                                           s_,
                                                           h_,
                                                           hv_,
                                                           kdim_,
                                                           vdim_,
                                                           scale_,
                                                           gdn::detail::alignTo16(workspace),
                                                           static_cast<std::size_t>(entry_bytes_),
                                                           stream);
    if (status != 0) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "GDN2 chunk forward launch failed (status %d)", status);
    }
}

}  // namespace gdn2
}  // namespace ftrain
