// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>
#include <limits>

#include "flash_train/error.hpp"
#include "flash_train/gdn/four_forward.hpp"
#include "gfx936/common/flash_train_gdn_chunk_parallel.h"
#include "gfx936/common/flash_train_gdn_state_h.h"

namespace ftrain {
namespace gdn {
namespace {

std::size_t align256(std::size_t bytes) { return (bytes + 255) & ~std::size_t(255); }

// The route's intermediates in the workspace, each 256-byte aligned: gc (fp32), w, u, v_new (bf16), the
// per-chunk states (bf16).
struct WorkspaceLayout final {
    std::size_t gc, w, u, vn, state, total;
};

WorkspaceLayout layout(int b, int s, int hv, int k, int v) {
    const std::size_t tokens = static_cast<std::size_t>(b) * s * hv;
    const std::size_t chunks = tokens / 64;
    WorkspaceLayout result{};
    std::size_t offset = 0;
    auto take          = [&](std::size_t bytes) {
        const auto start  = offset;
        offset           += align256(bytes);
        return start;
    };
    result.gc    = take(tokens * sizeof(float));
    result.w     = take(tokens * k * sizeof(std::uint16_t));
    result.u     = take(tokens * v * sizeof(std::uint16_t));
    result.vn    = take(tokens * v * sizeof(std::uint16_t));
    result.state = take(chunks * k * v * sizeof(std::uint16_t));
    result.total = offset;
    return result;
}

}  // namespace

bool GdnFourForwardBf16::isApplicable(const GdnForwardProblem& problem) {
    if (problem.getDevice().arch != "gfx936") { return false; }
    constexpr std::uint64_t limit = static_cast<std::uint64_t>(std::numeric_limits<int>::max());
    if (problem.hasState(5) || problem.hasState(7) || problem.getS() < 512 || problem.getS() % 64 != 0 ||
        (problem.getK() != 64 && problem.getK() != 128) || (problem.getV() != 64 && problem.getV() != 128) ||
        !detail::int32Shape(problem) ||
        static_cast<std::uint64_t>(problem.getB()) * problem.getHV() >
            limit / ((problem.getS() / 64) * (problem.getV() / 16))) {
        return false;
    }
    const auto valid = [&](std::size_t index, FTrainDataType expected) {
        return detail::validPort(problem.getPort(index), expected, 16);
    };
    return valid(0, FTRAIN_DATA_TYPE_BF16) && valid(1, FTRAIN_DATA_TYPE_BF16) && valid(2, FTRAIN_DATA_TYPE_BF16) &&
           valid(3, FTRAIN_DATA_TYPE_FP32) && valid(4, FTRAIN_DATA_TYPE_FP32) && valid(6, FTRAIN_DATA_TYPE_BF16);
}

GdnFourForwardBf16::GdnFourForwardBf16(const GdnForwardProblem& problem) {
    q_            = static_cast<const std::uint16_t*>(problem.getMemory(0));
    k_            = static_cast<const std::uint16_t*>(problem.getMemory(1));
    v_            = static_cast<const std::uint16_t*>(problem.getMemory(2));
    g_            = static_cast<const float*>(problem.getMemory(3));
    beta_         = static_cast<const float*>(problem.getMemory(4));
    out_          = static_cast<std::uint16_t*>(problem.getMemory(6));
    b_            = static_cast<int>(problem.getB());
    s_            = static_cast<int>(problem.getS());
    h_            = static_cast<int>(problem.getH());
    hv_           = static_cast<int>(problem.getHV());
    kdim_         = static_cast<int>(problem.getK());
    vdim_         = static_cast<int>(problem.getV());
    scale_        = problem.getScale();
    layout_bytes_ = layout(b_, s_, hv_, kdim_, vdim_).total;
}

void GdnFourForwardBf16::execute(void* workspace, uint64_t, hipStream_t stream) const {
    auto* base   = static_cast<char*>(detail::alignTo16(workspace));
    const auto l = layout(b_, s_, hv_, kdim_, vdim_);
    auto* gc     = reinterpret_cast<float*>(base + l.gc);
    auto* w      = reinterpret_cast<std::uint16_t*>(base + l.w);
    auto* u      = reinterpret_cast<std::uint16_t*>(base + l.u);
    auto* vn     = reinterpret_cast<std::uint16_t*>(base + l.vn);
    auto* state  = reinterpret_cast<std::uint16_t*>(base + l.state);
    const FlashTrainGDNIntraArgs intra{k_, v_, g_, beta_, w, u, gc, b_, s_, h_, hv_, kdim_, vdim_, nullptr};
    int status = flash_train_gdn_intra_bf16(&intra, stream);
    if (status == 0) {
        const FlashTrainGDNStateHArgs state_args{
            k_, w, u, gc, nullptr, state, vn, nullptr, b_, s_, h_, hv_, kdim_, vdim_, 0, 1};
        status = flash_train_gdn_state_h_bf16(&state_args, stream);
    }
    if (status == 0) {
        const FlashTrainGDNChunkOArgs output_args{q_, k_, vn, state, gc, out_, b_, s_, h_, hv_, kdim_, vdim_, scale_};
        status = flash_train_gdn_chunk_o_bf16(&output_args, stream);
    }
    if (status != 0) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "GDN four-kernel launch failed (status %d)", status);
    }
}

}  // namespace gdn
}  // namespace ftrain
