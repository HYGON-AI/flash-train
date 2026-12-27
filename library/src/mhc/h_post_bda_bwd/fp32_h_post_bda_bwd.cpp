// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/h_post_bda_bwd/fp32_h_post_bda_bwd.hpp"

namespace ftrain {
namespace mhc {
namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation, bool REDUCE_BIAS>
Fp32HPostBdaBwdLaunch bindStreams(int streams) {
    if constexpr (Implementation::kGeneric) {
        return &launchFp32HPostBdaBwd<Implementation, 1, 1, REDUCE_BIAS>;
    } else {
        constexpr int chunk = Implementation::kChunk;
        switch (streams) {
            case 2:
                if constexpr (chunk <= 2 && 2 % chunk == 0)
                    return &launchFp32HPostBdaBwd<Implementation, 2, chunk, REDUCE_BIAS>;
                break;
            case 4:
                if constexpr (chunk <= 4 && 4 % chunk == 0)
                    return &launchFp32HPostBdaBwd<Implementation, 4, chunk, REDUCE_BIAS>;
                break;
            case 8:
                if constexpr (!Implementation::kCoalesced1 && !Implementation::kCoalesced4 && chunk <= 8 &&
                              8 % chunk == 0)
                    return &launchFp32HPostBdaBwd<Implementation, 8, chunk, REDUCE_BIAS>;
                break;
            case 16:
                if constexpr (!Implementation::kCoalesced1 && !Implementation::kCoalesced4 && chunk <= 8 &&
                              16 % chunk == 0)
                    return &launchFp32HPostBdaBwd<Implementation, 16, chunk, REDUCE_BIAS>;
                break;
        }
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured streams do not support this fixed chunk");
    }
}

template<class Implementation>
Fp32HPostBdaBwdLaunch bindFp32HPostBdaBwd(int streams, bool reduce_bias) {
    return reduce_bias ? bindStreams<Implementation, true>(streams) : bindStreams<Implementation, false>(streams);
}

bool supportsShape(const HPostBdaBwdProblem& problem) noexcept {
    return problem.getStreams() > 0 && problem.getStreams() <= 32;
}

}  // namespace

template<class Implementation>
bool Fp32HPostBdaBwdBase<Implementation>::isApplicable(const HPostBdaBwdProblem& problem) {
    if constexpr (Implementation::kGeneric) {
        const auto streams = problem.getStreams();
        if (streams <= 32 && Implementation::kTileB * streams * (streams + 1) * sizeof(float) > 65536) { return false; }
    }
    if constexpr (!Implementation::kGeneric) {
        const auto streams = problem.getStreams();
        if (Implementation::kChunk > (streams == 16 ? 8 : streams) || streams % Implementation::kChunk != 0) {
            return false;
        }
    }
    if constexpr (Implementation::kBiasColumns == 16) {
        if (!problem.hasBiasGradient()) { return false; }
    }
    const bool vectorized = Implementation::kVectorized1 || Implementation::kVectorized4 ||
                            Implementation::kCoalesced1 || Implementation::kCoalesced4;
    const auto vector_addresses = reinterpret_cast<std::uintptr_t>(problem.getGradOutputMemory()) |
                                  reinterpret_cast<std::uintptr_t>(problem.getResidualMemory()) |
                                  reinterpret_cast<std::uintptr_t>(problem.getXMemory()) |
                                  reinterpret_cast<std::uintptr_t>(problem.getGradResidualMemory()) |
                                  reinterpret_cast<std::uintptr_t>(problem.getGradXMemory());
    if (vectorized && (vector_addresses & 15) != 0) { return false; }
    if (Implementation::kCoalesced1 || Implementation::kCoalesced4) {
        if (!((problem.getStreams() == 2 || problem.getStreams() == 4) && problem.getChannels() >= 512 &&
              problem.getChannels() % (computeType(problem) == FTRAIN_DATA_TYPE_FP32 ? 256 : 512) == 0)) {
            return false;
        }
    } else {
        if (!(Implementation::kGeneric ||
              ((problem.getStreams() == 2 || problem.getStreams() == 4 || problem.getStreams() == 8 ||
                problem.getStreams() == 16) &&
               ((!Implementation::kVectorized1 && !Implementation::kVectorized4) || problem.hasVectorChannels())))) {
            return false;
        }
    }

    if (problem.getChannels() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }
    if (!supportsShape(problem)) { return false; }

    // channel launch rounding adds 255 before division by 256; the expression must fit int.
    if (problem.getChannels() > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) - 255) { return false; }
    const std::uint64_t channel_tiles = (problem.getChannels() + 255) / 256;
    // The launcher and fused kernel both use int for batch * channel_tiles + batch.
    if (problem.getBatchStride() > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) / (channel_tiles + 1)) {
        return false;
    }
    // grad_bias remains nonempty for an empty batch; this implementation cannot skip that reduction.
    if (problem.getBatchStride() == 0) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_FP32) { return false; }
    if (problem.getGradOutputDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getResidualDataType() != FTRAIN_DATA_TYPE_FP32 || problem.getXDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getHResDataType() != FTRAIN_DATA_TYPE_FP32 || problem.getHPostDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getGradResidualDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getGradXDataType() != FTRAIN_DATA_TYPE_FP32 || problem.getGradHResDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getGradHPostDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getGradBiasDataType() != FTRAIN_DATA_TYPE_FP32) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getGradOutputMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getResidualMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getXMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHResMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHPostMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradResidualMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradXMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradHResMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradHPostMemory()) % alignof(float) != 0) {
        return false;
    }
    // nullptr omits the separate bias-gradient output and its reduction.
    if (problem.getGradBiasMemory() != nullptr &&
        reinterpret_cast<std::uintptr_t>(problem.getGradBiasMemory()) % alignof(float) != 0) {
        return false;
    }
    // nullptr omits bias; hasBias() disables kernel bias reads.
    if (problem.getBiasMemory() != nullptr &&
        reinterpret_cast<std::uintptr_t>(problem.getBiasMemory()) % alignof(float) != 0) {
        return false;
    }
    return true;
}

template<class Implementation>
std::uint64_t Fp32HPostBdaBwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    if constexpr (Implementation::kBiasColumns == 16) {
        constexpr int rows_per_tile = HPostBdaBwdProblem::kBiasTileRows;
        const int tiles             = (batch_stride_ - 1) / rows_per_tile + 1;
        if (reduce_bias_ && channels_ >= 128 && batch_stride_ > 512 && tiles <= 65535)
            return static_cast<std::uint64_t>(tiles) * channels_ * sizeof(float);
    }
    return 0;
}

template<class Implementation>
Fp32HPostBdaBwdBase<Implementation>::Fp32HPostBdaBwdBase(const HPostBdaBwdProblem& problem) {
    grad_output_   = problem.getGradOutputMemory();
    residual_      = problem.getResidualMemory();
    x_             = problem.getXMemory();
    bias_          = static_cast<const float*>(problem.getBiasMemory());
    h_res_         = problem.getHResMemory();
    h_post_        = problem.getHPostMemory();
    grad_residual_ = problem.getGradResidualMemory();
    grad_x_        = problem.getGradXMemory();
    grad_h_res_    = problem.getGradHResMemory();
    grad_h_post_   = problem.getGradHPostMemory();
    grad_bias_     = static_cast<float*>(problem.getGradBiasMemory());
    batch_stride_  = static_cast<int>(problem.getBatchStride());
    num_streams_   = static_cast<int>(problem.getStreams());
    channels_      = static_cast<int>(problem.getChannels());
    has_bias_      = problem.hasBias();
    reduce_bias_   = problem.hasBiasGradient();
    launch_        = bindFp32HPostBdaBwd<Implementation>(num_streams_, reduce_bias_);
}

template<class Implementation>
void Fp32HPostBdaBwdBase<Implementation>::execute(void* workspace, uint64_t, hipStream_t stream) const {
    const bool launched = launch_(stream,
                                  grad_output_,
                                  residual_,
                                  x_,
                                  bias_,
                                  h_res_,
                                  h_post_,
                                  grad_residual_,
                                  grad_x_,
                                  grad_h_res_,
                                  grad_h_post_,
                                  reduce_bias_ ? grad_bias_ : nullptr,
                                  batch_stride_,
                                  num_streams_,
                                  channels_,
                                  has_bias_,
                                  getRequiredWorkspaceBytes() ? static_cast<float*>(workspace) : nullptr);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "HPostBdaBwd kernel rejected a shape its applicability check accepted");
    }
}

template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdCoalesced1>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdCoalesced4>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwd>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTiled1>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTiled4>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdVectorized1>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdVectorized4>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdBias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTiled1Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTiled1Chunk2>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTiled1Chunk2Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTiled1Chunk4>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTiled1Chunk4Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTiled1Chunk8>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTiled1Chunk8Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTiled4Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTiled4Chunk2>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTiled4Chunk2Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTiled4Chunk4>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTiled4Chunk4Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTiled4Chunk8>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTiled4Chunk8Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdVectorized1Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdVectorized1Chunk2>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdVectorized1Chunk2Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdVectorized1Chunk4>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdVectorized1Chunk4Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdVectorized1Chunk8>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdVectorized1Chunk8Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdVectorized4Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdVectorized4Chunk2>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdVectorized4Chunk2Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdVectorized4Chunk4>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdVectorized4Chunk4Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdVectorized4Chunk8>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdVectorized4Chunk8Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdCoalesced1Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdCoalesced1Chunk2>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdCoalesced1Chunk2Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdCoalesced1Chunk4>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdCoalesced1Chunk4Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdCoalesced4Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdCoalesced4Chunk2>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdCoalesced4Chunk2Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdCoalesced4Chunk4>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdCoalesced4Chunk4Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTileB1>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTileB1Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTileB2>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTileB2Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTileB4>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTileB4Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTileB8>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTileB8Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTileB16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTileB16Bias16>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTileB32>;
template class Fp32HPostBdaBwdBase<Fp32HPostBdaBwdTileB32Bias16>;

}  // namespace mhc
}  // namespace ftrain
