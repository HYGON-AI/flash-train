// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/h_post_bda_bwd/bf16_h_post_bda_bwd.hpp"

namespace ftrain {
namespace mhc {
namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation, bool REDUCE_BIAS, bool FP32_MAPPING>
Bf16HPostBdaBwdLaunch bindStreams(int streams) {
    if constexpr (Implementation::kGeneric) {
        return &launchBf16HPostBdaBwd<Implementation, 1, 1, REDUCE_BIAS, FP32_MAPPING>;
    } else {
        constexpr int chunk = Implementation::kChunk;
        switch (streams) {
            case 2:
                if constexpr (chunk <= 2 && 2 % chunk == 0)
                    return &launchBf16HPostBdaBwd<Implementation, 2, chunk, REDUCE_BIAS, FP32_MAPPING>;
                break;
            case 4:
                if constexpr (chunk <= 4 && 4 % chunk == 0)
                    return &launchBf16HPostBdaBwd<Implementation, 4, chunk, REDUCE_BIAS, FP32_MAPPING>;
                break;
            case 8:
                if constexpr (!Implementation::kCoalesced1 && !Implementation::kCoalesced4 && chunk <= 8 &&
                              8 % chunk == 0)
                    return &launchBf16HPostBdaBwd<Implementation, 8, chunk, REDUCE_BIAS, FP32_MAPPING>;
                break;
            case 16:
                if constexpr (!Implementation::kCoalesced1 && !Implementation::kCoalesced4 && chunk <= 8 &&
                              16 % chunk == 0)
                    return &launchBf16HPostBdaBwd<Implementation, 16, chunk, REDUCE_BIAS, FP32_MAPPING>;
                break;
        }
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured streams do not support this fixed chunk");
    }
}

template<class Implementation, bool FP32_MAPPING>
Bf16HPostBdaBwdLaunch bindBf16HPostBdaBwd(int streams, bool reduce_bias) {
    return reduce_bias ? bindStreams<Implementation, true, FP32_MAPPING>(streams)
                       : bindStreams<Implementation, false, FP32_MAPPING>(streams);
}

bool supportsShape(const HPostBdaBwdProblem& problem) noexcept {
    return problem.getStreams() > 0 && problem.getStreams() <= 32;
}

}  // namespace

template<class Implementation>
bool Bf16HPostBdaBwdBase<Implementation>::isApplicable(const HPostBdaBwdProblem& problem) {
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
               ((!Implementation::kVectorized1 && !Implementation::kVectorized4) || problem.getChannels() % 8 == 0)))) {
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

    const auto mapping_type = problem.getHResDataType();
    const bool stored_bias  = problem.getGradBiasDataType() == FTRAIN_DATA_TYPE_BF16;
    if (mapping_type != FTRAIN_DATA_TYPE_BF16 && mapping_type != FTRAIN_DATA_TYPE_FP32) { return false; }
    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return false; }
    if (problem.getGradOutputDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getResidualDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getXDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getHResDataType() != mapping_type || problem.getHPostDataType() != mapping_type ||
        problem.getGradResidualDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getGradXDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getGradHResDataType() != mapping_type ||
        problem.getGradHPostDataType() != mapping_type ||
        (!stored_bias && problem.getGradBiasDataType() != FTRAIN_DATA_TYPE_FP32)) {
        return false;
    }
    const auto mapping_alignment = mapping_type == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t);
    if (reinterpret_cast<std::uintptr_t>(problem.getGradOutputMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getResidualMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getXMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHResMemory()) % mapping_alignment != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHPostMemory()) % mapping_alignment != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradResidualMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradXMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradHResMemory()) % mapping_alignment != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradHPostMemory()) % mapping_alignment != 0) {
        return false;
    }
    // nullptr omits the separate bias-gradient output and its reduction.
    if (problem.getGradBiasMemory() != nullptr && reinterpret_cast<std::uintptr_t>(problem.getGradBiasMemory()) %
                                                          (stored_bias ? alignof(std::uint16_t) : alignof(float)) !=
                                                      0) {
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
std::uint64_t Bf16HPostBdaBwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
Bf16HPostBdaBwdBase<Implementation>::Bf16HPostBdaBwdBase(const HPostBdaBwdProblem& problem) {
    grad_output_     = problem.getGradOutputMemory();
    residual_        = problem.getResidualMemory();
    x_               = problem.getXMemory();
    bias_            = static_cast<const float*>(problem.getBiasMemory());
    h_res_           = problem.getHResMemory();
    h_post_          = problem.getHPostMemory();
    grad_residual_   = problem.getGradResidualMemory();
    grad_x_          = problem.getGradXMemory();
    grad_h_res_      = problem.getGradHResMemory();
    grad_h_post_     = problem.getGradHPostMemory();
    grad_bias_       = problem.getGradBiasMemory();
    batch_stride_    = static_cast<int>(problem.getBatchStride());
    num_streams_     = static_cast<int>(problem.getStreams());
    channels_        = static_cast<int>(problem.getChannels());
    has_bias_        = problem.hasBias();
    reduce_bias_     = problem.hasBiasGradient();
    stored_bias_     = reduce_bias_ && problem.getGradBiasDataType() == FTRAIN_DATA_TYPE_BF16;
    workspace_bytes_ = 0;
    if constexpr (Implementation::kBiasColumns == 16) {
        const int tiles = (batch_stride_ - 1) / HPostBdaBwdProblem::kBiasTileRows + 1;
        if (reduce_bias_ && channels_ >= 128 && tiles <= 65535) {
            if (batch_stride_ > 512 || (batch_stride_ >= HPostBdaBwdProblem::kBiasTileRows &&
                                        problem.hasNarrowBf16BiasShape() && (problem.getDevice().arch == "gfx938")))
                workspace_bytes_ = static_cast<std::uint64_t>(tiles) * channels_ * sizeof(float);
        }
    }
    if (stored_bias_) {
        const int tiles  = (batch_stride_ - 1) / HPostBdaBwdProblem::kLowpStoredBiasTileRows + 1;
        workspace_bytes_ = tiles > 1 && tiles <= 65535 && channels_ >= 128
                               ? static_cast<std::uint64_t>(tiles) * channels_ * sizeof(float)
                               : 0;
    }
    launch_ = problem.getHResDataType() == FTRAIN_DATA_TYPE_FP32
                  ? bindBf16HPostBdaBwd<Implementation, true>(num_streams_, reduce_bias_)
                  : bindBf16HPostBdaBwd<Implementation, false>(num_streams_, reduce_bias_);
}

template<class Implementation>
void Bf16HPostBdaBwdBase<Implementation>::execute(void* workspace, uint64_t, hipStream_t stream) const {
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
                                  getRequiredWorkspaceBytes() ? static_cast<float*>(workspace) : nullptr,
                                  stored_bias_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "HPostBdaBwd kernel rejected a shape its applicability check accepted");
    }
}

template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdCoalesced1>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdCoalesced4>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwd>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTiled1>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTiled4>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdVectorized1>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdVectorized4>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdBias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTiled1Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTiled1Chunk2>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTiled1Chunk2Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTiled1Chunk4>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTiled1Chunk4Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTiled1Chunk8>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTiled1Chunk8Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTiled4Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTiled4Chunk2>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTiled4Chunk2Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTiled4Chunk4>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTiled4Chunk4Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTiled4Chunk8>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTiled4Chunk8Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdVectorized1Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdVectorized1Chunk2>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdVectorized1Chunk2Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdVectorized1Chunk4>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdVectorized1Chunk4Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdVectorized1Chunk8>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdVectorized1Chunk8Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdVectorized4Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdVectorized4Chunk2>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdVectorized4Chunk2Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdVectorized4Chunk4>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdVectorized4Chunk4Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdVectorized4Chunk8>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdVectorized4Chunk8Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdCoalesced1Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdCoalesced1Chunk2>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdCoalesced1Chunk2Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdCoalesced1Chunk4>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdCoalesced1Chunk4Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdCoalesced4Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdCoalesced4Chunk2>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdCoalesced4Chunk2Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdCoalesced4Chunk4>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdCoalesced4Chunk4Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTileB1>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTileB1Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTileB2>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTileB2Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTileB4>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTileB4Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTileB8>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTileB8Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTileB16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTileB16Bias16>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTileB32>;
template class Bf16HPostBdaBwdBase<Bf16HPostBdaBwdTileB32Bias16>;

}  // namespace mhc
}  // namespace ftrain
