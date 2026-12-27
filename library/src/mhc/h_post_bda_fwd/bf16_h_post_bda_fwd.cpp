// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/h_post_bda_fwd/bf16_h_post_bda_fwd.hpp"

namespace ftrain {
namespace mhc {
namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation, bool FP32_MAPPING>
Bf16HPostBdaFwdLaunch bindBf16HPostBdaFwd(int streams) {
    if constexpr (Implementation::kGeneric) {
        return &launchBf16HPostBdaFwd<Implementation, 0, FP32_MAPPING>;
    } else
        switch (streams) {
            case 2: return &launchBf16HPostBdaFwd<Implementation, 2, FP32_MAPPING>;
            case 4: return &launchBf16HPostBdaFwd<Implementation, 4, FP32_MAPPING>;
            case 8: return &launchBf16HPostBdaFwd<Implementation, 8, FP32_MAPPING>;
            case 16: return &launchBf16HPostBdaFwd<Implementation, 16, FP32_MAPPING>;
            default: FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured HPostBdaFwd streams are not instantiated");
        }
}

bool supportsShape(const HPostBdaFwdProblem& problem) noexcept {
    return problem.getStreams() > 0 && problem.getStreams() <= 32;
}

}  // namespace

template<class Implementation>
bool Bf16HPostBdaFwdBase<Implementation>::isApplicable(const HPostBdaFwdProblem& problem) {
    if constexpr (!Implementation::kGeneric) {
        if (problem.getStreams() != 2 && problem.getStreams() != 4 && problem.getStreams() != 8 &&
            problem.getStreams() != 16) {
            return false;
        }
    }

    if constexpr (Implementation::kVectorized) {
        const auto addresses = reinterpret_cast<std::uintptr_t>(problem.getResidualMemory()) |
                               reinterpret_cast<std::uintptr_t>(problem.getXMemory()) |
                               reinterpret_cast<std::uintptr_t>(problem.getOutputMemory());
        if ((addresses & 15) != 0) { return false; }
    }

    if (!(!Implementation::kVectorized ||
          (problem.getChannels() % 8 == 0 && (problem.getStreams() == 2 || problem.getStreams() == 4 ||
                                              problem.getStreams() == 8 || problem.getStreams() == 16)))) {
        return false;
    }

    if (!problem.hasInt32Indexing()) { return false; }
    if (!supportsShape(problem)) { return false; }

    // channel launch rounding adds 255 before division by 256; the expression must fit int.
    if (problem.getChannels() > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) - 255) { return false; }

    const auto mapping_type = problem.getHResDataType();
    if (mapping_type != FTRAIN_DATA_TYPE_BF16 && mapping_type != FTRAIN_DATA_TYPE_FP32) { return false; }
    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return false; }
    if (problem.getResidualDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getHPostDataType() != mapping_type ||
        problem.getXDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getOutputDataType() != FTRAIN_DATA_TYPE_BF16) {
        return false;
    }
    const auto mapping_alignment = mapping_type == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t);
    if (reinterpret_cast<std::uintptr_t>(problem.getHResMemory()) % mapping_alignment != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getResidualMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHPostMemory()) % mapping_alignment != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getXMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getOutputMemory()) % alignof(std::uint16_t) != 0) {
        return false;
    }
    // nullptr omits bias; hasBias() disables kernel bias reads.
    if (problem.getBiasMemory() != nullptr &&
        reinterpret_cast<std::uintptr_t>(problem.getBiasMemory()) % alignof(float) != 0) {
        return false;
    }
    if (problem.hasEmptyOutput()) { return true; }
    return true;
}

template<class Implementation>
std::uint64_t Bf16HPostBdaFwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return 0;
}

template<class Implementation>
Bf16HPostBdaFwdBase<Implementation>::Bf16HPostBdaFwdBase(const HPostBdaFwdProblem& problem) {
    h_res_        = problem.getHResMemory();
    residual_     = problem.getResidualMemory();
    h_post_       = problem.getHPostMemory();
    x_            = problem.getXMemory();
    bias_         = static_cast<const float*>(problem.getBiasMemory());
    output_       = problem.getOutputMemory();
    batch_stride_ = static_cast<int>(problem.getBatchStride());
    num_streams_  = static_cast<int>(problem.getStreams());
    launch_       = problem.getHResDataType() == FTRAIN_DATA_TYPE_FP32
                        ? bindBf16HPostBdaFwd<Implementation, true>(num_streams_)
                        : bindBf16HPostBdaFwd<Implementation, false>(num_streams_);
    channels_     = static_cast<int>(problem.getChannels());
    has_bias_     = problem.hasBias();
}

template<class Implementation>
void Bf16HPostBdaFwdBase<Implementation>::execute(void*, uint64_t, hipStream_t stream) const {
    if (batch_stride_ == 0 || channels_ == 0) { return; }
    const bool launched = launch_(
        stream, h_res_, residual_, h_post_, x_, bias_, output_, batch_stride_, num_streams_, channels_, has_bias_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "HPostBdaFwd kernel rejected a shape its applicability check accepted");
    }
}

template class Bf16HPostBdaFwdBase<Bf16HPostBdaFwd>;
template class Bf16HPostBdaFwdBase<Bf16HPostBdaFwdVectorized>;
template class Bf16HPostBdaFwdBase<Bf16HPostBdaFwdGeneric>;

}  // namespace mhc
}  // namespace ftrain
