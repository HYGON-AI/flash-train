// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/h_aggregate_bwd/fp32_h_aggregate_bwd.hpp"

namespace ftrain {
namespace mhc {
namespace {

bool supportsShape(const HAggregateBwdProblem& problem) noexcept {
    return problem.getStreams() > 0 && problem.getStreams() <= 32;
}

}  // namespace

template<class Implementation>
bool Fp32HAggregateBwdBase<Implementation>::isApplicable(const HAggregateBwdProblem& problem) {
    if (!(!Implementation::kVectorized ||
          (problem.getChannels() % 4 == 0 &&
           ((reinterpret_cast<std::uintptr_t>(problem.getGradAggregatedMemory()) |
             reinterpret_cast<std::uintptr_t>(problem.getXMemory()) |
             reinterpret_cast<std::uintptr_t>(problem.getGradXMemory())) &
            15) == 0 &&
           (256 * problem.getStreams() + problem.getStreams()) * sizeof(float) <= 65536))) {
        return false;
    }

    if (problem.getChannels() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }
    if (!supportsShape(problem)) { return false; }

    // the channel loop rounds up to a 64-element tile; the expression must fit int.
    if (problem.getChannels() > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) - 63) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_FP32) { return false; }
    if (problem.getGradAggregatedDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getXDataType() != FTRAIN_DATA_TYPE_FP32 || problem.getHPreDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getGradXDataType() != FTRAIN_DATA_TYPE_FP32 || problem.getGradHPreDataType() != FTRAIN_DATA_TYPE_FP32) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getGradAggregatedMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getXMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHPreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradXMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradHPreMemory()) % alignof(float) != 0) {
        return false;
    }
    if (problem.hasEmptyOutput()) { return true; }
    return true;
}

template<class Implementation>
std::uint64_t Fp32HAggregateBwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
Fp32HAggregateBwdBase<Implementation>::Fp32HAggregateBwdBase(const HAggregateBwdProblem& problem) {
    grad_aggregated_ = problem.getGradAggregatedMemory();
    x_               = problem.getXMemory();
    h_pre_           = static_cast<const float*>(problem.getHPreMemory());
    grad_x_          = problem.getGradXMemory();
    grad_h_pre_      = static_cast<float*>(problem.getGradHPreMemory());
    batch_stride_    = static_cast<int>(problem.getBatchStride());
    num_streams_     = static_cast<int>(problem.getStreams());
    channels_        = static_cast<int>(problem.getChannels());
    workspace_bytes_ = 0;
    if constexpr (Implementation::kVectorized) {
        const auto addresses = reinterpret_cast<std::uintptr_t>(grad_aggregated_) |
                               reinterpret_cast<std::uintptr_t>(x_) | reinterpret_cast<std::uintptr_t>(grad_x_);
        const bool large = (batch_stride_ >= 2048 && channels_ >= 3072) || (batch_stride_ >= 4096 && channels_ > 2048);
        if (num_streams_ == 4 && channels_ % 4 == 0 && batch_stride_ <= 65535 && large && (addresses & 15) == 0) {
            const int tiles  = (channels_ - 1) / 512 + 1;
            workspace_bytes_ = std::uint64_t(batch_stride_) * tiles * 4 * sizeof(float);
        }
    }
}

template<class Implementation>
void Fp32HAggregateBwdBase<Implementation>::execute(void* workspace, uint64_t, hipStream_t stream) const {
    if (batch_stride_ == 0) { return; }
    const bool launched =
        launchFp32HAggregateBwd<Implementation>(stream,
                                                grad_aggregated_,
                                                x_,
                                                h_pre_,
                                                grad_x_,
                                                grad_h_pre_,
                                                batch_stride_,
                                                num_streams_,
                                                channels_,
                                                workspace_bytes_ ? static_cast<float*>(workspace) : nullptr);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "HAggregateBwd kernel rejected a shape its applicability check accepted");
    }
}

}  // namespace mhc
}  // namespace ftrain

namespace ftrain {
namespace mhc {
template class Fp32HAggregateBwdBase<Fp32HAggregateBwd>;
template class Fp32HAggregateBwdBase<Fp32HAggregateBwdVectorized>;
}  // namespace mhc
}  // namespace ftrain
