// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/h_aggregate_bwd/mixed_fp32_h_aggregate_bwd.hpp"

namespace ftrain {
namespace mhc {
namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation>
MixedFp32HAggregateBwdLaunch bindMixedFp32HAggregateBwd(FTrainDataType x_type) {
    if (x_type == FTRAIN_DATA_TYPE_BF16) return &launchMixedFp32HAggregateBwd<Implementation, FTRAIN_DATA_TYPE_BF16>;
    if (x_type == FTRAIN_DATA_TYPE_FP16) return &launchMixedFp32HAggregateBwd<Implementation, FTRAIN_DATA_TYPE_FP16>;
    FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured mixed storage types are not instantiated");
}

bool supportsShape(const HAggregateBwdProblem& problem) noexcept {
    return problem.getStreams() > 0 && problem.getStreams() <= 32;
}

}  // namespace

template<class Implementation>
bool MixedFp32HAggregateBwdBase<Implementation>::isApplicable(const HAggregateBwdProblem& problem) {
    if (!(!Implementation::kVectorized ||
          (problem.getChannels() % 8 == 0 &&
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

    const auto x_type = problem.getXDataType();
    if (x_type != FTRAIN_DATA_TYPE_BF16 && x_type != FTRAIN_DATA_TYPE_FP16) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_FP32) { return false; }
    const auto h_type         = problem.getHPreDataType();
    const bool native_mapping = h_type == x_type;
    if (problem.getGradAggregatedDataType() != x_type || problem.getGradXDataType() != x_type ||
        (h_type != FTRAIN_DATA_TYPE_FP32 && !native_mapping) || problem.getGradHPreDataType() != h_type) {
        return false;
    }
    const auto mapping_alignment = native_mapping ? alignof(std::uint16_t) : alignof(float);
    if (reinterpret_cast<std::uintptr_t>(problem.getGradAggregatedMemory()) %
                (problem.getGradAggregatedDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float)
                                                                              : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getXMemory()) %
                (problem.getXDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHPreMemory()) % mapping_alignment != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradXMemory()) %
                (problem.getGradXDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradHPreMemory()) % mapping_alignment != 0) {
        return false;
    }
    if (problem.hasEmptyOutput()) { return true; }
    return true;
}

template<class Implementation>
std::uint64_t MixedFp32HAggregateBwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
MixedFp32HAggregateBwdBase<Implementation>::MixedFp32HAggregateBwdBase(const HAggregateBwdProblem& problem) {
    x_type_ = problem.getXDataType();
    h_type_ = problem.getHPreDataType();
    launch_ = bindMixedFp32HAggregateBwd<Implementation>(x_type_);

    grad_aggregated_     = problem.getGradAggregatedMemory();
    x_                   = problem.getXMemory();
    h_pre_               = problem.getHPreMemory();
    grad_x_              = problem.getGradXMemory();
    grad_h_pre_          = problem.getGradHPreMemory();
    batch_stride_        = static_cast<int>(problem.getBatchStride());
    num_streams_         = static_cast<int>(problem.getStreams());
    channels_            = static_cast<int>(problem.getChannels());
    const auto addresses = reinterpret_cast<std::uintptr_t>(grad_aggregated_) | reinterpret_cast<std::uintptr_t>(x_) |
                           reinterpret_cast<std::uintptr_t>(grad_x_);
    const bool large = (batch_stride_ >= 2048 && channels_ >= 3072) || (batch_stride_ >= 4096 && channels_ > 2048);
    workspace_bytes_ = 0;
    if constexpr (Implementation::kVectorized) {
        if (x_type_ == FTRAIN_DATA_TYPE_BF16 && num_streams_ == 4 && channels_ % 8 == 0 && batch_stride_ <= 65535 &&
            large && (addresses & 15) == 0) {
            const int tiles  = (channels_ - 1) / 1024 + 1;
            workspace_bytes_ = std::uint64_t(batch_stride_) * tiles * 4 * sizeof(float);
        }
    }
}

template<class Implementation>
void MixedFp32HAggregateBwdBase<Implementation>::execute(void* workspace, uint64_t, hipStream_t stream) const {
    if (batch_stride_ == 0) { return; }
    const bool launched = launch_(stream,
                                  grad_aggregated_,
                                  x_,
                                  h_pre_,
                                  grad_x_,
                                  grad_h_pre_,
                                  batch_stride_,
                                  num_streams_,
                                  channels_,
                                  h_type_,
                                  workspace_bytes_ ? static_cast<float*>(workspace) : nullptr);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "HAggregateBwd kernel rejected a shape its applicability check accepted");
    }
}

template class MixedFp32HAggregateBwdBase<MixedFp32HAggregateBwd>;
template class MixedFp32HAggregateBwdBase<MixedFp32HAggregateBwdVectorized>;
}  // namespace mhc
}  // namespace ftrain
