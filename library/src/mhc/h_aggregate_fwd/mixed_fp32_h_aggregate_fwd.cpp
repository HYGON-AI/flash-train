// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/h_aggregate_fwd/mixed_fp32_h_aggregate_fwd.hpp"

namespace ftrain {
namespace mhc {
namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation>
MixedFp32HAggregateFwdLaunch bindMixedFp32HAggregateFwd(FTrainDataType x_type) {
    if (x_type == FTRAIN_DATA_TYPE_BF16) return &launchMixedFp32HAggregateFwd<Implementation, FTRAIN_DATA_TYPE_BF16>;
    if (x_type == FTRAIN_DATA_TYPE_FP16) return &launchMixedFp32HAggregateFwd<Implementation, FTRAIN_DATA_TYPE_FP16>;
    FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured mixed storage types are not instantiated");
}

bool supportsShape(const HAggregateFwdProblem& problem) noexcept {
    return problem.getStreams() > 0 && problem.getStreams() <= 32;
}

}  // namespace

template<class Implementation>
bool MixedFp32HAggregateFwdBase<Implementation>::isApplicable(const HAggregateFwdProblem& problem) {
    if (Implementation::kVectorized && !problem.hasVectorChannels()) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }
    if (!supportsShape(problem)) { return false; }

    // channel launch rounding adds 255 before division by 256; the expression must fit int.
    if (problem.getChannels() > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) - 255) { return false; }

    const auto x_type = problem.getXDataType();
    if (x_type != FTRAIN_DATA_TYPE_BF16 && x_type != FTRAIN_DATA_TYPE_FP16) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_FP32) { return false; }
    const auto h_type       = problem.getHPreDataType();
    const bool bf16_weights = x_type == FTRAIN_DATA_TYPE_BF16 && h_type == FTRAIN_DATA_TYPE_BF16;
    if ((!bf16_weights && h_type != FTRAIN_DATA_TYPE_FP32) || problem.getAggregatedDataType() != x_type) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getXMemory()) %
                (problem.getXDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHPreMemory()) %
                (bf16_weights ? alignof(std::uint16_t) : alignof(float)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAggregatedMemory()) %
                (problem.getAggregatedDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0) {
        return false;
    }
    if (problem.hasEmptyOutput()) { return true; }
    if (Implementation::kVectorized && ((reinterpret_cast<std::uintptr_t>(problem.getXMemory()) |
                                         reinterpret_cast<std::uintptr_t>(problem.getAggregatedMemory())) %
                                            16 !=
                                        0)) {
        return false;
    }
    return true;
}

template<class Implementation>
std::uint64_t MixedFp32HAggregateFwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return 0;
}

template<class Implementation>
MixedFp32HAggregateFwdBase<Implementation>::MixedFp32HAggregateFwdBase(const HAggregateFwdProblem& problem) {
    h_type_ = problem.getHPreDataType();
    launch_ = bindMixedFp32HAggregateFwd<Implementation>(problem.getXDataType());

    x_            = problem.getXMemory();
    h_pre_        = problem.getHPreMemory();
    aggregated_   = problem.getAggregatedMemory();
    batch_stride_ = static_cast<int>(problem.getBatchStride());
    num_streams_  = static_cast<int>(problem.getStreams());
    channels_     = static_cast<int>(problem.getChannels());
}

template<class Implementation>
void MixedFp32HAggregateFwdBase<Implementation>::execute(void*, uint64_t, hipStream_t stream) const {
    if (batch_stride_ == 0 || channels_ == 0) { return; }
    const bool launched = launch_(stream, x_, h_pre_, aggregated_, batch_stride_, num_streams_, channels_, h_type_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "HAggregateFwd kernel rejected a shape its applicability check accepted");
    }
}

template class MixedFp32HAggregateFwdBase<MixedFp32HAggregateFwd>;
template class MixedFp32HAggregateFwdBase<MixedFp32HAggregateFwdVectorized>;
}  // namespace mhc
}  // namespace ftrain
