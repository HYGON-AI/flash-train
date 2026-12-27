// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/h_aggregate_fwd/fp32_h_aggregate_fwd.hpp"

namespace ftrain {
namespace mhc {
namespace {

bool supportsShape(const HAggregateFwdProblem& problem) noexcept {
    return problem.getStreams() > 0 && problem.getStreams() <= 32;
}

}  // namespace

template<class Implementation>
bool Fp32HAggregateFwdBase<Implementation>::isApplicable(const HAggregateFwdProblem& problem) {
    if (Implementation::kVectorized && !problem.hasVectorChannels()) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }
    if (!supportsShape(problem)) { return false; }

    // channel launch rounding adds 255 before division by 256; the expression must fit int.
    if (problem.getChannels() > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) - 255) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_FP32) { return false; }
    if (problem.getXDataType() != FTRAIN_DATA_TYPE_FP32 || problem.getHPreDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getAggregatedDataType() != FTRAIN_DATA_TYPE_FP32) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getXMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHPreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAggregatedMemory()) % alignof(float) != 0) {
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
std::uint64_t Fp32HAggregateFwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return 0;
}

template<class Implementation>
Fp32HAggregateFwdBase<Implementation>::Fp32HAggregateFwdBase(const HAggregateFwdProblem& problem) {
    x_            = problem.getXMemory();
    h_pre_        = static_cast<const float*>(problem.getHPreMemory());
    aggregated_   = problem.getAggregatedMemory();
    batch_stride_ = static_cast<int>(problem.getBatchStride());
    num_streams_  = static_cast<int>(problem.getStreams());
    channels_     = static_cast<int>(problem.getChannels());
}

template<class Implementation>
void Fp32HAggregateFwdBase<Implementation>::execute(void*, uint64_t, hipStream_t stream) const {
    if (batch_stride_ == 0 || channels_ == 0) { return; }
    const bool launched = launchFp32HAggregateFwd<Implementation>(
        stream, x_, h_pre_, aggregated_, batch_stride_, num_streams_, channels_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "HAggregateFwd kernel rejected a shape its applicability check accepted");
    }
}

}  // namespace mhc
}  // namespace ftrain

namespace ftrain {
namespace mhc {
template class Fp32HAggregateFwdBase<Fp32HAggregateFwd>;
template class Fp32HAggregateFwdBase<Fp32HAggregateFwdVectorized>;
}  // namespace mhc
}  // namespace ftrain
