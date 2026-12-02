// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>

#include "flash_train/error.hpp"
#include "flash_train/primitive/hygon/h_aggregate_fwd/mixed_fp32_h_aggregate_fwd.hpp"

namespace ftrain {
namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation>
MixedFp32HAggregateFwdLaunch bindMixedFp32HAggregateFwd(FTrainNumericType x_type) {
    if (x_type == FTRAIN_NUMERIC_TYPE_BF16)
        return &launchMixedFp32HAggregateFwd<Implementation, FTRAIN_NUMERIC_TYPE_BF16>;
    if (x_type == FTRAIN_NUMERIC_TYPE_FP16)
        return &launchMixedFp32HAggregateFwd<Implementation, FTRAIN_NUMERIC_TYPE_FP16>;
    throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "configured mixed storage types are not instantiated");
}

bool hasInt32Indexing(const HAggregateFwdProblem& problem) noexcept {
    for (const auto* dims : {&problem.getXDims(), &problem.getHPreDims(), &problem.getAggregatedDims()}) {
        std::uint64_t count = 1;
        for (const std::int64_t dim : *dims) {
            if (dim > std::numeric_limits<std::int32_t>::max()) { return false; }
            if (dim != 0 && count > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) /
                                        static_cast<std::uint64_t>(dim)) {
                return false;
            }
            count *= static_cast<std::uint64_t>(dim);
        }
    }
    return true;
}

bool supportsShape(const HAggregateFwdProblem& problem) noexcept {
    return problem.getStreams() > 0 && problem.getStreams() <= 32;
}

}  // namespace

template<class Implementation>
const char* MixedFp32HAggregateFwdBase<Implementation>::getName() const noexcept {
    return Implementation::kName;
}

template<class Implementation>
std::unique_ptr<PrimitiveBase> MixedFp32HAggregateFwdBase<Implementation>::clone() const {
    return std::make_unique<Implementation>(static_cast<const Implementation&>(*this));
}

template<class Implementation>
Result MixedFp32HAggregateFwdBase<Implementation>::isApplicable(const HAggregateFwdProblem& problem,
                                                                const Constraints&) const {
    if (Implementation::kVectorized && !problem.hasVectorChannels()) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "algorithm does not support this problem");
    }

    if (!hasInt32Indexing(problem)) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "kernel requires signed 32-bit indexing");
    }
    if (!supportsShape(problem)) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "shape exceeds this kernel implementation's tile limits");
    }

    // channel launch rounding adds 255 before division by 256; the expression must fit int.
    if (problem.getChannels() > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) - 255) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "channel tile arithmetic exceeds signed 32-bit indexing");
    }

    const auto x_type = problem.getXNumericType();
    if (x_type != FTRAIN_NUMERIC_TYPE_BF16 && x_type != FTRAIN_NUMERIC_TYPE_FP16) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "requires BF16 or FP16 activations");
    }

    if (problem.getComputeType() != FTRAIN_NUMERIC_TYPE_FP32) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "compute type does not match this implementation");
    }
    const auto h_type = problem.getHPreNumericType();
    const bool bf16_weights = x_type == FTRAIN_NUMERIC_TYPE_BF16 && h_type == FTRAIN_NUMERIC_TYPE_BF16;
    if ((!bf16_weights && h_type != FTRAIN_NUMERIC_TYPE_FP32) || problem.getAggregatedNumericType() != x_type) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand has an unsupported numeric type");
    }
    if (problem.getXIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getHPreIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getAggregatedIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand is not continuously indexed");
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getXAddress()) %
                (problem.getXNumericType() == FTRAIN_NUMERIC_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHPreAddress()) %
            (bf16_weights ? alignof(std::uint16_t) : alignof(float)) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAggregatedAddress()) %
                (problem.getAggregatedNumericType() == FTRAIN_NUMERIC_TYPE_FP32 ? alignof(float)
                                                                                : alignof(std::uint16_t)) !=
            0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand address is not aligned for its element type");
    }
    if (problem.hasEmptyOutput()) { return Result{}; }
    if (Implementation::kVectorized &&
        ((reinterpret_cast<std::uintptr_t>(problem.getXAddress()) |
          reinterpret_cast<std::uintptr_t>(problem.getAggregatedAddress())) % 16 != 0)) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "vector input and output must be 16-byte aligned");
    }
    if (problem.getXAddress() == nullptr || problem.getHPreAddress() == nullptr ||
        problem.getAggregatedAddress() == nullptr) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "a required operand address is null");
    }
    return Result{};
}

template<class Implementation>
std::uint64_t MixedFp32HAggregateFwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return 0;
}

template<class Implementation>
void MixedFp32HAggregateFwdBase<Implementation>::configure(const HAggregateFwdProblem& problem) {
    h_type_ = problem.getHPreNumericType();
    launch_ = bindMixedFp32HAggregateFwd<Implementation>(problem.getXNumericType());

    x_            = problem.getXAddress();
    h_pre_        = problem.getHPreAddress();
    aggregated_   = problem.getAggregatedAddress();
    batch_stride_ = static_cast<int>(problem.getBatchStride());
    num_streams_  = static_cast<int>(problem.getStreams());
    channels_     = static_cast<int>(problem.getChannels());
}

template<class Implementation>
void MixedFp32HAggregateFwdBase<Implementation>::executeImpl(const Resources& resources) {
    if (batch_stride_ == 0 || channels_ == 0) { return; }
    const bool launched =
        launch_(resources.getStream(), x_, h_pre_, aggregated_, batch_stride_, num_streams_, channels_, h_type_);
    if (!launched) {
        throw Exception(FTRAIN_STATUS_INTERNAL_ERROR,
                        "HAggregateFwd kernel rejected a shape its applicability check accepted");
    }
}

template class MixedFp32HAggregateFwdBase<MixedFp32HAggregateFwd>;
template class MixedFp32HAggregateFwdBase<MixedFp32HAggregateFwdVectorized>;
}  // namespace ftrain
