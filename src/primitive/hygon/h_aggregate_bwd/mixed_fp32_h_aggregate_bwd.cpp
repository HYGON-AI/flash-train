// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>

#include "flash_train/error.hpp"
#include "flash_train/primitive/hygon/h_aggregate_bwd/mixed_fp32_h_aggregate_bwd.hpp"

namespace ftrain {
namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation>
MixedFp32HAggregateBwdLaunch bindMixedFp32HAggregateBwd(FTrainNumericType x_type) {
    if (x_type == FTRAIN_NUMERIC_TYPE_BF16)
        return &launchMixedFp32HAggregateBwd<Implementation, FTRAIN_NUMERIC_TYPE_BF16>;
    if (x_type == FTRAIN_NUMERIC_TYPE_FP16)
        return &launchMixedFp32HAggregateBwd<Implementation, FTRAIN_NUMERIC_TYPE_FP16>;
    throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "configured mixed storage types are not instantiated");
}

bool hasInt32Indexing(const HAggregateBwdProblem& problem) noexcept {
    for (const auto* dims : {&problem.getGradAggregatedDims(), &problem.getXDims(), &problem.getHPreDims(),
                             &problem.getGradXDims(), &problem.getGradHPreDims()}) {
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

bool supportsShape(const HAggregateBwdProblem& problem) noexcept {
    return problem.getStreams() > 0 && problem.getStreams() <= 32;
}

}  // namespace

template<class Implementation>
const char* MixedFp32HAggregateBwdBase<Implementation>::getName() const noexcept {
    return Implementation::kName;
}

template<class Implementation>
std::unique_ptr<PrimitiveBase> MixedFp32HAggregateBwdBase<Implementation>::clone() const {
    return std::make_unique<Implementation>(static_cast<const Implementation&>(*this));
}

template<class Implementation>
Result MixedFp32HAggregateBwdBase<Implementation>::isApplicable(const HAggregateBwdProblem& problem,
                                                                const Constraints&) const {
    if (!(!Implementation::kVectorized ||
          (problem.getChannels() % 8 == 0 &&
           ((reinterpret_cast<std::uintptr_t>(problem.getGradAggregatedAddress()) |
             reinterpret_cast<std::uintptr_t>(problem.getXAddress()) |
             reinterpret_cast<std::uintptr_t>(problem.getGradXAddress())) & 15) == 0 &&
           (256 * problem.getStreams() + problem.getStreams()) * sizeof(float) <= 65536))) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "algorithm does not support this problem");
    }

    if (problem.getChannels() == 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "this backward implementation requires nonzero channels");
    }

    if (!hasInt32Indexing(problem)) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "kernel requires signed 32-bit indexing");
    }
    if (!supportsShape(problem)) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "shape exceeds this kernel implementation's tile limits");
    }

    // the channel loop rounds up to a 64-element tile; the expression must fit int.
    if (problem.getChannels() > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) - 63) {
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
    const bool native_mapping = h_type == x_type;
    if (problem.getGradAggregatedNumericType() != x_type || problem.getGradXNumericType() != x_type ||
        (h_type != FTRAIN_NUMERIC_TYPE_FP32 && !native_mapping) ||
        problem.getGradHPreNumericType() != h_type) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand has an unsupported numeric type");
    }
    const auto mapping_alignment = native_mapping ? alignof(std::uint16_t) : alignof(float);
    if (problem.getGradAggregatedIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getXIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getHPreIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getGradXIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getGradHPreIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand is not continuously indexed");
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getGradAggregatedAddress()) %
                (problem.getGradAggregatedNumericType() == FTRAIN_NUMERIC_TYPE_FP32 ? alignof(float)
                                                                                    : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getXAddress()) %
                (problem.getXNumericType() == FTRAIN_NUMERIC_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHPreAddress()) % mapping_alignment != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradXAddress()) %
                (problem.getGradXNumericType() == FTRAIN_NUMERIC_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradHPreAddress()) % mapping_alignment != 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand address is not aligned for its element type");
    }
    if (problem.hasEmptyOutput()) { return Result{}; }
    if (problem.getGradAggregatedAddress() == nullptr || problem.getXAddress() == nullptr ||
        problem.getHPreAddress() == nullptr || problem.getGradXAddress() == nullptr ||
        problem.getGradHPreAddress() == nullptr) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "a required operand address is null");
    }
    return Result{};
}

template<class Implementation>
std::uint64_t MixedFp32HAggregateBwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
void MixedFp32HAggregateBwdBase<Implementation>::configure(const HAggregateBwdProblem& problem) {
    x_type_ = problem.getXNumericType();
    h_type_ = problem.getHPreNumericType();
    launch_ = bindMixedFp32HAggregateBwd<Implementation>(x_type_);

    grad_aggregated_ = problem.getGradAggregatedAddress();
    x_               = problem.getXAddress();
    h_pre_           = problem.getHPreAddress();
    grad_x_          = problem.getGradXAddress();
    grad_h_pre_      = problem.getGradHPreAddress();
    batch_stride_    = static_cast<int>(problem.getBatchStride());
    num_streams_     = static_cast<int>(problem.getStreams());
    channels_        = static_cast<int>(problem.getChannels());
    const auto addresses = reinterpret_cast<std::uintptr_t>(grad_aggregated_) |
                           reinterpret_cast<std::uintptr_t>(x_) |
                           reinterpret_cast<std::uintptr_t>(grad_x_);
    const bool large = (batch_stride_ >= 2048 && channels_ >= 3072) ||
                       (batch_stride_ >= 4096 && channels_ > 2048);
    workspace_bytes_ = 0;
    if constexpr (Implementation::kVectorized) {
        if (x_type_ == FTRAIN_NUMERIC_TYPE_BF16 && num_streams_ == 4 && channels_ % 8 == 0 &&
            batch_stride_ <= 65535 && large && (addresses & 15) == 0) {
            const int tiles = (channels_ - 1) / 1024 + 1;
            workspace_bytes_ = std::uint64_t(batch_stride_) * tiles * 4 * sizeof(float);
        }
    }
}

template<class Implementation>
void MixedFp32HAggregateBwdBase<Implementation>::executeImpl(const Resources& resources) {
    if (batch_stride_ == 0) { return; }
    const bool launched = launch_(resources.getStream(), grad_aggregated_, x_, h_pre_, grad_x_, grad_h_pre_,
                                  batch_stride_, num_streams_, channels_, h_type_,
                                  workspace_bytes_ ? static_cast<float*>(resources.getWorkspace()) : nullptr);
    if (!launched) {
        throw Exception(FTRAIN_STATUS_INTERNAL_ERROR,
                        "HAggregateBwd kernel rejected a shape its applicability check accepted");
    }
}

template class MixedFp32HAggregateBwdBase<MixedFp32HAggregateBwd>;
template class MixedFp32HAggregateBwdBase<MixedFp32HAggregateBwdVectorized>;
}  // namespace ftrain
