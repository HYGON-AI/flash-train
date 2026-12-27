// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/mmac_device.hpp"
#include "flash_train/mhc/proj_rms_compute_h_bwd/mixed_fp32_proj_rms_compute_h_bwd.hpp"

namespace ftrain {
namespace mhc {
namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation, bool FP32_STATE>
MixedFp32ProjRmsComputeHBwdLaunch bindMixedFp32ProjRmsComputeHBwd(FTrainDataType x_type, FTrainDataType weight_type) {
    if (x_type == FTRAIN_DATA_TYPE_BF16 && weight_type == FTRAIN_DATA_TYPE_FP16)
        return &launchMixedFp32ProjRmsComputeHBwd<Implementation,
                                                  FTRAIN_DATA_TYPE_BF16,
                                                  FTRAIN_DATA_TYPE_FP16,
                                                  FP32_STATE>;
    if (x_type == FTRAIN_DATA_TYPE_BF16 && weight_type == FTRAIN_DATA_TYPE_FP32)
        return &launchMixedFp32ProjRmsComputeHBwd<Implementation,
                                                  FTRAIN_DATA_TYPE_BF16,
                                                  FTRAIN_DATA_TYPE_FP32,
                                                  FP32_STATE>;
    if (x_type == FTRAIN_DATA_TYPE_FP16 && weight_type == FTRAIN_DATA_TYPE_BF16)
        return &launchMixedFp32ProjRmsComputeHBwd<Implementation,
                                                  FTRAIN_DATA_TYPE_FP16,
                                                  FTRAIN_DATA_TYPE_BF16,
                                                  FP32_STATE>;
    if (x_type == FTRAIN_DATA_TYPE_FP16 && weight_type == FTRAIN_DATA_TYPE_FP32)
        return &launchMixedFp32ProjRmsComputeHBwd<Implementation,
                                                  FTRAIN_DATA_TYPE_FP16,
                                                  FTRAIN_DATA_TYPE_FP32,
                                                  FP32_STATE>;
    if (x_type == FTRAIN_DATA_TYPE_FP32 && weight_type == FTRAIN_DATA_TYPE_BF16)
        return &launchMixedFp32ProjRmsComputeHBwd<Implementation,
                                                  FTRAIN_DATA_TYPE_FP32,
                                                  FTRAIN_DATA_TYPE_BF16,
                                                  FP32_STATE>;
    if (x_type == FTRAIN_DATA_TYPE_FP32 && weight_type == FTRAIN_DATA_TYPE_FP16)
        return &launchMixedFp32ProjRmsComputeHBwd<Implementation,
                                                  FTRAIN_DATA_TYPE_FP32,
                                                  FTRAIN_DATA_TYPE_FP16,
                                                  FP32_STATE>;
    FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured mixed storage types are not instantiated");
}

bool supportsShape(const ProjRmsComputeHBwdProblem& problem) noexcept {
    const std::uint64_t fragment = problem.getXDataType() == FTRAIN_DATA_TYPE_FP32 ? 8 : 16;
    return problem.getOutputs() > 0 && problem.getOutputs() <= 32 && problem.getReduction() >= fragment &&
           problem.getReduction() % fragment == 0;
}

// The three mHC scalars (alpha_pre, alpha_post, alpha_res) accumulate into one
// FP32 gradient vector of this size.
constexpr std::uint64_t kAlphaGradientBytes = 3 * sizeof(float);

}  // namespace

template<class Implementation>
bool MixedFp32ProjRmsComputeHBwdBase<Implementation>::isApplicable(const ProjRmsComputeHBwdProblem& problem) {
    const bool masked =
        Implementation::kMmacGradX && problem.supportsMaskedMmac() && (problem.getDevice().arch == "gfx938");
    // The MMAC staging and grad-X epilogue use vector memory accesses.
    if (!Implementation::kPortable && !masked &&
        (((reinterpret_cast<std::uintptr_t>(problem.getXMemory()) |
           reinterpret_cast<std::uintptr_t>(problem.getWeightMemory()) |
           reinterpret_cast<std::uintptr_t>(problem.getGradXMemory())) &
          15) != 0)) {
        return false;
    }
    if (!Implementation::kPortable && !(problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")) {
        return false;
    }
    if (!(Implementation::kPortable || masked ||
          (problem.getOutputs() > 0 && problem.getOutputs() <= 32 && problem.getReduction() % 256 == 0))) {
        return false;
    }

    if (problem.getRows() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }
    // The portable path rounds K up to a 16-column tile using signed int arithmetic.
    if (problem.getReduction() > std::numeric_limits<std::int32_t>::max() - 15) { return false; }
    if (!supportsShape(problem)) { return false; }

    const auto x_type      = problem.getXDataType();
    const auto weight_type = problem.getWeightDataType();
    if (x_type == weight_type ||
        (x_type != FTRAIN_DATA_TYPE_BF16 && x_type != FTRAIN_DATA_TYPE_FP16 && x_type != FTRAIN_DATA_TYPE_FP32) ||
        (weight_type != FTRAIN_DATA_TYPE_BF16 && weight_type != FTRAIN_DATA_TYPE_FP16 &&
         weight_type != FTRAIN_DATA_TYPE_FP32)) {
        return false;
    }

    // Mapping state may retain activation storage or use FP32 for mixed training.
    const auto state_type = problem.getHPreDataType();
    if (state_type != x_type && state_type != FTRAIN_DATA_TYPE_FP32) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_FP32) { return false; }
    if (problem.getGradHPreDataType() != state_type || problem.getGradHPostDataType() != state_type ||
        problem.getGradHResDataType() != state_type || problem.getGradRDataType() != state_type ||
        problem.getHPostDataType() != state_type || problem.getProjDataType() != state_type ||
        problem.getRDataType() != state_type || problem.getAlphaPreDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getAlphaPostDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getAlphaResDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getGradXDataType() != problem.getXDataType() ||
        problem.getGradWeightDataType() != problem.getWeightDataType() ||
        problem.getGradAlphaDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getGradBiasDataType() != FTRAIN_DATA_TYPE_FP32) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getGradHPreMemory()) %
                (problem.getGradHPreDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradHPostMemory()) %
                (problem.getGradHPostDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradHResMemory()) %
                (problem.getGradHResDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradRMemory()) %
                (problem.getGradRDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHPreMemory()) %
                (problem.getHPreDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHPostMemory()) %
                (problem.getHPostDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getProjMemory()) %
                (problem.getProjDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getRMemory()) %
                (problem.getRDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getXMemory()) %
                (problem.getXDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getWeightMemory()) %
                (problem.getWeightDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAlphaPreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAlphaPostMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAlphaResMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradXMemory()) %
                (problem.getGradXDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradWeightMemory()) %
                (problem.getGradWeightDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradAlphaMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradBiasMemory()) % alignof(float) != 0) {
        return false;
    }
    return true;
}

template<class Implementation>
std::uint64_t MixedFp32ProjRmsComputeHBwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
MixedFp32ProjRmsComputeHBwdBase<Implementation>::MixedFp32ProjRmsComputeHBwdBase(
    const ProjRmsComputeHBwdProblem& problem) {
    x_type_      = problem.getXDataType();
    weight_type_ = problem.getWeightDataType();
    launch_      = problem.getHPreDataType() == FTRAIN_DATA_TYPE_FP32 && x_type_ != FTRAIN_DATA_TYPE_FP32
                       ? bindMixedFp32ProjRmsComputeHBwd<Implementation, true>(x_type_, weight_type_)
                       : bindMixedFp32ProjRmsComputeHBwd<Implementation, false>(x_type_, weight_type_);

    grad_h_pre_    = problem.getGradHPreMemory();
    grad_h_post_   = problem.getGradHPostMemory();
    grad_h_res_    = problem.getGradHResMemory();
    grad_r_        = problem.getGradRMemory();
    h_pre_         = problem.getHPreMemory();
    h_post_        = problem.getHPostMemory();
    proj_          = problem.getProjMemory();
    r_             = problem.getRMemory();
    x_             = problem.getXMemory();
    weight_        = problem.getWeightMemory();
    alpha_pre_     = static_cast<const float*>(problem.getAlphaPreMemory());
    alpha_post_    = static_cast<const float*>(problem.getAlphaPostMemory());
    alpha_res_     = static_cast<const float*>(problem.getAlphaResMemory());
    grad_x_        = problem.getGradXMemory();
    grad_weight_   = problem.getGradWeightMemory();
    grad_alpha_    = static_cast<float*>(problem.getGradAlphaMemory());
    grad_bias_     = static_cast<float*>(problem.getGradBiasMemory());
    rows_          = static_cast<int>(problem.getRows());
    outputs_       = static_cast<int>(problem.getOutputs());
    num_streams_   = static_cast<int>(problem.getStreamCount());
    reduction_     = static_cast<int>(problem.getReduction());
    eps_           = problem.getEps();
    compute_h_eps_ = problem.getComputeHEps();
    ordered_       = problem.usesOrderedBackward();
    if constexpr (Implementation::kMmacGradX) {
        // Tail tiles already use fixed dW partials. Fixed scalar partials
        // avoid initializing the atomic destinations for this route.
        ordered_ = ordered_ || problem.supportsMaskedMmac();
        // Avoid atomics and their output clears on the measured short and training grids.
        const bool short_grid =
            outputs_ == 24 && rows_ >= 128 && rows_ <= 513 &&
            (reduction_ == 7168 || reduction_ == 8192 || reduction_ == 16384 || reduction_ == 28672);
        const bool packed_mid_grid = rows_ >= 512 && rows_ < 2048 && outputs_ > 16 && outputs_ <= 32 &&
                                     outputs_ % 4 == 0 && reduction_ >= 7168 && reduction_ % 256 == 0;
        const bool training_grid = rows_ >= 2048 && rows_ <= 2304 &&
                                   ((reduction_ == 8192 && (outputs_ == 24 || outputs_ == 32)) ||
                                    (outputs_ == 24 && (reduction_ == 7168 || reduction_ == 16384)));
        const bool long_grid =
            outputs_ == 24 && (reduction_ == 7168 || reduction_ == 8192) && rows_ >= 4096 && rows_ <= 4224;
        ordered_ = ordered_ || (x_type_ == FTRAIN_DATA_TYPE_BF16 && weight_type_ == FTRAIN_DATA_TYPE_FP32 &&
                                num_streams_ == 4 && (short_grid || packed_mid_grid || training_grid || long_grid) &&
                                (problem.getDevice().arch == "gfx938"));
    }
    // The kernel's float scratch scales with the problem; the Primitive owns
    // it so the launch stays free of allocator calls (and graph-capturable).
    workspace_bytes_ = 0;
    workspace_bytes_ +=
        mixedFp32ProjRmsComputeHBwdWorkspaceFloats<Implementation>(
            rows_, outputs_, reduction_, x_type_ == FTRAIN_DATA_TYPE_BF16 && weight_type_ == FTRAIN_DATA_TYPE_FP32) *
        sizeof(float);
}

template<class Implementation>
void MixedFp32ProjRmsComputeHBwdBase<Implementation>::execute(void* workspace, uint64_t, hipStream_t stream) const {
    if (!ordered_) {
        mixedFp32ProjRmsComputeHBwdZeroMemory(stream, grad_alpha_, kAlphaGradientBytes);
        mixedFp32ProjRmsComputeHBwdZeroMemory(stream, grad_bias_, static_cast<std::uint64_t>(outputs_) * sizeof(float));
    }
    float* const floats = static_cast<float*>(workspace);
    const bool launched = launch_(stream,
                                  grad_h_pre_,
                                  grad_h_post_,
                                  grad_h_res_,
                                  grad_r_,
                                  h_pre_,
                                  h_post_,
                                  proj_,
                                  r_,
                                  x_,
                                  weight_,
                                  alpha_pre_,
                                  alpha_post_,
                                  alpha_res_,
                                  grad_x_,
                                  grad_weight_,
                                  grad_alpha_,
                                  grad_bias_,
                                  floats,
                                  rows_,
                                  outputs_,
                                  num_streams_,
                                  reduction_,
                                  eps_,
                                  compute_h_eps_,
                                  ordered_,
                                  x_type_,
                                  weight_type_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "ProjRmsComputeHBackward kernel rejected a shape its applicability check accepted");
    }
}

template class MixedFp32ProjRmsComputeHBwdBase<MixedFp32ProjRmsComputeHBwdMmacGradX>;
template class MixedFp32ProjRmsComputeHBwdBase<MixedFp32ProjRmsComputeHBwd>;
template class MixedFp32ProjRmsComputeHBwdBase<MixedFp32ProjRmsComputeHBwdMmac>;
}  // namespace mhc
}  // namespace ftrain
