// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/mmac_device.hpp"
#include "flash_train/mhc/proj_rms_compute_h_bwd/bf16_proj_rms_compute_h_bwd.hpp"

namespace ftrain {
namespace mhc {
namespace {

bool supportsShape(const ProjRmsComputeHBwdProblem& problem, bool gfx938_tail) noexcept {
    const std::uint64_t fragment = gfx938_tail ? 8 : 16;
    return problem.getOutputs() > 0 && problem.getOutputs() <= 32 && problem.getReduction() >= fragment &&
           problem.getReduction() % fragment == 0;
}

// The three mHC scalars (alpha_pre, alpha_post, alpha_res) accumulate into one
// FP32 gradient vector of this size.
constexpr std::uint64_t kAlphaGradientBytes = 3 * sizeof(float);

}  // namespace

template<class Implementation>
bool Bf16ProjRmsComputeHBwdBase<Implementation>::isApplicable(const ProjRmsComputeHBwdProblem& problem) {
    const bool separate_gradients = Implementation::kMmacGradX && problem.supportsUniformSeparateGradients() &&
                                    (problem.getDevice().arch == "gfx938");
    if (!Implementation::kPortable) {
        const auto inputs = reinterpret_cast<std::uintptr_t>(problem.getXMemory()) |
                            reinterpret_cast<std::uintptr_t>(problem.getWeightMemory());
        if ((reinterpret_cast<std::uintptr_t>(problem.getGradXMemory()) & 15) != 0 ||
            ((inputs & 15) != 0 && !separate_gradients)) {
            return false;
        }
        if (!(problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")) { return false; }
        if (!separate_gradients &&
            !(problem.getOutputs() > 0 && problem.getOutputs() <= 32 && problem.getReduction() % 256 == 0)) {
            return false;
        }
    }

    if (problem.getRows() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }
    // The portable path rounds K up to a 16-column tile using signed int arithmetic.
    if (problem.getReduction() > std::numeric_limits<std::int32_t>::max() - 15) { return false; }
    const bool gfx938_tail =
        problem.getReduction() >= 4096 && problem.getReduction() % 16 != 0 && (problem.getDevice().arch == "gfx938");
    if (!supportsShape(problem, gfx938_tail)) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return false; }
    if (problem.getGradHPreDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getGradHPostDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getGradHResDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getGradRDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getHPreDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getHPostDataType() != FTRAIN_DATA_TYPE_BF16 ||
        (problem.getProjDataType() != FTRAIN_DATA_TYPE_BF16 && problem.getProjDataType() != FTRAIN_DATA_TYPE_FP32) ||
        problem.getRDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getXDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getWeightDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getAlphaPreDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getAlphaPostDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getAlphaResDataType() != FTRAIN_DATA_TYPE_FP32 || problem.getGradXDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getGradWeightDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getGradAlphaDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getGradBiasDataType() != FTRAIN_DATA_TYPE_FP32) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getGradHPreMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradHPostMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradHResMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradRMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHPreMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHPostMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getProjMemory()) %
                (problem.getProjDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getRMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getXMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getWeightMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAlphaPreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAlphaPostMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAlphaResMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradXMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradWeightMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradAlphaMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradBiasMemory()) % alignof(float) != 0) {
        return false;
    }
    return true;
}

template<class Implementation>
std::uint64_t Bf16ProjRmsComputeHBwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
Bf16ProjRmsComputeHBwdBase<Implementation>::Bf16ProjRmsComputeHBwdBase(const ProjRmsComputeHBwdProblem& problem) {
    grad_h_pre_       = problem.getGradHPreMemory();
    grad_h_post_      = problem.getGradHPostMemory();
    grad_h_res_       = problem.getGradHResMemory();
    grad_r_           = problem.getGradRMemory();
    h_pre_            = problem.getHPreMemory();
    h_post_           = problem.getHPostMemory();
    proj_             = problem.getProjMemory();
    fp32_projection_  = problem.getProjDataType() == FTRAIN_DATA_TYPE_FP32;
    r_                = problem.getRMemory();
    x_                = problem.getXMemory();
    weight_           = problem.getWeightMemory();
    alpha_pre_        = static_cast<const float*>(problem.getAlphaPreMemory());
    alpha_post_       = static_cast<const float*>(problem.getAlphaPostMemory());
    alpha_res_        = static_cast<const float*>(problem.getAlphaResMemory());
    grad_x_           = problem.getGradXMemory();
    grad_weight_      = problem.getGradWeightMemory();
    grad_alpha_       = static_cast<float*>(problem.getGradAlphaMemory());
    grad_bias_        = static_cast<float*>(problem.getGradBiasMemory());
    rows_             = static_cast<int>(problem.getRows());
    outputs_          = static_cast<int>(problem.getOutputs());
    num_streams_      = static_cast<int>(problem.getStreamCount());
    reduction_        = static_cast<int>(problem.getReduction());
    eps_              = problem.getEps();
    compute_h_eps_    = problem.getComputeHEps();
    const auto device = problem.getDevice();
    ordered_          = problem.usesOrderedBackward() ||
               (!Implementation::kPortable && problem.prefersOrderedUniformMmac() && (device.arch == "gfx938")) ||
               (Implementation::kMmac && problem.prefersShortOrderedBf16Mmac() && (device.arch == "gfx936"));
    // The kernel's float scratch scales with the problem; the Primitive owns
    // it so the launch stays free of allocator calls (and graph-capturable).
    workspace_bytes_ = 0;
    workspace_bytes_ +=
        bf16ProjRmsComputeHBwdWorkspaceFloats<Implementation>(rows_, outputs_, reduction_) * sizeof(float);
}

template<class Implementation>
void Bf16ProjRmsComputeHBwdBase<Implementation>::execute(void* workspace, uint64_t, hipStream_t stream) const {
    // Ordered reduction overwrites both outputs. Only the atomic path needs a clear.
    if (!ordered_) {
        bf16ProjRmsComputeHBwdZeroMemory(stream, grad_alpha_, kAlphaGradientBytes);
        bf16ProjRmsComputeHBwdZeroMemory(stream, grad_bias_, static_cast<std::uint64_t>(outputs_) * sizeof(float));
    }
    float* const floats = static_cast<float*>(workspace);
    const bool launched = launchBf16ProjRmsComputeHBwd<Implementation>(stream,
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
                                                                       fp32_projection_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "ProjRmsComputeHBackward kernel rejected a shape its applicability check accepted");
    }
}

}  // namespace mhc
}  // namespace ftrain

namespace ftrain {
namespace mhc {
template class Bf16ProjRmsComputeHBwdBase<Bf16ProjRmsComputeHBwdMmacGradX>;
template class Bf16ProjRmsComputeHBwdBase<Bf16ProjRmsComputeHBwd>;
template class Bf16ProjRmsComputeHBwdBase<Bf16ProjRmsComputeHBwdMmac>;
}  // namespace mhc
}  // namespace ftrain
