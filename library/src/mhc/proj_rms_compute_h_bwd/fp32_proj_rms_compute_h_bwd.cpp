// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/mmac_device.hpp"
#include "flash_train/mhc/proj_rms_compute_h_bwd/fp32_proj_rms_compute_h_bwd.hpp"

namespace ftrain {
namespace mhc {
namespace {

bool supportsShape(const ProjRmsComputeHBwdProblem& problem) noexcept {
    constexpr std::uint64_t fragment = 8;
    return problem.getOutputs() > 0 && problem.getOutputs() <= 32 && problem.getReduction() >= fragment &&
           problem.getReduction() % fragment == 0;
}

// The three mHC scalars (alpha_pre, alpha_post, alpha_res) accumulate into one
// FP32 gradient vector of this size.
constexpr std::uint64_t kAlphaGradientBytes = 3 * sizeof(float);

}  // namespace

template<class Implementation>
bool Fp32ProjRmsComputeHBwdBase<Implementation>::isApplicable(const ProjRmsComputeHBwdProblem& problem) {
    // The grad-X epilogue still uses aligned stores. Large-K gfx938
    // kernels stage element-aligned X and weights without a separate copy.
    if (!Implementation::kPortable) {
        const auto inputs = reinterpret_cast<std::uintptr_t>(problem.getXMemory()) |
                            reinterpret_cast<std::uintptr_t>(problem.getWeightMemory());
        if ((reinterpret_cast<std::uintptr_t>(problem.getGradXMemory()) & 15) != 0 ||
            ((inputs & 15) != 0 && (problem.getReduction() < 4096 || problem.getDevice().arch != "gfx938"))) {
            return false;
        }
    }
    if (!Implementation::kPortable && !(problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")) {
        return false;
    }
    const bool separate_gradients = Implementation::kMmacGradX && problem.supportsUniformSeparateGradients() &&
                                    (problem.getDevice().arch == "gfx938");
    if (!(Implementation::kPortable || separate_gradients ||
          (problem.getOutputs() > 0 && problem.getOutputs() <= 32 && problem.getReduction() % 256 == 0))) {
        return false;
    }

    if (problem.getRows() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }
    // The portable path rounds K up to a 16-column tile using signed int arithmetic.
    if (problem.getReduction() > std::numeric_limits<std::int32_t>::max() - 15) { return false; }
    if (!supportsShape(problem)) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_FP32) { return false; }
    if (problem.getGradHPreDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getGradHPostDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getGradHResDataType() != FTRAIN_DATA_TYPE_FP32 || problem.getGradRDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getHPreDataType() != FTRAIN_DATA_TYPE_FP32 || problem.getHPostDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getProjDataType() != FTRAIN_DATA_TYPE_FP32 || problem.getRDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getXDataType() != FTRAIN_DATA_TYPE_FP32 || problem.getWeightDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getAlphaPreDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getAlphaPostDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getAlphaResDataType() != FTRAIN_DATA_TYPE_FP32 || problem.getGradXDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getGradWeightDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getGradAlphaDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getGradBiasDataType() != FTRAIN_DATA_TYPE_FP32) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getGradHPreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradHPostMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradHResMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradRMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHPreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHPostMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getProjMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getRMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getXMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getWeightMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAlphaPreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAlphaPostMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAlphaResMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradXMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradWeightMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradAlphaMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradBiasMemory()) % alignof(float) != 0) {
        return false;
    }
    return true;
}

template<class Implementation>
std::uint64_t Fp32ProjRmsComputeHBwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
Fp32ProjRmsComputeHBwdBase<Implementation>::Fp32ProjRmsComputeHBwdBase(const ProjRmsComputeHBwdProblem& problem) {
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
    ordered_ = problem.usesOrderedBackward() || (!Implementation::kPortable && problem.prefersOrderedUniformMmac() &&
                                                 (problem.getDevice().arch == "gfx938"));
    // The kernel's float scratch scales with the problem; the Primitive owns
    // it so the launch stays free of allocator calls (and graph-capturable).
    workspace_bytes_ = 0;
    workspace_bytes_ +=
        fp32ProjRmsComputeHBwdWorkspaceFloats<Implementation>(rows_, outputs_, reduction_) * sizeof(float);
}

template<class Implementation>
void Fp32ProjRmsComputeHBwdBase<Implementation>::execute(void* workspace, uint64_t, hipStream_t stream) const {
    // Ordered reduction overwrites both outputs. Only the atomic path needs a clear.
    if (!ordered_) {
        fp32ProjRmsComputeHBwdZeroMemory(stream, grad_alpha_, kAlphaGradientBytes);
        fp32ProjRmsComputeHBwdZeroMemory(stream, grad_bias_, static_cast<std::uint64_t>(outputs_) * sizeof(float));
    }
    float* const floats = static_cast<float*>(workspace);
    const bool launched = launchFp32ProjRmsComputeHBwd<Implementation>(stream,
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
                                                                       ordered_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "ProjRmsComputeHBackward kernel rejected a shape its applicability check accepted");
    }
}

}  // namespace mhc
}  // namespace ftrain

namespace ftrain {
namespace mhc {
template class Fp32ProjRmsComputeHBwdBase<Fp32ProjRmsComputeHBwdMmacGradX>;
template class Fp32ProjRmsComputeHBwdBase<Fp32ProjRmsComputeHBwd>;
template class Fp32ProjRmsComputeHBwdBase<Fp32ProjRmsComputeHBwdMmac>;
}  // namespace mhc
}  // namespace ftrain
