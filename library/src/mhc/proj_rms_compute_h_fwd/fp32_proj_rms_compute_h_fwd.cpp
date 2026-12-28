// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/proj_rms_compute_h_fwd/fp32_proj_rms_compute_h_fwd.hpp"

// Device capability and shape applicability belong to host-side configuration.
namespace ftrain {
namespace mhc {
namespace {
template<class Implementation>
static size_t proj_rms_fwd_workspace_bytes(int M, int N, int K, bool compute_h) {
    size_t bytes = 0;
    {
        const int n_tiles = (N + 15) / 16;
        const int split   = Implementation::kSplit;
        if (split > 1) {
            bytes = (size_t)split * M * (N + 1) * sizeof(float) + (size_t)((M + (64) - 1) / (64)) * sizeof(int);
        }
    }
    return bytes;
}
}  // namespace

template<class Implementation>
std::uint64_t fp32ProjRmsComputeHFwdWorkspaceBytes(int rows, int outputs, int reduction, bool compute_h) {
    return proj_rms_fwd_workspace_bytes<Implementation>(rows, outputs, reduction, compute_h);
}

namespace {

bool supportsShape(const ProjRmsComputeHFwdProblem& problem) noexcept {
    constexpr std::uint64_t fragment = 8;
    return problem.getOutputs() > 0 && problem.getOutputs() <= 32 && problem.getReduction() >= fragment &&
           problem.getReduction() % fragment == 0;
}

}  // namespace

template<class Implementation>
bool Fp32ProjRmsComputeHFwdBase<Implementation>::isApplicable(const ProjRmsComputeHFwdProblem& problem) {
    // gfx938 large-K kernels can load an element-aligned storage view directly.
    if (((reinterpret_cast<std::uintptr_t>(problem.getXMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getWeightMemory())) &
         15) != 0 &&
        (problem.getReduction() < 4096 || problem.getDevice().arch != "gfx938")) {
        return false;
    }
    if (!(problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")) { return false; }
    if ((Implementation::kV2FullK || Implementation::kV2ConflictFreeFullK) && problem.getReduction() % 64 != 0) {
        return false;
    }
    if (!(problem.getReduction() % Implementation::kSplit == 0 &&
          (problem.getReduction() / Implementation::kSplit) % 8 == 0)) {
        return false;
    }

    if (problem.getRows() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }
    // MMAC chunks round K up and form signed int indices within the padded tile.
    constexpr std::uint64_t chunk = 64;
    if (problem.getReduction() > std::numeric_limits<std::int32_t>::max() - (chunk - 1)) { return false; }
    if (!supportsShape(problem)) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_FP32) { return false; }
    if (problem.getXDataType() != FTRAIN_DATA_TYPE_FP32 || problem.getWeightDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getAlphaPreDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getAlphaPostDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getAlphaResDataType() != FTRAIN_DATA_TYPE_FP32 || problem.getBiasDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getHPreDataType() != FTRAIN_DATA_TYPE_FP32 || problem.getHPostDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getHResDataType() != FTRAIN_DATA_TYPE_FP32 || problem.getRDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getProjDataType() != FTRAIN_DATA_TYPE_FP32) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getXMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getWeightMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAlphaPreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAlphaPostMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAlphaResMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getBiasMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHPreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHPostMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHResMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getRMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getProjMemory()) % alignof(float) != 0) {
        return false;
    }
    return true;
}

template<class Implementation>
std::uint64_t Fp32ProjRmsComputeHFwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
Fp32ProjRmsComputeHFwdBase<Implementation>::Fp32ProjRmsComputeHFwdBase(const ProjRmsComputeHFwdProblem& problem) {
    x_               = problem.getXMemory();
    weight_          = problem.getWeightMemory();
    alpha_pre_       = static_cast<const float*>(problem.getAlphaPreMemory());
    alpha_post_      = static_cast<const float*>(problem.getAlphaPostMemory());
    alpha_res_       = static_cast<const float*>(problem.getAlphaResMemory());
    bias_            = static_cast<const float*>(problem.getBiasMemory());
    h_pre_           = problem.getHPreMemory();
    h_post_          = problem.getHPostMemory();
    h_res_           = problem.getHResMemory();
    r_               = problem.getRMemory();
    proj_            = problem.getProjMemory();
    rows_            = static_cast<int>(problem.getRows());
    outputs_         = static_cast<int>(problem.getOutputs());
    num_streams_     = static_cast<int>(problem.getStreamCount());
    reduction_       = static_cast<int>(problem.getReduction());
    eps_             = problem.getEps();
    compute_h_eps_   = problem.getComputeHEps();
    workspace_bytes_ = fp32ProjRmsComputeHFwdWorkspaceBytes<Implementation>(rows_, outputs_, reduction_, true);
}

template<class Implementation>
void Fp32ProjRmsComputeHFwdBase<Implementation>::execute(void* workspace, uint64_t, hipStream_t stream) const {
    const bool launched = launchFp32ProjRmsComputeHFwd<Implementation>(stream,
                                                                       x_,
                                                                       weight_,
                                                                       proj_,
                                                                       r_,
                                                                       alpha_pre_,
                                                                       alpha_post_,
                                                                       alpha_res_,
                                                                       bias_,
                                                                       h_pre_,
                                                                       h_post_,
                                                                       h_res_,
                                                                       rows_,
                                                                       outputs_,
                                                                       num_streams_,
                                                                       reduction_,
                                                                       eps_,
                                                                       compute_h_eps_,
                                                                       workspace);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "ProjRmsComputeHForward kernel rejected a shape its applicability check accepted");
    }
}

template class Fp32ProjRmsComputeHFwdBase<Fp32ProjRmsComputeHFwdV2FullK>;
template class Fp32ProjRmsComputeHFwdBase<Fp32ProjRmsComputeHFwdV2ConflictFreeFullK>;
template class Fp32ProjRmsComputeHFwdBase<Fp32ProjRmsComputeHFwd>;
template class Fp32ProjRmsComputeHFwdBase<Fp32ProjRmsComputeHFwdSplit2>;
template class Fp32ProjRmsComputeHFwdBase<Fp32ProjRmsComputeHFwdSplit4>;
template class Fp32ProjRmsComputeHFwdBase<Fp32ProjRmsComputeHFwdSplit8>;
template class Fp32ProjRmsComputeHFwdBase<Fp32ProjRmsComputeHFwdV2>;
template class Fp32ProjRmsComputeHFwdBase<Fp32ProjRmsComputeHFwdV2ConflictFree>;
}  // namespace mhc
}  // namespace ftrain
