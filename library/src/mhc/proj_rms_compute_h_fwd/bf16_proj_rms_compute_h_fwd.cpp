// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/proj_rms_compute_h_fwd/bf16_proj_rms_compute_h_fwd.hpp"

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
std::uint64_t bf16ProjRmsComputeHFwdWorkspaceBytes(int rows, int outputs, int reduction, bool compute_h) {
    return proj_rms_fwd_workspace_bytes<Implementation>(rows, outputs, reduction, compute_h);
}

namespace {

bool supportsShape(const ProjRmsComputeHFwdProblem& problem, bool gfx938_tail) noexcept {
    const std::uint64_t fragment = gfx938_tail ? 8 : 16;
    return problem.getOutputs() > 0 && problem.getOutputs() <= 32 && problem.getReduction() >= fragment &&
           problem.getReduction() % fragment == 0;
}

}  // namespace

template<class Implementation>
bool Bf16ProjRmsComputeHFwdBase<Implementation>::isApplicable(const ProjRmsComputeHFwdProblem& problem) {
    // The native classic V2 templates can read element-aligned inputs directly.
    const auto k = problem.getReduction();
    const bool classic_native_offset =
        problem.getProjDataType() == FTRAIN_DATA_TYPE_FP32 &&
        ((Implementation::kV2 && k % 16 == 0) || (Implementation::kV2FullK && k % 128 == 0));
    // These half-fragment paths widen each BF16 element into FP32 LDS.
    if (((reinterpret_cast<std::uintptr_t>(problem.getXMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getWeightMemory())) &
         15) != 0 &&
        !(classic_native_offset && (problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")) &&
        !(((Implementation::kV2ConflictFree && problem.supportsShortHalfFragment()) ||
           (Implementation::kSplit1 && problem.supportsWideOffsetTail() && problem.getReduction() % 16 == 8)) &&
          (problem.getDevice().arch == "gfx938"))) {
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
    constexpr std::uint64_t chunk = 128;
    if (problem.getReduction() > std::numeric_limits<std::int32_t>::max() - (chunk - 1)) { return false; }
    // Eight-column slices already use FP32 staging when a BF16 fragment
    // would be incomplete. Keep the original shape gate on other devices.
    const bool gfx938_tail =
        problem.getReduction() >= 4096 && problem.getReduction() % 16 != 0 && (problem.getDevice().arch == "gfx938");
    if (!supportsShape(problem, gfx938_tail)) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return false; }
    if (problem.getXDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getWeightDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getAlphaPreDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getAlphaPostDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getAlphaResDataType() != FTRAIN_DATA_TYPE_FP32 || problem.getBiasDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getHPreDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getHPostDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getHResDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getRDataType() != FTRAIN_DATA_TYPE_BF16 ||
        (problem.getProjDataType() != FTRAIN_DATA_TYPE_BF16 && problem.getProjDataType() != FTRAIN_DATA_TYPE_FP32)) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getXMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getWeightMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAlphaPreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAlphaPostMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAlphaResMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getBiasMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHPreMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHPostMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHResMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getRMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getProjMemory()) %
                (problem.getProjDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0) {
        return false;
    }
    return true;
}

template<class Implementation>
std::uint64_t Bf16ProjRmsComputeHFwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
Bf16ProjRmsComputeHFwdBase<Implementation>::Bf16ProjRmsComputeHFwdBase(const ProjRmsComputeHFwdProblem& problem) {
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
    fp32_projection_ = problem.getProjDataType() == FTRAIN_DATA_TYPE_FP32;
    rows_            = static_cast<int>(problem.getRows());
    outputs_         = static_cast<int>(problem.getOutputs());
    num_streams_     = static_cast<int>(problem.getStreamCount());
    reduction_       = static_cast<int>(problem.getReduction());
    eps_             = problem.getEps();
    compute_h_eps_   = problem.getComputeHEps();
    workspace_bytes_ = bf16ProjRmsComputeHFwdWorkspaceBytes<Implementation>(rows_, outputs_, reduction_, true);
}

template<class Implementation>
void Bf16ProjRmsComputeHFwdBase<Implementation>::execute(void* workspace, uint64_t, hipStream_t stream) const {
    const bool launched = launchBf16ProjRmsComputeHFwd<Implementation>(stream,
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
                                                                       workspace,
                                                                       fp32_projection_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "ProjRmsComputeHForward kernel rejected a shape its applicability check accepted");
    }
}

template class Bf16ProjRmsComputeHFwdBase<Bf16ProjRmsComputeHFwdV2FullK>;
template class Bf16ProjRmsComputeHFwdBase<Bf16ProjRmsComputeHFwdV2ConflictFreeFullK>;
template class Bf16ProjRmsComputeHFwdBase<Bf16ProjRmsComputeHFwd>;
template class Bf16ProjRmsComputeHFwdBase<Bf16ProjRmsComputeHFwdSplit2>;
template class Bf16ProjRmsComputeHFwdBase<Bf16ProjRmsComputeHFwdSplit4>;
template class Bf16ProjRmsComputeHFwdBase<Bf16ProjRmsComputeHFwdSplit8>;
template class Bf16ProjRmsComputeHFwdBase<Bf16ProjRmsComputeHFwdV2>;
template class Bf16ProjRmsComputeHFwdBase<Bf16ProjRmsComputeHFwdV2ConflictFree>;
}  // namespace mhc
}  // namespace ftrain
