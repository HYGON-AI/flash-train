// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/proj_rms_compute_h_fwd/mixed_fp32_proj_rms_compute_h_fwd.hpp"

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
std::uint64_t mixedFp32ProjRmsComputeHFwdWorkspaceBytes(int rows, int outputs, int reduction, bool compute_h) {
    return proj_rms_fwd_workspace_bytes<Implementation>(rows, outputs, reduction, compute_h);
}

namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation, bool FP32_STATE>
MixedFp32ProjRmsComputeHFwdLaunch bindMixedFp32ProjRmsComputeHFwd(FTrainDataType x_type, FTrainDataType weight_type) {
    if constexpr (Implementation::kAllOutputSplit) {
        return &launchMixedFp32ProjRmsComputeHFwd<Implementation, FTRAIN_DATA_TYPE_BF16, FTRAIN_DATA_TYPE_FP32, true>;
    } else {
        if (x_type == FTRAIN_DATA_TYPE_BF16 && weight_type == FTRAIN_DATA_TYPE_FP16)
            return &launchMixedFp32ProjRmsComputeHFwd<Implementation,
                                                      FTRAIN_DATA_TYPE_BF16,
                                                      FTRAIN_DATA_TYPE_FP16,
                                                      FP32_STATE>;
        if (x_type == FTRAIN_DATA_TYPE_BF16 && weight_type == FTRAIN_DATA_TYPE_FP32)
            return &launchMixedFp32ProjRmsComputeHFwd<Implementation,
                                                      FTRAIN_DATA_TYPE_BF16,
                                                      FTRAIN_DATA_TYPE_FP32,
                                                      FP32_STATE>;
        if (x_type == FTRAIN_DATA_TYPE_FP16 && weight_type == FTRAIN_DATA_TYPE_BF16)
            return &launchMixedFp32ProjRmsComputeHFwd<Implementation,
                                                      FTRAIN_DATA_TYPE_FP16,
                                                      FTRAIN_DATA_TYPE_BF16,
                                                      FP32_STATE>;
        if (x_type == FTRAIN_DATA_TYPE_FP16 && weight_type == FTRAIN_DATA_TYPE_FP32)
            return &launchMixedFp32ProjRmsComputeHFwd<Implementation,
                                                      FTRAIN_DATA_TYPE_FP16,
                                                      FTRAIN_DATA_TYPE_FP32,
                                                      FP32_STATE>;
        if (x_type == FTRAIN_DATA_TYPE_FP32 && weight_type == FTRAIN_DATA_TYPE_BF16)
            return &launchMixedFp32ProjRmsComputeHFwd<Implementation,
                                                      FTRAIN_DATA_TYPE_FP32,
                                                      FTRAIN_DATA_TYPE_BF16,
                                                      FP32_STATE>;
        if (x_type == FTRAIN_DATA_TYPE_FP32 && weight_type == FTRAIN_DATA_TYPE_FP16)
            return &launchMixedFp32ProjRmsComputeHFwd<Implementation,
                                                      FTRAIN_DATA_TYPE_FP32,
                                                      FTRAIN_DATA_TYPE_FP16,
                                                      FP32_STATE>;
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured mixed storage types are not instantiated");
    }
}

bool supportsShape(const ProjRmsComputeHFwdProblem& problem) noexcept {
    const std::uint64_t fragment = problem.getXDataType() == FTRAIN_DATA_TYPE_FP32 ? 8 : 16;
    return problem.getOutputs() > 0 && problem.getOutputs() <= 32 && problem.getReduction() >= fragment &&
           problem.getReduction() % fragment == 0;
}

}  // namespace

template<class Implementation>
bool MixedFp32ProjRmsComputeHFwdBase<Implementation>::isApplicable(const ProjRmsComputeHFwdProblem& problem) {
    if constexpr (Implementation::kAllOutputSplit) {
        if (!problem.supportsAllOutputSplit() &&
            (!problem.supportsAllOutputSplit(true) ||
             !(problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")))
            return false;
    }
    const bool scalar_inputs = Implementation::kV2ConflictFree && problem.getReduction() >= 4096 &&
                               problem.getXDataType() == FTRAIN_DATA_TYPE_BF16 &&
                               problem.getWeightDataType() == FTRAIN_DATA_TYPE_FP32;
    if (((reinterpret_cast<std::uintptr_t>(problem.getXMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getWeightMemory())) &
         15) != 0 &&
        (!(Implementation::kAllOutputSplit || scalar_inputs) ||
         !(problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938"))) {
        return false;
    }
    if (!(problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")) { return false; }
    if ((Implementation::kV2FullK || Implementation::kV2ConflictFreeFullK) && problem.getReduction() % 64 != 0) {
        return false;
    }
    if constexpr (!Implementation::kAllOutputSplit) {
        if (problem.getReduction() % Implementation::kSplit != 0 ||
            (problem.getReduction() / Implementation::kSplit) % 8 != 0) {
            return false;
        }
    }

    if (problem.getRows() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }
    // MMAC chunks round K up and form signed int indices within the padded tile.
    constexpr std::uint64_t chunk = 64;
    if (problem.getReduction() > std::numeric_limits<std::int32_t>::max() - (chunk - 1)) { return false; }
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
    if (problem.getAlphaPreDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getAlphaPostDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getAlphaResDataType() != FTRAIN_DATA_TYPE_FP32 || problem.getBiasDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getHPostDataType() != state_type || problem.getHResDataType() != state_type ||
        problem.getRDataType() != state_type || problem.getProjDataType() != state_type) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getXMemory()) %
                (problem.getXDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getWeightMemory()) %
                (problem.getWeightDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAlphaPreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAlphaPostMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAlphaResMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getBiasMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHPreMemory()) %
                (problem.getHPreDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHPostMemory()) %
                (problem.getHPostDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getHResMemory()) %
                (problem.getHResDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getRMemory()) %
                (problem.getRDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getProjMemory()) %
                (problem.getProjDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0) {
        return false;
    }
    return true;
}

template<class Implementation>
std::uint64_t MixedFp32ProjRmsComputeHFwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
MixedFp32ProjRmsComputeHFwdBase<Implementation>::MixedFp32ProjRmsComputeHFwdBase(
    const ProjRmsComputeHFwdProblem& problem) {
    x_type_      = problem.getXDataType();
    weight_type_ = problem.getWeightDataType();
    launch_      = problem.getHPreDataType() == FTRAIN_DATA_TYPE_FP32 && x_type_ != FTRAIN_DATA_TYPE_FP32
                       ? bindMixedFp32ProjRmsComputeHFwd<Implementation, true>(x_type_, weight_type_)
                       : bindMixedFp32ProjRmsComputeHFwd<Implementation, false>(x_type_, weight_type_);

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
    workspace_bytes_ = mixedFp32ProjRmsComputeHFwdWorkspaceBytes<Implementation>(rows_, outputs_, reduction_, true);
}

template<class Implementation>
void MixedFp32ProjRmsComputeHFwdBase<Implementation>::execute(void* workspace, uint64_t, hipStream_t stream) const {
    const bool launched = launch_(stream,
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
                                  x_type_,
                                  weight_type_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "ProjRmsComputeHForward kernel rejected a shape its applicability check accepted");
    }
}

template class MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdAllOutputSplit2>;
template class MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdAllOutputSplit4>;
template class MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdAllOutputSplit8>;
template class MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdAllOutputSplit16>;

template class MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdV2FullK>;
template class MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdV2ConflictFreeFullK>;
template class MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwd>;
template class MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdSplit2>;
template class MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdSplit4>;
template class MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdSplit8>;
template class MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdV2>;
template class MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdV2ConflictFree>;
}  // namespace mhc
}  // namespace ftrain
