// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/proj_rms_fwd/mixed_fp32_proj_rms_fwd.hpp"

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
std::uint64_t mixedFp32ProjRmsFwdWorkspaceBytes(int rows, int outputs, int reduction, bool compute_h) {
    return proj_rms_fwd_workspace_bytes<Implementation>(rows, outputs, reduction, compute_h);
}

namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation>
MixedFp32ProjRmsFwdLaunch bindMixedFp32ProjRmsFwd(FTrainDataType x_type, FTrainDataType weight_type) {
    if (x_type == FTRAIN_DATA_TYPE_BF16 && weight_type == FTRAIN_DATA_TYPE_FP16)
        return &launchMixedFp32ProjRmsFwd<Implementation, FTRAIN_DATA_TYPE_BF16, FTRAIN_DATA_TYPE_FP16>;
    if (x_type == FTRAIN_DATA_TYPE_BF16 && weight_type == FTRAIN_DATA_TYPE_FP32)
        return &launchMixedFp32ProjRmsFwd<Implementation, FTRAIN_DATA_TYPE_BF16, FTRAIN_DATA_TYPE_FP32>;
    if (x_type == FTRAIN_DATA_TYPE_FP16 && weight_type == FTRAIN_DATA_TYPE_BF16)
        return &launchMixedFp32ProjRmsFwd<Implementation, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16>;
    if (x_type == FTRAIN_DATA_TYPE_FP16 && weight_type == FTRAIN_DATA_TYPE_FP32)
        return &launchMixedFp32ProjRmsFwd<Implementation, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_FP32>;
    if (x_type == FTRAIN_DATA_TYPE_FP32 && weight_type == FTRAIN_DATA_TYPE_BF16)
        return &launchMixedFp32ProjRmsFwd<Implementation, FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_BF16>;
    if (x_type == FTRAIN_DATA_TYPE_FP32 && weight_type == FTRAIN_DATA_TYPE_FP16)
        return &launchMixedFp32ProjRmsFwd<Implementation, FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16>;
    FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured mixed storage types are not instantiated");
}

}  // namespace

template<class Implementation>
bool MixedFp32ProjRmsFwdBase<Implementation>::isApplicable(const ProjRmsFwdProblem& problem) {
    if (!(problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")) { return false; }
    if constexpr (Implementation::kMaskedSplit) {
        if (!problem.requiresMaskedLoads() || problem.getDevice().arch != "gfx938" ||
            problem.getReduction() < Implementation::kSplit * problem.getFragmentColumns()) {
            return false;
        }
    } else if constexpr (Implementation::kSplit > 1) {
        if (problem.requiresMaskedLoads() ||
            problem.getReduction() % (Implementation::kSplit * problem.getFragmentColumns()) != 0) {
            return false;
        }
    }

    if (problem.getRows() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }
    // MMAC chunks round K up and form signed int indices within the padded tile.
    constexpr std::uint64_t chunk = 64;
    if (problem.getReduction() > std::numeric_limits<std::int32_t>::max() - (chunk - 1)) { return false; }
    if (problem.getOutputs() == 0 || problem.getOutputs() > 32 || problem.getReduction() == 0) { return false; }

    const auto x_type      = problem.getXDataType();
    const auto weight_type = problem.getWeightDataType();
    if (x_type == weight_type ||
        (x_type != FTRAIN_DATA_TYPE_BF16 && x_type != FTRAIN_DATA_TYPE_FP16 && x_type != FTRAIN_DATA_TYPE_FP32) ||
        (weight_type != FTRAIN_DATA_TYPE_BF16 && weight_type != FTRAIN_DATA_TYPE_FP16 &&
         weight_type != FTRAIN_DATA_TYPE_FP32)) {
        return false;
    }

    if (computeType(problem) != FTRAIN_DATA_TYPE_FP32) { return false; }
    if (problem.getProjDataType() != problem.getXDataType() || problem.getRDataType() != problem.getXDataType()) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getXMemory()) %
                (problem.getXDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getWeightMemory()) %
                (problem.getWeightDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getProjMemory()) %
                (problem.getProjDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getRMemory()) %
                (problem.getRDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0) {
        return false;
    }
    return true;
}

template<class Implementation>
std::uint64_t MixedFp32ProjRmsFwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
MixedFp32ProjRmsFwdBase<Implementation>::MixedFp32ProjRmsFwdBase(const ProjRmsFwdProblem& problem) {
    x_type_      = problem.getXDataType();
    weight_type_ = problem.getWeightDataType();
    launch_      = bindMixedFp32ProjRmsFwd<Implementation>(x_type_, weight_type_);

    x_               = problem.getXMemory();
    weight_          = problem.getWeightMemory();
    proj_            = problem.getProjMemory();
    r_               = problem.getRMemory();
    rows_            = static_cast<int>(problem.getRows());
    outputs_         = static_cast<int>(problem.getOutputs());
    reduction_       = static_cast<int>(problem.getReduction());
    eps_             = problem.getEps();
    workspace_bytes_ = mixedFp32ProjRmsFwdWorkspaceBytes<Implementation>(rows_, outputs_, reduction_, false);
}

template<class Implementation>
void MixedFp32ProjRmsFwdBase<Implementation>::execute(void* workspace, uint64_t, hipStream_t stream) const {
    const bool launched =
        launch_(stream, x_, weight_, proj_, r_, rows_, outputs_, reduction_, eps_, workspace, x_type_, weight_type_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "ProjRmsForward kernel rejected a shape its applicability check accepted");
    }
}

template class MixedFp32ProjRmsFwdBase<MixedFp32ProjRmsFwd>;
template class MixedFp32ProjRmsFwdBase<MixedFp32ProjRmsFwdSplit2>;
template class MixedFp32ProjRmsFwdBase<MixedFp32ProjRmsFwdSplit4>;
template class MixedFp32ProjRmsFwdBase<MixedFp32ProjRmsFwdSplit8>;
template class MixedFp32ProjRmsFwdBase<MixedFp32ProjRmsFwdMaskedSplit<4>>;
template class MixedFp32ProjRmsFwdBase<MixedFp32ProjRmsFwdMaskedSplit<8>>;
template class MixedFp32ProjRmsFwdBase<MixedFp32ProjRmsFwdMaskedSplit<16>>;
}  // namespace mhc
}  // namespace ftrain
