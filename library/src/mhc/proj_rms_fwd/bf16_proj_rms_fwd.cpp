// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/proj_rms_fwd/bf16_proj_rms_fwd.hpp"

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
std::uint64_t bf16ProjRmsFwdWorkspaceBytes(int rows, int outputs, int reduction, bool compute_h) {
    return proj_rms_fwd_workspace_bytes<Implementation>(rows, outputs, reduction, compute_h);
}

template<class Implementation>
bool Bf16ProjRmsFwdBase<Implementation>::isApplicable(const ProjRmsFwdProblem& problem) {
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
    constexpr std::uint64_t chunk = 128;
    if (problem.getReduction() > std::numeric_limits<std::int32_t>::max() - (chunk - 1)) { return false; }
    if (problem.getOutputs() == 0 || problem.getOutputs() > 32 || problem.getReduction() == 0) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return false; }
    if (problem.getXDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getWeightDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getProjDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getRDataType() != FTRAIN_DATA_TYPE_BF16) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getXMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getWeightMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getProjMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getRMemory()) % alignof(std::uint16_t) != 0) {
        return false;
    }
    return true;
}

template<class Implementation>
std::uint64_t Bf16ProjRmsFwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
Bf16ProjRmsFwdBase<Implementation>::Bf16ProjRmsFwdBase(const ProjRmsFwdProblem& problem) {
    x_               = problem.getXMemory();
    weight_          = problem.getWeightMemory();
    proj_            = problem.getProjMemory();
    r_               = problem.getRMemory();
    rows_            = static_cast<int>(problem.getRows());
    outputs_         = static_cast<int>(problem.getOutputs());
    reduction_       = static_cast<int>(problem.getReduction());
    eps_             = problem.getEps();
    workspace_bytes_ = bf16ProjRmsFwdWorkspaceBytes<Implementation>(rows_, outputs_, reduction_, false);
}

template<class Implementation>
void Bf16ProjRmsFwdBase<Implementation>::execute(void* workspace, uint64_t, hipStream_t stream) const {
    const bool launched = launchBf16ProjRmsFwd<Implementation>(
        stream, x_, weight_, proj_, r_, rows_, outputs_, reduction_, eps_, workspace);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "ProjRmsForward kernel rejected a shape its applicability check accepted");
    }
}

template class Bf16ProjRmsFwdBase<Bf16ProjRmsFwd>;
template class Bf16ProjRmsFwdBase<Bf16ProjRmsFwdSplit2>;
template class Bf16ProjRmsFwdBase<Bf16ProjRmsFwdSplit4>;
template class Bf16ProjRmsFwdBase<Bf16ProjRmsFwdSplit8>;
template class Bf16ProjRmsFwdBase<Bf16ProjRmsFwdMaskedSplit<4>>;
template class Bf16ProjRmsFwdBase<Bf16ProjRmsFwdMaskedSplit<8>>;
template class Bf16ProjRmsFwdBase<Bf16ProjRmsFwdMaskedSplit<16>>;
}  // namespace mhc
}  // namespace ftrain
