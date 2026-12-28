// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/proj_rms_bwd/bf16_proj_rms_bwd.hpp"

namespace ftrain {
namespace mhc {
namespace {

bool supportsShape(const ProjRmsBwdProblem& problem) noexcept {
    return problem.getOutputs() > 0 && problem.getOutputs() <= 32 && problem.getReduction() > 0;
}

}  // namespace

template<class Implementation>
bool Bf16ProjRmsBwdBase<Implementation>::isApplicable(const ProjRmsBwdProblem& problem) {
    // The MMAC staging and grad-X epilogue use vector memory accesses.
    if (!Implementation::kPortable && (((reinterpret_cast<std::uintptr_t>(problem.getXMemory()) |
                                         reinterpret_cast<std::uintptr_t>(problem.getWeightMemory()) |
                                         reinterpret_cast<std::uintptr_t>(problem.getGradXMemory()) |
                                         reinterpret_cast<std::uintptr_t>(problem.getGradProjMemory())) &
                                        15) != 0)) {
        return false;
    }
    if (Implementation::kMmac && problem.getGradProjDataType() == computeType(problem) &&
        problem.getOutputs() % (problem.getGradProjDataType() == FTRAIN_DATA_TYPE_FP32 ? 4 : 8) != 0) {
        return false;
    }
    if (!Implementation::kPortable && !(problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")) {
        return false;
    }
    if (!(!Implementation::kMmac || (problem.getOutputs() > 0 && problem.getOutputs() <= 32 &&
                                     problem.getReduction() % ((computeType(problem) == FTRAIN_DATA_TYPE_BF16 ||
                                                                computeType(problem) == FTRAIN_DATA_TYPE_FP16)
                                                                   ? 512
                                                                   : 256) ==
                                         0))) {
        return false;
    }

    if (problem.getRows() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }
    // The portable path rounds K up to a 16-column tile using signed int arithmetic.
    if (problem.getReduction() > std::numeric_limits<std::int32_t>::max() - 15) { return false; }
    if (!supportsShape(problem)) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return false; }
    if (problem.getGradProjDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getGradRDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getXDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getWeightDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getRDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getGradXDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getGradWeightDataType() != FTRAIN_DATA_TYPE_BF16) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getGradProjMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradRMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getXMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getWeightMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getRMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradXMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradWeightMemory()) % alignof(std::uint16_t) != 0) {
        return false;
    }
    return true;
}

template<class Implementation>
std::uint64_t Bf16ProjRmsBwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return 0;
}

template<class Implementation>
Bf16ProjRmsBwdBase<Implementation>::Bf16ProjRmsBwdBase(const ProjRmsBwdProblem& problem) {
    grad_proj_   = problem.getGradProjMemory();
    grad_r_      = problem.getGradRMemory();
    x_           = problem.getXMemory();
    weight_      = problem.getWeightMemory();
    r_           = problem.getRMemory();
    grad_x_      = problem.getGradXMemory();
    grad_weight_ = problem.getGradWeightMemory();
    rows_        = static_cast<int>(problem.getRows());
    outputs_     = static_cast<int>(problem.getOutputs());
    reduction_   = static_cast<int>(problem.getReduction());
    eps_         = problem.getEps();
}

template<class Implementation>
void Bf16ProjRmsBwdBase<Implementation>::execute(void*, uint64_t, hipStream_t stream) const {
    const bool launched = launchBf16ProjRmsBwd<Implementation>(
        stream, grad_proj_, grad_r_, x_, weight_, r_, grad_x_, grad_weight_, rows_, outputs_, reduction_, eps_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "ProjRmsBackward kernel rejected a shape its applicability check accepted");
    }
}

}  // namespace mhc
}  // namespace ftrain

namespace ftrain {
namespace mhc {
template class Bf16ProjRmsBwdBase<Bf16ProjRmsBwd>;
template class Bf16ProjRmsBwdBase<Bf16ProjRmsBwdMmac>;
}  // namespace mhc
}  // namespace ftrain
