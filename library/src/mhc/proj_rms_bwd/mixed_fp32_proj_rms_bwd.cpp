// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/proj_rms_bwd/mixed_fp32_proj_rms_bwd.hpp"

namespace ftrain {
namespace mhc {
namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation>
MixedFp32ProjRmsBwdLaunch bindMixedFp32ProjRmsBwd(FTrainDataType x_type, FTrainDataType weight_type) {
    if (x_type == FTRAIN_DATA_TYPE_BF16 && weight_type == FTRAIN_DATA_TYPE_FP16)
        return &launchMixedFp32ProjRmsBwd<Implementation, FTRAIN_DATA_TYPE_BF16, FTRAIN_DATA_TYPE_FP16>;
    if (x_type == FTRAIN_DATA_TYPE_BF16 && weight_type == FTRAIN_DATA_TYPE_FP32)
        return &launchMixedFp32ProjRmsBwd<Implementation, FTRAIN_DATA_TYPE_BF16, FTRAIN_DATA_TYPE_FP32>;
    if (x_type == FTRAIN_DATA_TYPE_FP16 && weight_type == FTRAIN_DATA_TYPE_BF16)
        return &launchMixedFp32ProjRmsBwd<Implementation, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16>;
    if (x_type == FTRAIN_DATA_TYPE_FP16 && weight_type == FTRAIN_DATA_TYPE_FP32)
        return &launchMixedFp32ProjRmsBwd<Implementation, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_FP32>;
    if (x_type == FTRAIN_DATA_TYPE_FP32 && weight_type == FTRAIN_DATA_TYPE_BF16)
        return &launchMixedFp32ProjRmsBwd<Implementation, FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_BF16>;
    if (x_type == FTRAIN_DATA_TYPE_FP32 && weight_type == FTRAIN_DATA_TYPE_FP16)
        return &launchMixedFp32ProjRmsBwd<Implementation, FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16>;
    FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured mixed storage types are not instantiated");
}

bool supportsShape(const ProjRmsBwdProblem& problem) noexcept {
    return problem.getOutputs() > 0 && problem.getOutputs() <= 32 && problem.getReduction() > 0;
}

}  // namespace

template<class Implementation>
bool MixedFp32ProjRmsBwdBase<Implementation>::isApplicable(const ProjRmsBwdProblem& problem) {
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

    const auto x_type      = problem.getXDataType();
    const auto weight_type = problem.getWeightDataType();
    if (x_type == weight_type ||
        (x_type != FTRAIN_DATA_TYPE_BF16 && x_type != FTRAIN_DATA_TYPE_FP16 && x_type != FTRAIN_DATA_TYPE_FP32) ||
        (weight_type != FTRAIN_DATA_TYPE_BF16 && weight_type != FTRAIN_DATA_TYPE_FP16 &&
         weight_type != FTRAIN_DATA_TYPE_FP32)) {
        return false;
    }

    if (computeType(problem) != FTRAIN_DATA_TYPE_FP32) { return false; }
    if (problem.getGradProjDataType() != problem.getXDataType() ||
        problem.getGradRDataType() != problem.getXDataType() || problem.getRDataType() != problem.getXDataType() ||
        problem.getGradXDataType() != problem.getXDataType() ||
        problem.getGradWeightDataType() != problem.getWeightDataType()) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getGradProjMemory()) %
                (problem.getGradProjDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradRMemory()) %
                (problem.getGradRDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getXMemory()) %
                (problem.getXDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getWeightMemory()) %
                (problem.getWeightDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getRMemory()) %
                (problem.getRDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradXMemory()) %
                (problem.getGradXDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradWeightMemory()) %
                (problem.getGradWeightDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0) {
        return false;
    }
    return true;
}

template<class Implementation>
std::uint64_t MixedFp32ProjRmsBwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return 0;
}

template<class Implementation>
MixedFp32ProjRmsBwdBase<Implementation>::MixedFp32ProjRmsBwdBase(const ProjRmsBwdProblem& problem) {
    x_type_      = problem.getXDataType();
    weight_type_ = problem.getWeightDataType();
    launch_      = bindMixedFp32ProjRmsBwd<Implementation>(x_type_, weight_type_);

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
void MixedFp32ProjRmsBwdBase<Implementation>::execute(void*, uint64_t, hipStream_t stream) const {
    const bool launched = launch_(stream,
                                  grad_proj_,
                                  grad_r_,
                                  x_,
                                  weight_,
                                  r_,
                                  grad_x_,
                                  grad_weight_,
                                  rows_,
                                  outputs_,
                                  reduction_,
                                  eps_,
                                  x_type_,
                                  weight_type_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "ProjRmsBackward kernel rejected a shape its applicability check accepted");
    }
}

template class MixedFp32ProjRmsBwdBase<MixedFp32ProjRmsBwd>;
template class MixedFp32ProjRmsBwdBase<MixedFp32ProjRmsBwdMmac>;
}  // namespace mhc
}  // namespace ftrain
