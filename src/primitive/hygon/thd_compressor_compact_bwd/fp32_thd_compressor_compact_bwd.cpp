// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <memory>

#include "flash_train/primitive/hygon/thd_compressor_compact_bwd/fp32_thd_compressor_compact_bwd.hpp"

namespace ftrain {

const char* Fp32ThdCompressorCompactBwd::getName() const noexcept { return "Fp32ThdCompressorCompactBwd"; }

std::unique_ptr<PrimitiveBase> Fp32ThdCompressorCompactBwd::clone() const {
    return std::make_unique<Fp32ThdCompressorCompactBwd>(*this);
}

Result Fp32ThdCompressorCompactBwd::isApplicable(const ThdCompressorCompactBwdProblem& problem,
                                                 const Constraints&) const {
    if (problem.getNumericType() != FTRAIN_NUMERIC_TYPE_FP32) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "THD layout precision does not match the primitive");
    }
    return Result{};
}

std::uint64_t Fp32ThdCompressorCompactBwd::getRequiredWorkspaceBytes() const noexcept { return 0; }

void Fp32ThdCompressorCompactBwd::configure(const ThdCompressorCompactBwdProblem& problem) { args_.emplace(problem); }

void Fp32ThdCompressorCompactBwd::executeImpl(const Resources& resources) {
    launchFp32ThdCompressorCompactBwd(*args_, resources.getStream());
}

}  // namespace ftrain
