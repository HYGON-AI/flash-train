// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <memory>

#include "flash_train/primitive/hygon/thd_compressor_compact_fwd/fp32_thd_compressor_compact_fwd.hpp"

namespace ftrain {

const char* Fp32ThdCompressorCompactFwd::getName() const noexcept { return "Fp32ThdCompressorCompactFwd"; }

std::unique_ptr<PrimitiveBase> Fp32ThdCompressorCompactFwd::clone() const {
    return std::make_unique<Fp32ThdCompressorCompactFwd>(*this);
}

Result Fp32ThdCompressorCompactFwd::isApplicable(const ThdCompressorCompactFwdProblem& problem,
                                                 const Constraints&) const {
    if (problem.getNumericType() != FTRAIN_NUMERIC_TYPE_FP32) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "THD layout precision does not match the primitive");
    }
    return Result{};
}

std::uint64_t Fp32ThdCompressorCompactFwd::getRequiredWorkspaceBytes() const noexcept { return 0; }

void Fp32ThdCompressorCompactFwd::configure(const ThdCompressorCompactFwdProblem& problem) { args_.emplace(problem); }

void Fp32ThdCompressorCompactFwd::executeImpl(const Resources& resources) {
    launchFp32ThdCompressorCompactFwd(*args_, resources.getStream());
}

}  // namespace ftrain
