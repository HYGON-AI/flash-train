// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <memory>

#include "flash_train/primitive/hygon/thd_compressor_compact_bwd/fp16_thd_compressor_compact_bwd.hpp"

namespace ftrain {

const char* Fp16ThdCompressorCompactBwd::getName() const noexcept { return "Fp16ThdCompressorCompactBwd"; }

std::unique_ptr<PrimitiveBase> Fp16ThdCompressorCompactBwd::clone() const {
    return std::make_unique<Fp16ThdCompressorCompactBwd>(*this);
}

Result Fp16ThdCompressorCompactBwd::isApplicable(const ThdCompressorCompactBwdProblem& problem,
                                                 const Constraints&) const {
    if (problem.getNumericType() != FTRAIN_NUMERIC_TYPE_FP16) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "THD layout precision does not match the primitive");
    }
    return Result{};
}

std::uint64_t Fp16ThdCompressorCompactBwd::getRequiredWorkspaceBytes() const noexcept { return 0; }

void Fp16ThdCompressorCompactBwd::configure(const ThdCompressorCompactBwdProblem& problem) { args_.emplace(problem); }

void Fp16ThdCompressorCompactBwd::executeImpl(const Resources& resources) {
    launchFp16ThdCompressorCompactBwd(*args_, resources.getStream());
}

}  // namespace ftrain
