// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <memory>

#include "flash_train/primitive/hygon/thd_compressor_compact_fwd/fp16_thd_compressor_compact_fwd.hpp"

namespace ftrain {

const char* Fp16ThdCompressorCompactFwd::getName() const noexcept { return "Fp16ThdCompressorCompactFwd"; }

std::unique_ptr<PrimitiveBase> Fp16ThdCompressorCompactFwd::clone() const {
    return std::make_unique<Fp16ThdCompressorCompactFwd>(*this);
}

Result Fp16ThdCompressorCompactFwd::isApplicable(const ThdCompressorCompactFwdProblem& problem,
                                                 const Constraints&) const {
    if (problem.getNumericType() != FTRAIN_NUMERIC_TYPE_FP16) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "THD layout precision does not match the primitive");
    }
    return Result{};
}

std::uint64_t Fp16ThdCompressorCompactFwd::getRequiredWorkspaceBytes() const noexcept { return 0; }

void Fp16ThdCompressorCompactFwd::configure(const ThdCompressorCompactFwdProblem& problem) { args_.emplace(problem); }

void Fp16ThdCompressorCompactFwd::executeImpl(const Resources& resources) {
    launchFp16ThdCompressorCompactFwd(*args_, resources.getStream());
}

}  // namespace ftrain
