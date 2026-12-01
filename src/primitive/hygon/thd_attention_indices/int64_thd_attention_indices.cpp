// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <memory>

#include "flash_train/primitive/hygon/thd_attention_indices/int64_thd_attention_indices.hpp"

namespace ftrain {

const char* Int64ThdAttentionIndices::getName() const noexcept { return "Int64ThdAttentionIndices"; }

std::unique_ptr<PrimitiveBase> Int64ThdAttentionIndices::clone() const {
    return std::make_unique<Int64ThdAttentionIndices>(*this);
}

Result Int64ThdAttentionIndices::isApplicable(const ThdAttentionIndicesProblem& problem, const Constraints&) const {
    if (!problem.getInt64Prefix()) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "THD layout precision does not match the primitive");
    }
    return Result{};
}

std::uint64_t Int64ThdAttentionIndices::getRequiredWorkspaceBytes() const noexcept { return 0; }

void Int64ThdAttentionIndices::configure(const ThdAttentionIndicesProblem& problem) { args_.emplace(problem); }

void Int64ThdAttentionIndices::executeImpl(const Resources& resources) {
    launchInt64ThdAttentionIndices(*args_, resources.getStream());
}

}  // namespace ftrain
