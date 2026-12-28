// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/thd_attention_indices/int64_thd_attention_indices.hpp"

namespace ftrain {
namespace dsa {

bool Int64ThdAttentionIndices::isApplicable(const ThdAttentionIndicesProblem& problem) {
    if (!problem.getInt64Prefix()) { return false; }
    return true;
}

std::uint64_t Int64ThdAttentionIndices::getRequiredWorkspaceBytes() const noexcept { return 0; }

Int64ThdAttentionIndices::Int64ThdAttentionIndices(const ThdAttentionIndicesProblem& problem) {
    args_.emplace(problem);
}

void Int64ThdAttentionIndices::execute(void*, uint64_t, hipStream_t stream) const {
    launchInt64ThdAttentionIndices(*args_, stream);
}

}  // namespace dsa
}  // namespace ftrain
