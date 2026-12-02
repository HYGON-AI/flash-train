// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_FAMILY_THD_ATTENTION_INDICES_FINDER_HPP_
#define FTRAIN_FAMILY_THD_ATTENTION_INDICES_FINDER_HPP_

#include <string>
#include <vector>

#include "flash_train/constraints.hpp"
#include "flash_train/family/thd_attention_indices/problem.hpp"

namespace ftrain {

struct ThdAttentionIndicesRegistrationOrderFinder final {
    static const char* getName() { return "ThdAttentionIndicesRegistrationOrder"; }
    static std::vector<std::string> findCandidates(const ThdAttentionIndicesProblem& problem, const Constraints&) {
        return {problem.getInt64Prefix() ? "Int64ThdAttentionIndices" : "Int32ThdAttentionIndices"};
    }
};

}  // namespace ftrain

#endif
