// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_KDA_FINDER_HPP_
#define FTRAIN_KDA_FINDER_HPP_

#include <string>
#include <vector>

#include "flash_train/kda/problem.hpp"

namespace ftrain {
namespace kda {

// develop's KdaRegistrationOrderFinder: the KDA families' selection policy, no preference beyond the
// registration order, so a call has no candidates and takes every applicable implementation in name order.
struct KdaRegistrationOrderFinder final {
    static const char* getName() { return "KdaRegistrationOrder"; }

    static std::vector<std::string> findCandidates(const KdaForwardProblem&) { return {}; }
    static std::vector<std::string> findCandidates(const KdaBackwardProblem&) { return {}; }
};

}  // namespace kda
}  // namespace ftrain

#endif
