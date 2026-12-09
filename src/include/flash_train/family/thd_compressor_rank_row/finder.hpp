// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_FAMILY_THD_COMPRESSOR_RANK_ROW_FINDER_HPP_
#define FTRAIN_FAMILY_THD_COMPRESSOR_RANK_ROW_FINDER_HPP_

#include <string>
#include <vector>

#include "flash_train/constraints.hpp"
#include "flash_train/family/thd_compressor_rank_row/problem.hpp"

namespace ftrain {

struct ThdCompressorRankRowRegistrationOrderFinder final {
    static const char* getName() { return "ThdCompressorRankRowRegistrationOrder"; }
    static std::vector<std::string> findCandidates(const ThdCompressorRankRowProblem&, const Constraints&) {
        return {"Int32ThdCompressorRankRow"};
    }
};

}  // namespace ftrain

#endif
