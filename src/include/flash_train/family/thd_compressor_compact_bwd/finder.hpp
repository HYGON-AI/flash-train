// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_FAMILY_THD_COMPRESSOR_COMPACT_BWD_FINDER_HPP_
#define FTRAIN_FAMILY_THD_COMPRESSOR_COMPACT_BWD_FINDER_HPP_

#include <string>
#include <vector>

#include "flash_train/constraints.hpp"
#include "flash_train/family/thd_compressor_compact_bwd/problem.hpp"

namespace ftrain {

struct ThdCompressorCompactBwdRegistrationOrderFinder final {
    static const char* getName() { return "ThdCompressorCompactBwdRegistrationOrder"; }
    static std::vector<std::string> findCandidates(const ThdCompressorCompactBwdProblem& problem, const Constraints&) {
        switch (problem.getNumericType()) {
            case FTRAIN_NUMERIC_TYPE_BF16: return {"Bf16ThdCompressorCompactBwd"};
            case FTRAIN_NUMERIC_TYPE_FP16: return {"Fp16ThdCompressorCompactBwd"};
            case FTRAIN_NUMERIC_TYPE_FP32: return {"Fp32ThdCompressorCompactBwd"};
            default: return {};
        }
    }
};

}  // namespace ftrain

#endif
