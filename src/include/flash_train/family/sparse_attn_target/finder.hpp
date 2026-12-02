// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_FAMILY_SPARSE_ATTN_TARGET_FINDER_HPP_
#define FTRAIN_FAMILY_SPARSE_ATTN_TARGET_FINDER_HPP_

#include <string>
#include <vector>

#include "flash_train/family/sparse_attn_target/problem.hpp"
#include "flash_train/constraints.hpp"

namespace ftrain {

// Rank fixed primitives within the input precision chain; isApplicable checks shape and device support.
// The historical Finder name remains stable for environment controls.
struct SparseAttnTargetRegistrationOrderFinder final {
    static const char* getName() { return "SparseAttnTargetRegistrationOrder"; }
    static std::vector<std::string> findCandidates(const SparseAttnTargetProblem& problem, const Constraints& constraints) {
        const char* base = nullptr;
        switch (problem.getComputeType()) {
            case FTRAIN_NUMERIC_TYPE_BF16: base = "Bf16SparseAttnTarget"; break;
            case FTRAIN_NUMERIC_TYPE_FP16: base = "Fp16SparseAttnTarget"; break;
            case FTRAIN_NUMERIC_TYPE_FP32:
                base = (problem.getQNumericType() != problem.getKNumericType()) ? "MixedFp32SparseAttnTarget"
                                                                                : "Fp32SparseAttnTarget";
                break;
            default: return {};
        }
        if (problem.getComputeType() != FTRAIN_NUMERIC_TYPE_BF16) { return {base}; }
        const std::string preferred = preferredBf16Suffix(problem, constraints);
        std::vector<std::string> candidates{std::string(base) + preferred};
        for (const char* suffix : {"", "GlobalQ", "Target512", "Target576", "NativeSmallHeads",
                                   "Target512Ring5", "Target512Padded", "Target512Ring4"}) {
            if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
        }
        return candidates;
    }

  private:
    static const char* preferredBf16Suffix(const SparseAttnTargetProblem& problem, const Constraints& constraints) {
        const auto width = problem.getHeadDim();
        const auto heads = problem.getQueryHeads();
        const auto topk = problem.getSelectionWidth();
        if (width == 512 && (heads == 64 || heads == 128) &&
            (topk == 512 || topk == 1024 || topk == 1152) && problem.getBatch() == 1 &&
            problem.getQueryLength() >= 1024 && problem.getKeyLength() <= 2147483647ULL / (2 * 512)) {
            return "Target512";
        }
        if (problem.hasFixedTarget576Geometry()) return "Target576";
        // The native CTAs pay a launch/latency penalty on very small grids.
        if (problem.hasNativeSmallHeadsGeometry() &&
            ((problem.getQueryLength() >= 4096 && problem.getKeyLength() >= 4096) ||
             (problem.getQueryLength() >= 64 && sparse_attn_target::isDeviceArch(constraints.getDeviceId(), {"gfx936", "gfx938"})))) {
            return "NativeSmallHeads";
        }
        if (problem.hasNativePadded512Geometry() && sparse_attn_target::isDeviceArch(constraints.getDeviceId(), {"gfx936", "gfx938"})) {
            return "Target512Padded";
        }
        if (problem.getQueryLength() >= 64 && problem.hasNativeTarget576Geometry() &&
            sparse_attn_target::isDeviceArch(constraints.getDeviceId(), {"gfx936", "gfx938"})) {
            return "Target576";
        }
        if (width == 64 || width == 128 || width == 256 || width == 448 || width == 512 || width == 576) {
            return "GlobalQ";
        }
        return "";
    }
};

}  // namespace ftrain

#endif
