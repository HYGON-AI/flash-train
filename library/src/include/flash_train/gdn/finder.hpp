// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_GDN_FINDER_HPP_
#define FTRAIN_GDN_FINDER_HPP_

#include <string>
#include <vector>

#include "flash_train/gdn/problem.hpp"

namespace ftrain {
namespace gdn {

// develop's GdnRegistrationOrderFinder: the candidates of a call, its preferred implementation first.
template<Kind K>
struct GdnRegistrationOrderFinder {
    static const char* getName() { return "GdnCandidateOrder"; }

    // Candidates for the gfx938 device sources (archive 05/13 ports). The gfx938 forward entry dispatches
    // its fused / four-kernel / padded routes itself, so one forward candidate covers every supported shape.
    static std::vector<std::string> findGfx938Candidates(const GdnProblem<K>& problem) {
        if constexpr (K == Kind::kGdnForward) {
            if (problem.getDataType(0) == FTRAIN_DATA_TYPE_BF16) { return {"GdnFusedForwardBf16Gfx938"}; }
            return {"GdnFusedForwardFp32Gfx938"};
        } else if constexpr (K == Kind::kGdnBackward) {
            return {"GdnChunkBackwardBf16Gfx938"};
        } else if constexpr (K == Kind::kGdn2Forward) {
            return {"Gdn2ChunkForwardBf16Gfx938"};
        } else {
            return {"Gdn2ChunkBackwardBf16Gfx938"};
        }
    }

    static std::vector<std::string> findCandidates(const GdnProblem<K>& problem) {
        if (problem.getDevice().arch == "gfx938") { return findGfx938Candidates(problem); }
        if constexpr (K == Kind::kGdnForward) {
            const bool four_kernel_shape =
                !problem.hasState(5) && !problem.hasState(7) && problem.getS() >= 512 && problem.getS() % 64 == 0 &&
                (problem.getK() == 64 || problem.getK() == 128) && (problem.getV() == 64 || problem.getV() == 128);
            if (problem.getDataType(0) == FTRAIN_DATA_TYPE_BF16) {
                if (four_kernel_shape) { return {"GdnFourForwardBf16", "GdnFusedForwardBf16"}; }
                return {"GdnFusedForwardBf16"};
            }
            return {"GdnFusedForwardFp32"};
        } else if constexpr (K == Kind::kGdnBackward) {
            return {"GdnChunkBackwardBf16"};
        } else if constexpr (K == Kind::kGdn2Forward) {
            return {"Gdn2ChunkForwardBf16"};
        } else {
            return {"Gdn2ChunkBackwardBf16"};
        }
    }
};

}  // namespace gdn
}  // namespace ftrain

#endif
