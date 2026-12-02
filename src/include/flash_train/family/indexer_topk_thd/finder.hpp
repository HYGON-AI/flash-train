// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_FAMILY_INDEXER_TOPK_THD_FINDER_HPP_
#define FTRAIN_FAMILY_INDEXER_TOPK_THD_FINDER_HPP_

#include <algorithm>
#include <string>
#include <vector>

#include "flash_train/family/indexer_topk_thd/problem.hpp"
#include "flash_train/constraints.hpp"

namespace ftrain {

// Rank fixed primitives; isApplicable checks shape and device support.
// The historical Finder name remains stable for environment controls.
struct IndexerTopKThdRegistrationOrderFinder final {
    static const char* getName() { return "IndexerTopKThdRegistrationOrder"; }
    static std::vector<std::string> findCandidates(const IndexerTopKThdProblem& problem, const Constraints& constraints) {
        const char* base = "IndexerTopKThd";
        if (problem.getNumColumns() > 16384) return {"IndexerTopKThdStreaming"};
        const auto preferred =
            ((problem.getNumColumns() > 1024 || (problem.getNumColumns() == 1024 && problem.getTopK() <= 512)))
                ? std::string("WideRadix")
                : std::string("");
        std::vector<std::string> candidates{std::string(base) + preferred};
        for (const char* suffix : {"", "WideRadix"}) {
            if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
        }
        // Preserve the established algorithm order, resolving its former internal schedule here.
        const auto algorithms = candidates;
        candidates.clear();
        const auto append = [&](const std::string& name) {
            if (std::find(candidates.begin(), candidates.end(), name) == candidates.end()) candidates.push_back(name);
        };
        const auto columns = problem.getNumColumns();
        const auto resolve = [&](std::string name) {
            if (name == base) {
                int size = 4;
                while (size < columns && size < 1024) size <<= 1;
                if (size != 1024) name += "Size" + std::to_string(size);
            } else if (name == std::string(base) + "WideRadix") {
                const int capacity = columns <= 2048 ? 8 : columns <= 4096 ? 16 : columns <= 8192 ? 32 : 64;
                if (capacity != 8) name += "Capacity" + std::to_string(capacity);
            }
            return name;
        };
        const bool ordered_rows = problem.supportsOrderedRows() && columns > 4 &&
            indexer_topk_thd::supportsDevice(constraints.getDeviceId());
        const bool prefer_streaming = problem.usesStableOrderedSelection() && problem.getNumRows() > 256 &&
            (problem.getTopK() <= 512 || !indexer_topk_thd::isDeviceArch(constraints.getDeviceId(), {"gfx938"}));
        const bool short_radix = columns == 4096 && problem.getTopK() == 512 &&
                                 problem.getNumRows() >= 512 && problem.getNumRows() <= 4096 &&
                                 !indexer_topk_thd::isDeviceArch(constraints.getDeviceId(), {"gfx938"});
        if (ordered_rows && (!prefer_streaming || short_radix))
            append("IndexerTopKThdOrderedRows");
        if (problem.usesStableOrderedSelection() && indexer_topk_thd::supportsDevice(constraints.getDeviceId()))
            append("IndexerTopKThdStable");
        for (const auto& algorithm : algorithms) append(resolve(algorithm));
        append(base);
        for (const char* suffix : {"Size4", "Size8", "Size16", "Size32", "Size64", "Size128", "Size256", "Size512",
                                   "WideRadix", "WideRadixCapacity16", "WideRadixCapacity32", "WideRadixCapacity64"})
            append(std::string(base) + suffix);
        append("IndexerTopKThdOrderedRows");

        return candidates;
    }
};

}  // namespace ftrain

#endif
