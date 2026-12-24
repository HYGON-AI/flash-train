// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "flash_train/common.hpp"
#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/restrict.hpp"
#include "flash_train/dsa/indexer_fwd.hpp"
#include "flash_train/dsa/indexer_fwd/generic_indexer_fwd.hpp"

namespace ftrain {
namespace dsa {

// The Meta of an implementation of the Indexer forward: the entry points a Plan takes it through.
struct IndexerFwdPrimMeta final {
    bool (*isApplicable)(const IndexerFwdProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const IndexerFwdProblem& problem);
};

// The Meta of TImpl, an implementation of the Indexer forward: it has a static isApplicable(const
// IndexerFwdProblem&) and a constructor from const IndexerFwdProblem&.
template<typename TImpl>
IndexerFwdPrimMeta makeIndexerFwdPrimMeta() {
    return IndexerFwdPrimMeta{[](const IndexerFwdProblem& problem) { return TImpl::isApplicable(problem); },
                              [](const IndexerFwdProblem& problem) -> std::unique_ptr<Primitive> {
                                  return std::make_unique<TImpl>(problem);
                              }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerIndexerFwdPrim(std::map<std::string, IndexerFwdPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeIndexerFwdPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "DSAIndexerFwd: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the Indexer forward.
std::map<std::string, IndexerFwdPrimMeta> registerAllPrims() {
    std::map<std::string, IndexerFwdPrimMeta> result;
    return result;
}

}  // namespace

// Every registered implementation of the Indexer forward by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, IndexerFwdPrimMeta> all_prims = registerAllPrims();

}  // namespace dsa
}  // namespace ftrain

FTrainDSAIndexerFwdPlanStruct::FTrainDSAIndexerFwdPlanStruct(const FTrainDSAIndexerFwdArgs& args) {
    const ftrain::dsa::IndexerFwdProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::dsa::GenericIndexerFwd::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "DSAIndexerFwd: generic implementation %s does not support problem, tell develop to update generic "
                   "implementation",
                   ftrain::dsa::GenericIndexerFwd::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) {
        ftrain::dsa::findHandSelectedPrims(names, problem);
        if (names.empty()) { ftrain::dsa::findAnyPrims(names, problem); }
    }
    if (names.empty()) { ftrain::dsa::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::dsa::GenericIndexerFwd>(problem));
    for (const char* name : names) {
        const auto found = ftrain::dsa::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::dsa::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "DSAIndexerFwd: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
