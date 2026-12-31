// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "flash_train/common.hpp"
#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/restrict.hpp"
#include "flash_train/kda/kda_forward.hpp"
#include "flash_train/kda/kda_forward/generic_kda_forward.hpp"
#include "flash_train/kda/g2_kda.hpp"

namespace ftrain {
namespace kda {

// The Meta of an implementation of the KDA forward: the entry points a Plan takes it through.
struct KdaForwardPrimMeta final {
    bool (*isApplicable)(const KdaForwardProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const KdaForwardProblem& problem);
};

// The Meta of TImpl, an implementation of the KDA forward: it has a static isApplicable(const
// KdaForwardProblem&) and a constructor from const KdaForwardProblem&.
template<typename TImpl>
KdaForwardPrimMeta makeKdaForwardPrimMeta() {
    return KdaForwardPrimMeta{[](const KdaForwardProblem& problem) { return TImpl::isApplicable(problem); },
                              [](const KdaForwardProblem& problem) -> std::unique_ptr<Primitive> {
                                  return std::make_unique<TImpl>(problem);
                              }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerKdaForwardPrim(std::map<std::string, KdaForwardPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeKdaForwardPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "KDAForward: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the KDA forward, by name.
std::map<std::string, KdaForwardPrimMeta> registerAllPrims() {
    std::map<std::string, KdaForwardPrimMeta> result;
    registerKdaForwardPrim<G2KdaForward>(result);
    return result;
}

// Every registered implementation of the KDA forward by name, in name order, registered as the program
// starts; the generic one is not registered.
const std::map<std::string, KdaForwardPrimMeta> all_prims = registerAllPrims();

std::vector<std::string> findCandidates(const KdaForwardProblem&) { return {G2KdaForward::name()}; }

void findHandSelectedPrims(std::vector<const char*>& names, const KdaForwardProblem& problem) {
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const KdaForwardProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace kda
}  // namespace ftrain

FTrainKDAKdaForwardPlanStruct::FTrainKDAKdaForwardPlanStruct(const FTrainKDAKdaForwardArgs& args) {
    const ftrain::kda::KdaForwardProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::kda::GenericKdaForward::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "KDAForward: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::kda::GenericKdaForward::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::kda::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::kda::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::kda::GenericKdaForward>(problem));
    for (const char* name : names) {
        const auto found = ftrain::kda::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::kda::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "KDAForward: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
