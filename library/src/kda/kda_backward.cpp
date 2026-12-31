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
#include "flash_train/kda/kda_backward.hpp"
#include "flash_train/kda/kda_backward/generic_kda_backward.hpp"
#include "flash_train/kda/g2_kda.hpp"

namespace ftrain {
namespace kda {

// The Meta of an implementation of the KDA backward: the entry points a Plan takes it through.
struct KdaBackwardPrimMeta final {
    bool (*isApplicable)(const KdaBackwardProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const KdaBackwardProblem& problem);
};

// The Meta of TImpl, an implementation of the KDA backward: it has a static isApplicable(const
// KdaBackwardProblem&) and a constructor from const KdaBackwardProblem&.
template<typename TImpl>
KdaBackwardPrimMeta makeKdaBackwardPrimMeta() {
    return KdaBackwardPrimMeta{[](const KdaBackwardProblem& problem) { return TImpl::isApplicable(problem); },
                               [](const KdaBackwardProblem& problem) -> std::unique_ptr<Primitive> {
                                   return std::make_unique<TImpl>(problem);
                               }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerKdaBackwardPrim(std::map<std::string, KdaBackwardPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeKdaBackwardPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "KDABackward: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the KDA backward, by name.
std::map<std::string, KdaBackwardPrimMeta> registerAllPrims() {
    std::map<std::string, KdaBackwardPrimMeta> result;
    registerKdaBackwardPrim<G2KdaBackward>(result);
    return result;
}

// Every registered implementation of the KDA backward by name, in name order, registered as the program
// starts; the generic one is not registered.
const std::map<std::string, KdaBackwardPrimMeta> all_prims = registerAllPrims();

std::vector<std::string> findCandidates(const KdaBackwardProblem&) { return {G2KdaBackward::name()}; }

void findHandSelectedPrims(std::vector<const char*>& names, const KdaBackwardProblem& problem) {
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const KdaBackwardProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace kda
}  // namespace ftrain

FTrainKDAKdaBackwardPlanStruct::FTrainKDAKdaBackwardPlanStruct(const FTrainKDAKdaBackwardArgs& args) {
    const ftrain::kda::KdaBackwardProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::kda::GenericKdaBackward::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "KDABackward: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::kda::GenericKdaBackward::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::kda::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::kda::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::kda::GenericKdaBackward>(problem));
    for (const char* name : names) {
        const auto found = ftrain::kda::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::kda::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "KDABackward: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
