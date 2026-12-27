#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "flash_train/common.hpp"
#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/restrict.hpp"
#include "flash_train/gdn/finder.hpp"
#include "flash_train/gdn/gdn2_backward.hpp"
#include "flash_train/gdn/gdn2_backward/generic_gdn2_backward.hpp"
#include "flash_train/gdn2/chunk_backward.hpp"
#include "flash_train/gdn2/chunk_backward_gfx938.hpp"

namespace ftrain {
namespace gdn {

// The Meta of an implementation of the GDN2 backward: the entry points a Plan takes it through.
struct Gdn2BackwardPrimMeta final {
    bool (*isApplicable)(const Gdn2BackwardProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const Gdn2BackwardProblem& problem);
};

// The Meta of TImpl, an implementation of the GDN2 backward: it has a static isApplicable(const
// Gdn2BackwardProblem&) and a constructor from const Gdn2BackwardProblem&.
template<typename TImpl>
Gdn2BackwardPrimMeta makeGdn2BackwardPrimMeta() {
    return Gdn2BackwardPrimMeta{[](const Gdn2BackwardProblem& problem) { return TImpl::isApplicable(problem); },
                                [](const Gdn2BackwardProblem& problem) -> std::unique_ptr<Primitive> {
                                    return std::make_unique<TImpl>(problem);
                                }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerGdn2BackwardPrim(std::map<std::string, Gdn2BackwardPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeGdn2BackwardPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "GDN2Backward: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the GDN2 backward, in develop's registration order.
std::map<std::string, Gdn2BackwardPrimMeta> registerAllPrims() {
    std::map<std::string, Gdn2BackwardPrimMeta> result;
    registerGdn2BackwardPrim<gdn2::Gdn2ChunkBackwardBf16>(result);
    registerGdn2BackwardPrim<gdn2::Gdn2ChunkBackwardBf16Gfx938>(result);
    return result;
}

// Every registered implementation of the GDN2 backward by name, in name order, registered as the program
// starts; the generic one is not registered.
const std::map<std::string, Gdn2BackwardPrimMeta> all_prims = registerAllPrims();

void findHandSelectedPrims(std::vector<const char*>& names, const Gdn2BackwardProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : GdnRegistrationOrderFinder<Kind::kGdn2Backward>::findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const Gdn2BackwardProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace gdn
}  // namespace ftrain

FTrainGDNGdn2BackwardPlanStruct::FTrainGDNGdn2BackwardPlanStruct(const FTrainGDNGdn2BackwardArgs& args) {
    const ftrain::gdn::Gdn2BackwardProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::gdn::GenericGdn2Backward::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "GDN2Backward: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::gdn::GenericGdn2Backward::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::gdn::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::gdn::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::gdn::GenericGdn2Backward>(problem));
    for (const char* name : names) {
        const auto found = ftrain::gdn::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::gdn::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "GDN2Backward: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
