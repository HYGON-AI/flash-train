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
#include "flash_train/gdn/gdn_forward.hpp"
#include "flash_train/gdn/gdn_forward/generic_gdn_forward.hpp"
#include "flash_train/gdn/four_forward.hpp"
#include "flash_train/gdn/fused_forward.hpp"
#include "flash_train/gdn/fused_forward_gfx938.hpp"

namespace ftrain {
namespace gdn {

// The Meta of an implementation of the GDN forward: the entry points a Plan takes it through.
struct GdnForwardPrimMeta final {
    bool (*isApplicable)(const GdnForwardProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const GdnForwardProblem& problem);
};

// The Meta of TImpl, an implementation of the GDN forward: it has a static isApplicable(const
// GdnForwardProblem&) and a constructor from const GdnForwardProblem&.
template<typename TImpl>
GdnForwardPrimMeta makeGdnForwardPrimMeta() {
    return GdnForwardPrimMeta{[](const GdnForwardProblem& problem) { return TImpl::isApplicable(problem); },
                              [](const GdnForwardProblem& problem) -> std::unique_ptr<Primitive> {
                                  return std::make_unique<TImpl>(problem);
                              }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerGdnForwardPrim(std::map<std::string, GdnForwardPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeGdnForwardPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "GDNForward: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the GDN forward, in develop's registration order.
std::map<std::string, GdnForwardPrimMeta> registerAllPrims() {
    std::map<std::string, GdnForwardPrimMeta> result;
    registerGdnForwardPrim<GdnFourForwardBf16>(result);
    registerGdnForwardPrim<GdnFusedForwardBf16>(result);
    registerGdnForwardPrim<GdnFusedForwardFp32>(result);
    registerGdnForwardPrim<GdnFusedForwardBf16Gfx938>(result);
    registerGdnForwardPrim<GdnFusedForwardFp32Gfx938>(result);
    return result;
}

// Every registered implementation of the GDN forward by name, in name order, registered as the program
// starts; the generic one is not registered.
const std::map<std::string, GdnForwardPrimMeta> all_prims = registerAllPrims();

void findHandSelectedPrims(std::vector<const char*>& names, const GdnForwardProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : GdnRegistrationOrderFinder<Kind::kGdnForward>::findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const GdnForwardProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace gdn
}  // namespace ftrain

FTrainGDNGdnForwardPlanStruct::FTrainGDNGdnForwardPlanStruct(const FTrainGDNGdnForwardArgs& args) {
    const ftrain::gdn::GdnForwardProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::gdn::GenericGdnForward::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "GDNForward: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::gdn::GenericGdnForward::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::gdn::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::gdn::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::gdn::GenericGdnForward>(problem));
    for (const char* name : names) {
        const auto found = ftrain::gdn::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::gdn::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "GDNForward: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
