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
#include "flash_train/gdn/gdn_backward.hpp"
#include "flash_train/gdn/gdn_backward/generic_gdn_backward.hpp"
#include "flash_train/gdn/chunk_backward.hpp"
#include "flash_train/gdn/chunk_backward_gfx938.hpp"

namespace ftrain {
namespace gdn {

// The Meta of an implementation of the GDN backward: the entry points a Plan takes it through.
struct GdnBackwardPrimMeta final {
    bool (*isApplicable)(const GdnBackwardProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const GdnBackwardProblem& problem);
};

// The Meta of TImpl, an implementation of the GDN backward: it has a static isApplicable(const
// GdnBackwardProblem&) and a constructor from const GdnBackwardProblem&.
template<typename TImpl>
GdnBackwardPrimMeta makeGdnBackwardPrimMeta() {
    return GdnBackwardPrimMeta{[](const GdnBackwardProblem& problem) { return TImpl::isApplicable(problem); },
                               [](const GdnBackwardProblem& problem) -> std::unique_ptr<Primitive> {
                                   return std::make_unique<TImpl>(problem);
                               }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerGdnBackwardPrim(std::map<std::string, GdnBackwardPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeGdnBackwardPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "GDNBackward: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the GDN backward, in develop's registration order.
std::map<std::string, GdnBackwardPrimMeta> registerAllPrims() {
    std::map<std::string, GdnBackwardPrimMeta> result;
    registerGdnBackwardPrim<GdnChunkBackwardBf16>(result);
    registerGdnBackwardPrim<GdnChunkBackwardBf16Gfx938>(result);
    return result;
}

// Every registered implementation of the GDN backward by name, in name order, registered as the program
// starts; the generic one is not registered.
const std::map<std::string, GdnBackwardPrimMeta> all_prims = registerAllPrims();

void findHandSelectedPrims(std::vector<const char*>& names, const GdnBackwardProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : GdnRegistrationOrderFinder<Kind::kGdnBackward>::findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const GdnBackwardProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace gdn
}  // namespace ftrain

FTrainGDNGdnBackwardPlanStruct::FTrainGDNGdnBackwardPlanStruct(const FTrainGDNGdnBackwardArgs& args) {
    const ftrain::gdn::GdnBackwardProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::gdn::GenericGdnBackward::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "GDNBackward: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::gdn::GenericGdnBackward::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::gdn::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::gdn::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::gdn::GenericGdnBackward>(problem));
    for (const char* name : names) {
        const auto found = ftrain::gdn::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::gdn::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "GDNBackward: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
