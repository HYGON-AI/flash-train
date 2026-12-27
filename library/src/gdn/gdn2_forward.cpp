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
#include "flash_train/gdn/gdn2_forward.hpp"
#include "flash_train/gdn/gdn2_forward/generic_gdn2_forward.hpp"
#include "flash_train/gdn2/chunk_forward.hpp"
#include "flash_train/gdn2/chunk_forward_gfx938.hpp"

namespace ftrain {
namespace gdn {

// The Meta of an implementation of the GDN2 forward: the entry points a Plan takes it through.
struct Gdn2ForwardPrimMeta final {
    bool (*isApplicable)(const Gdn2ForwardProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const Gdn2ForwardProblem& problem);
};

// The Meta of TImpl, an implementation of the GDN2 forward: it has a static isApplicable(const
// Gdn2ForwardProblem&) and a constructor from const Gdn2ForwardProblem&.
template<typename TImpl>
Gdn2ForwardPrimMeta makeGdn2ForwardPrimMeta() {
    return Gdn2ForwardPrimMeta{[](const Gdn2ForwardProblem& problem) { return TImpl::isApplicable(problem); },
                               [](const Gdn2ForwardProblem& problem) -> std::unique_ptr<Primitive> {
                                   return std::make_unique<TImpl>(problem);
                               }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerGdn2ForwardPrim(std::map<std::string, Gdn2ForwardPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeGdn2ForwardPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "GDN2Forward: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the GDN2 forward, in develop's registration order.
std::map<std::string, Gdn2ForwardPrimMeta> registerAllPrims() {
    std::map<std::string, Gdn2ForwardPrimMeta> result;
    registerGdn2ForwardPrim<gdn2::Gdn2ChunkForwardBf16>(result);
    registerGdn2ForwardPrim<gdn2::Gdn2ChunkForwardBf16Gfx938>(result);
    return result;
}

// Every registered implementation of the GDN2 forward by name, in name order, registered as the program
// starts; the generic one is not registered.
const std::map<std::string, Gdn2ForwardPrimMeta> all_prims = registerAllPrims();

void findHandSelectedPrims(std::vector<const char*>& names, const Gdn2ForwardProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : GdnRegistrationOrderFinder<Kind::kGdn2Forward>::findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const Gdn2ForwardProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace gdn
}  // namespace ftrain

FTrainGDNGdn2ForwardPlanStruct::FTrainGDNGdn2ForwardPlanStruct(const FTrainGDNGdn2ForwardArgs& args) {
    const ftrain::gdn::Gdn2ForwardProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::gdn::GenericGdn2Forward::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "GDN2Forward: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::gdn::GenericGdn2Forward::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::gdn::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::gdn::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::gdn::GenericGdn2Forward>(problem));
    for (const char* name : names) {
        const auto found = ftrain::gdn::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::gdn::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "GDN2Forward: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
