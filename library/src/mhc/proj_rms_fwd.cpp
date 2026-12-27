// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "flash_train/common.hpp"
#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/restrict.hpp"
#include "flash_train/mhc/proj_rms_fwd.hpp"
#include "flash_train/mhc/proj_rms_fwd/bf16_proj_rms_fwd.hpp"
#include "flash_train/mhc/proj_rms_fwd/fp16_proj_rms_fwd.hpp"
#include "flash_train/mhc/proj_rms_fwd/fp32_proj_rms_fwd.hpp"
#include "flash_train/mhc/proj_rms_fwd/mixed_fp32_proj_rms_fwd.hpp"
#include "flash_train/mhc/proj_rms_fwd/generic_proj_rms_fwd.hpp"

namespace {

// The projection RMS forward's name: at the head of its messages.
constexpr const char* kMHCProjRmsFwd = "MHCProjRmsFwd";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kMHCProjRmsFwd, name);
        }
        bytes *= dim;
    }
}

}  // namespace

namespace ftrain {
namespace mhc {

ProjRmsFwdProblem::ProjRmsFwdProblem(const FTrainMHCProjRmsFwdArgs& args, const Device& device,
                                     const Restrictions& restrictions)
    : x_(args.x), weight_(args.weight), proj_(args.proj), r_(args.r), eps_(args.eps), device_(device),
      restrictions_(restrictions) {
    const FTrainTensor* const tensors[4] = {&x_, &weight_, &proj_, &r_};
    const char* const names[4]           = {"x", "weight", "proj", "r"};
    for (std::size_t index = 0; index < 4; ++index) {
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kMHCProjRmsFwd,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kMHCProjRmsFwd,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    FTRAIN_REQUIRE(x_.num_dims == 2, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: x must be (M,K), got %s", kMHCProjRmsFwd, x_);
    FTRAIN_REQUIRE(weight_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: weight must be (N,K), got %s",
                   kMHCProjRmsFwd,
                   weight_);
    FTRAIN_REQUIRE(
        proj_.num_dims == 2, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: proj must be (M,N), got %s", kMHCProjRmsFwd, proj_);
    FTRAIN_REQUIRE(r_.num_dims == 2, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: r must be (M,1), got %s", kMHCProjRmsFwd, r_);
    FTRAIN_REQUIRE(static_cast<int64_t>(weight_.dims[1]) == static_cast<int64_t>(x_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of weight must equal dimension 1 of x, got %s and %s",
                   kMHCProjRmsFwd,
                   weight_,
                   x_);
    FTRAIN_REQUIRE(static_cast<int64_t>(proj_.dims[0]) == static_cast<int64_t>(x_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of proj must equal dimension 0 of x, got %s and %s",
                   kMHCProjRmsFwd,
                   proj_,
                   x_);
    FTRAIN_REQUIRE(static_cast<int64_t>(proj_.dims[1]) == static_cast<int64_t>(weight_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of proj must equal dimension 0 of weight, got %s and %s",
                   kMHCProjRmsFwd,
                   proj_,
                   weight_);
    FTRAIN_REQUIRE(static_cast<int64_t>(r_.dims[0]) == static_cast<int64_t>(x_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of r must equal dimension 0 of x, got %s and %s",
                   kMHCProjRmsFwd,
                   r_,
                   x_);
    FTRAIN_REQUIRE(static_cast<int64_t>(r_.dims[1]) == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of r must be 1, got %s",
                   kMHCProjRmsFwd,
                   r_);
    FTRAIN_REQUIRE(static_cast<uint64_t>(x_.dims[1]) != 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: the RMS reduction depth must be positive",
                   kMHCProjRmsFwd);
    FTRAIN_REQUIRE(eps_ > 0.0F && std::isfinite(eps_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: eps must be finite and positive, got %g",
                   kMHCProjRmsFwd,
                   static_cast<double>(eps_));
}

bool ProjRmsFwdProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    for (const FTrainTensor* tensor : {&x_, &weight_, &proj_, &r_}) {
        std::uint64_t count = 1;
        for (std::uint32_t index = 0; index < tensor->num_dims; ++index) {
            const std::uint32_t dim = tensor->dims[index];
            if (dim > static_cast<std::uint32_t>(limit)) { return false; }
            if (dim != 0 && count > static_cast<std::uint64_t>(limit) / dim) { return false; }
            count *= dim;
        }
    }
    return true;
}

// The compute type develop's torch layer derived from the tensors' dtypes: uniform BF16 or FP16 storage is its
// own type, and all FP32 storage, or any mix, computes in FP32.
FTrainDataType computeType(const ProjRmsFwdProblem& problem) {
    const FTrainDataType first = problem.getXDataType();
    if (first == problem.getWeightDataType() && first == problem.getProjDataType() && first == problem.getRDataType() &&
        (first == FTRAIN_DATA_TYPE_BF16 || first == FTRAIN_DATA_TYPE_FP16)) {
        return first;
    }
    return FTRAIN_DATA_TYPE_FP32;
}

// The Meta of an implementation of the projection RMS forward: the entry points a Plan takes it through.
struct ProjRmsFwdPrimMeta final {
    bool (*isApplicable)(const ProjRmsFwdProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const ProjRmsFwdProblem& problem);
};

// The Meta of TImpl, an implementation of the projection RMS forward: it has a static isApplicable(const
// ProjRmsFwdProblem&) and a constructor from const ProjRmsFwdProblem&.
template<typename TImpl>
ProjRmsFwdPrimMeta makeProjRmsFwdPrimMeta() {
    return ProjRmsFwdPrimMeta{[](const ProjRmsFwdProblem& problem) { return TImpl::isApplicable(problem); },
                              [](const ProjRmsFwdProblem& problem) -> std::unique_ptr<Primitive> {
                                  return std::make_unique<TImpl>(problem);
                              }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerProjRmsFwdPrim(std::map<std::string, ProjRmsFwdPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeProjRmsFwdPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "MHCProjRmsFwd: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the projection RMS forward, in develop's registration order.
std::map<std::string, ProjRmsFwdPrimMeta> registerAllPrims() {
    std::map<std::string, ProjRmsFwdPrimMeta> result;
    registerProjRmsFwdPrim<Bf16ProjRmsFwd>(result);
    registerProjRmsFwdPrim<Bf16ProjRmsFwdSplit2>(result);
    registerProjRmsFwdPrim<Bf16ProjRmsFwdSplit4>(result);
    registerProjRmsFwdPrim<Bf16ProjRmsFwdSplit8>(result);
    registerProjRmsFwdPrim<Fp32ProjRmsFwd>(result);
    registerProjRmsFwdPrim<Fp32ProjRmsFwdSplit2>(result);
    registerProjRmsFwdPrim<Fp32ProjRmsFwdSplit4>(result);
    registerProjRmsFwdPrim<Fp32ProjRmsFwdSplit8>(result);
    registerProjRmsFwdPrim<Fp16ProjRmsFwd>(result);
    registerProjRmsFwdPrim<Fp16ProjRmsFwdSplit2>(result);
    registerProjRmsFwdPrim<Fp16ProjRmsFwdSplit4>(result);
    registerProjRmsFwdPrim<Fp16ProjRmsFwdSplit8>(result);
    registerProjRmsFwdPrim<MixedFp32ProjRmsFwd>(result);
    registerProjRmsFwdPrim<MixedFp32ProjRmsFwdSplit2>(result);
    registerProjRmsFwdPrim<MixedFp32ProjRmsFwdSplit4>(result);
    registerProjRmsFwdPrim<MixedFp32ProjRmsFwdSplit8>(result);
    return result;
}

// Every registered implementation of the projection RMS forward by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, ProjRmsFwdPrimMeta> all_prims = registerAllPrims();

// develop's ProjRmsFwdRegistrationOrderFinder::findCandidates: the registered names of the call's dtype chain, its
// preferred implementation first.
std::vector<std::string> findCandidates(const ProjRmsFwdProblem& problem) {
    const char* base = nullptr;
    switch (computeType(problem)) {
        case FTRAIN_DATA_TYPE_BF16: base = "Bf16ProjRmsFwd"; break;
        case FTRAIN_DATA_TYPE_FP16: base = "Fp16ProjRmsFwd"; break;
        case FTRAIN_DATA_TYPE_FP32:
            base = (problem.getXDataType() != problem.getWeightDataType()) ? "MixedFp32ProjRmsFwd" : "Fp32ProjRmsFwd";
            break;
        default: return {};
    }
    const auto preferred = [&] {
        const auto m = problem.getRows(), n = problem.getOutputs(), k = problem.getReduction();
        const auto tiles    = (n + 15) / 16;
        const auto fragment = problem.getFragmentColumns();
        if (problem.requiresMaskedLoads() && k >= 4096 && (problem.getDevice().arch == "gfx938")) {
            const auto grid_tiles = ((m + 63) / 64) * tiles;
            if (grid_tiles <= 8) return std::string("MaskedSplit16");
            if (grid_tiles <= 16) return std::string("MaskedSplit8");
            if (grid_tiles <= 24 && (fragment == 8 || (grid_tiles <= 18 && k >= 12288)))
                return std::string("MaskedSplit16");
            if (grid_tiles <= 18 && k >= 8192) return std::string("MaskedSplit8");
            if (grid_tiles <= 32 || grid_tiles == 64) return std::string("MaskedSplit4");
            if (grid_tiles <= 56 && fragment == 8) return std::string("MaskedSplit16");
            if (grid_tiles <= 72) return std::string("MaskedSplit8");
            return std::string("");
        }
        if ((m + 63) / 64 >= 128 && k >= 4096 && tiles == 2) return std::string("");
        if (computeType(problem) != FTRAIN_DATA_TYPE_FP32 && m >= 4096 && n > 16 && n <= 32 && k >= 16384 &&
            k <= 28672 && k % 128 == 0 && (problem.getDevice().arch == "gfx938"))
            return std::string("");
        // gfx936 paired measurements: split-K also helps bandwidth-limited grids.
        if (n >= 16 && n <= 32 && k >= 16384 && k % 128 == 0) {
            if (computeType(problem) == FTRAIN_DATA_TYPE_FP32 && m <= 32768) { return std::string("Split8"); }
            if (m <= 4096) return std::string("Split8");
            if (m <= 8192) return std::string("Split4");
            if (m <= 16384) return k >= 24576 ? std::string("Split4") : std::string("Split2");
        }
        int split = 1;
        if (((m + 63) / 64) * tiles * 4 < 64 && k >= 4096) {
            for (int s : {8, 4, 2}) {
                if (k % s == 0 && (k / s) % fragment == 0) {
                    split = s;
                    break;
                }
            }
        }
        switch (split) {
            case 8: return std::string("Split8");
            case 4: return std::string("Split4");
            case 2: return std::string("Split2");
            default: return std::string("");
        }
    }();
    std::vector<std::string> candidates{std::string(base) + preferred};
    for (const char* suffix : {"", "Split2", "Split4", "Split8", "MaskedSplit4", "MaskedSplit8", "MaskedSplit16"}) {
        if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
    }
    return candidates;
}

void findHandSelectedPrims(std::vector<const char*>& names, const ProjRmsFwdProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const ProjRmsFwdProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace mhc
}  // namespace ftrain

FTrainMHCProjRmsFwdPlanStruct::FTrainMHCProjRmsFwdPlanStruct(const FTrainMHCProjRmsFwdArgs& args) {
    const ftrain::mhc::ProjRmsFwdProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::mhc::GenericProjRmsFwd::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "MHCProjRmsFwd: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::mhc::GenericProjRmsFwd::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::mhc::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::mhc::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::mhc::GenericProjRmsFwd>(problem));
    for (const char* name : names) {
        const auto found = ftrain::mhc::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::mhc::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "MHCProjRmsFwd: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
