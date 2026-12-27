// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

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
#include "flash_train/mhc/h_aggregate_fwd.hpp"
#include "flash_train/mhc/h_aggregate_fwd/fp32_h_aggregate_fwd.hpp"
#include "flash_train/mhc/h_aggregate_fwd/mixed_fp32_h_aggregate_fwd.hpp"
#include "flash_train/mhc/h_aggregate_fwd/generic_h_aggregate_fwd.hpp"

namespace {

// The H-aggregate forward's name: at the head of its messages.
constexpr const char* kMHCHAggregateFwd = "MHCHAggregateFwd";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(
                FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kMHCHAggregateFwd, name);
        }
        bytes *= dim;
    }
}

}  // namespace

namespace ftrain {
namespace mhc {

HAggregateFwdProblem::HAggregateFwdProblem(const FTrainMHCHAggregateFwdArgs& args, const Device& device,
                                           const Restrictions& restrictions)
    : x_(args.x), h_pre_(args.h_pre), aggregated_(args.aggregated), device_(device), restrictions_(restrictions) {
    const FTrainTensor* const tensors[3] = {&x_, &h_pre_, &aggregated_};
    const char* const names[3]           = {"x", "h_pre", "aggregated"};
    for (std::size_t index = 0; index < 3; ++index) {
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kMHCHAggregateFwd,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kMHCHAggregateFwd,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    FTRAIN_REQUIRE(
        x_.num_dims == 4, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: x must be (S,B,N,C), got %s", kMHCHAggregateFwd, x_);
    FTRAIN_REQUIRE(h_pre_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: h_pre must be (S,B,N), got %s",
                   kMHCHAggregateFwd,
                   h_pre_);
    FTRAIN_REQUIRE(aggregated_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: aggregated must be (S,B,C), got %s",
                   kMHCHAggregateFwd,
                   aggregated_);
    FTRAIN_REQUIRE(static_cast<int64_t>(h_pre_.dims[0]) == static_cast<int64_t>(x_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of h_pre must equal dimension 0 of x, got %s and %s",
                   kMHCHAggregateFwd,
                   h_pre_,
                   x_);
    FTRAIN_REQUIRE(static_cast<int64_t>(h_pre_.dims[1]) == static_cast<int64_t>(x_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of h_pre must equal dimension 1 of x, got %s and %s",
                   kMHCHAggregateFwd,
                   h_pre_,
                   x_);
    FTRAIN_REQUIRE(static_cast<int64_t>(h_pre_.dims[2]) == static_cast<int64_t>(x_.dims[2]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of h_pre must equal dimension 2 of x, got %s and %s",
                   kMHCHAggregateFwd,
                   h_pre_,
                   x_);
    FTRAIN_REQUIRE(static_cast<int64_t>(aggregated_.dims[0]) == static_cast<int64_t>(x_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of aggregated must equal dimension 0 of x, got %s and %s",
                   kMHCHAggregateFwd,
                   aggregated_,
                   x_);
    FTRAIN_REQUIRE(static_cast<int64_t>(aggregated_.dims[1]) == static_cast<int64_t>(x_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of aggregated must equal dimension 1 of x, got %s and %s",
                   kMHCHAggregateFwd,
                   aggregated_,
                   x_);
    FTRAIN_REQUIRE(static_cast<int64_t>(aggregated_.dims[2]) == static_cast<int64_t>(x_.dims[3]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of aggregated must equal dimension 3 of x, got %s and %s",
                   kMHCHAggregateFwd,
                   aggregated_,
                   x_);
}

bool HAggregateFwdProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    for (const FTrainTensor* tensor : {&x_, &h_pre_, &aggregated_}) {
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

// develop's torch layer always passed this compute type, whatever the operands' dtypes.
FTrainDataType computeType(const HAggregateFwdProblem&) { return FTRAIN_DATA_TYPE_FP32; }

// The Meta of an implementation of the H-aggregate forward: the entry points a Plan takes it through.
struct HAggregateFwdPrimMeta final {
    bool (*isApplicable)(const HAggregateFwdProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const HAggregateFwdProblem& problem);
};

// The Meta of TImpl, an implementation of the H-aggregate forward: it has a static isApplicable(const
// HAggregateFwdProblem&) and a constructor from const HAggregateFwdProblem&.
template<typename TImpl>
HAggregateFwdPrimMeta makeHAggregateFwdPrimMeta() {
    return HAggregateFwdPrimMeta{[](const HAggregateFwdProblem& problem) { return TImpl::isApplicable(problem); },
                                 [](const HAggregateFwdProblem& problem) -> std::unique_ptr<Primitive> {
                                     return std::make_unique<TImpl>(problem);
                                 }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerHAggregateFwdPrim(std::map<std::string, HAggregateFwdPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeHAggregateFwdPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "MHCHAggregateFwd: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the H-aggregate forward, in develop's registration order.
std::map<std::string, HAggregateFwdPrimMeta> registerAllPrims() {
    std::map<std::string, HAggregateFwdPrimMeta> result;
    registerHAggregateFwdPrim<MixedFp32HAggregateFwd>(result);
    registerHAggregateFwdPrim<MixedFp32HAggregateFwdVectorized>(result);
    registerHAggregateFwdPrim<Fp32HAggregateFwd>(result);
    registerHAggregateFwdPrim<Fp32HAggregateFwdVectorized>(result);
    return result;
}

// Every registered implementation of the H-aggregate forward by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, HAggregateFwdPrimMeta> all_prims = registerAllPrims();

// develop's HAggregateFwdRegistrationOrderFinder::findCandidates: the registered names of the call's dtype chain, its
// preferred implementation first.
std::vector<std::string> findCandidates(const HAggregateFwdProblem& problem) {
    const char* base = nullptr;
    switch (computeType(problem)) {
        case FTRAIN_DATA_TYPE_FP32:
            base = (problem.getXDataType() != FTRAIN_DATA_TYPE_FP32) ? "MixedFp32HAggregateFwd" : "Fp32HAggregateFwd";
            break;
        default: return {};
    }
    const auto preferred = problem.hasVectorChannels() ? std::string("Vectorized") : std::string("");
    std::vector<std::string> candidates{std::string(base) + preferred};
    for (const char* suffix : {"", "Vectorized"}) {
        if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
    }
    return candidates;
}

void findHandSelectedPrims(std::vector<const char*>& names, const HAggregateFwdProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const HAggregateFwdProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace mhc
}  // namespace ftrain

FTrainMHCHAggregateFwdPlanStruct::FTrainMHCHAggregateFwdPlanStruct(const FTrainMHCHAggregateFwdArgs& args) {
    const ftrain::mhc::HAggregateFwdProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::mhc::GenericHAggregateFwd::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "MHCHAggregateFwd: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::mhc::GenericHAggregateFwd::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::mhc::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::mhc::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::mhc::GenericHAggregateFwd>(problem));
    for (const char* name : names) {
        const auto found = ftrain::mhc::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::mhc::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "MHCHAggregateFwd: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
