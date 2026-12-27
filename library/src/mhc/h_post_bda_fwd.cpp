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
#include "flash_train/mhc/h_post_bda_fwd.hpp"
#include "flash_train/mhc/h_post_bda_fwd/bf16_h_post_bda_fwd.hpp"
#include "flash_train/mhc/h_post_bda_fwd/fp16_h_post_bda_fwd.hpp"
#include "flash_train/mhc/h_post_bda_fwd/fp32_h_post_bda_fwd.hpp"
#include "flash_train/mhc/h_post_bda_fwd/generic_h_post_bda_fwd.hpp"

namespace {

// The H-post BDA forward's name: at the head of its messages.
constexpr const char* kMHCHPostBdaFwd = "MHCHPostBdaFwd";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kMHCHPostBdaFwd, name);
        }
        bytes *= dim;
    }
}

// Whether two Tensors have the same shape.
bool sameShape(const FTrainTensor& a, const FTrainTensor& b) {
    if (a.num_dims != b.num_dims) { return false; }
    for (std::uint32_t index = 0; index < a.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        if (a.dims[index] != b.dims[index]) { return false; }
    }
    return true;
}

}  // namespace

namespace ftrain {
namespace mhc {

HPostBdaFwdProblem::HPostBdaFwdProblem(const FTrainMHCHPostBdaFwdArgs& args, const Device& device,
                                       const Restrictions& restrictions)
    : h_res_(args.h_res), residual_(args.residual), h_post_(args.h_post), x_(args.x), bias_(args.bias),
      output_(args.output), device_(device), restrictions_(restrictions) {
    const FTrainTensor* const tensors[6] = {&h_res_, &residual_, &h_post_, &x_, bias_, &output_};
    const char* const names[6]           = {"h_res", "residual", "h_post", "x", "bias", "output"};
    for (std::size_t index = 0; index < 6; ++index) {
        if (tensors[index] == nullptr) { continue; }
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kMHCHPostBdaFwd,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kMHCHPostBdaFwd,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    if (bias_ != nullptr) {
        FTRAIN_REQUIRE((*bias_).data_type == FTRAIN_DATA_TYPE_FP32,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: bias must be FP32, got %s",
                       kMHCHPostBdaFwd,
                       (*bias_));
    }

    FTRAIN_REQUIRE(h_res_.num_dims == 4,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: h_res must be (S,B,N,N), got %s",
                   kMHCHPostBdaFwd,
                   h_res_);
    FTRAIN_REQUIRE(residual_.num_dims == 4,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: residual must be (S,B,N,C), got %s",
                   kMHCHPostBdaFwd,
                   residual_);
    FTRAIN_REQUIRE(h_post_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: h_post must be (S,B,N), got %s",
                   kMHCHPostBdaFwd,
                   h_post_);
    FTRAIN_REQUIRE(
        x_.num_dims == 3, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: x must be (S,B,C), got %s", kMHCHPostBdaFwd, x_);
    FTRAIN_REQUIRE(bias_ == nullptr || (*bias_).num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: bias must be (C), got %s",
                   kMHCHPostBdaFwd,
                   (*bias_));
    FTRAIN_REQUIRE(output_.num_dims == 4,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: output must be (S,B,N,C), got %s",
                   kMHCHPostBdaFwd,
                   output_);
    FTRAIN_REQUIRE(static_cast<int64_t>(h_res_.dims[2]) == static_cast<int64_t>(h_res_.dims[3]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of h_res must equal dimension 3 of h_res, got %s and %s",
                   kMHCHPostBdaFwd,
                   h_res_,
                   h_res_);
    FTRAIN_REQUIRE(static_cast<int64_t>(residual_.dims[2]) == static_cast<int64_t>(h_res_.dims[2]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of residual must equal dimension 2 of h_res, got %s and %s",
                   kMHCHPostBdaFwd,
                   residual_,
                   h_res_);
    FTRAIN_REQUIRE(sameShape(output_, residual_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: output must have residual's shape, got %s and %s",
                   kMHCHPostBdaFwd,
                   output_,
                   residual_);
    FTRAIN_REQUIRE(static_cast<int64_t>(h_post_.dims[0]) == static_cast<int64_t>(residual_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of h_post must equal dimension 0 of residual, got %s and %s",
                   kMHCHPostBdaFwd,
                   h_post_,
                   residual_);
    FTRAIN_REQUIRE(static_cast<int64_t>(h_post_.dims[1]) == static_cast<int64_t>(residual_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of h_post must equal dimension 1 of residual, got %s and %s",
                   kMHCHPostBdaFwd,
                   h_post_,
                   residual_);
    FTRAIN_REQUIRE(static_cast<int64_t>(h_post_.dims[2]) == static_cast<int64_t>(residual_.dims[2]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of h_post must equal dimension 2 of residual, got %s and %s",
                   kMHCHPostBdaFwd,
                   h_post_,
                   residual_);
    FTRAIN_REQUIRE(static_cast<int64_t>(x_.dims[0]) == static_cast<int64_t>(residual_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of x must equal dimension 0 of residual, got %s and %s",
                   kMHCHPostBdaFwd,
                   x_,
                   residual_);
    FTRAIN_REQUIRE(static_cast<int64_t>(x_.dims[1]) == static_cast<int64_t>(residual_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of x must equal dimension 1 of residual, got %s and %s",
                   kMHCHPostBdaFwd,
                   x_,
                   residual_);
    FTRAIN_REQUIRE(static_cast<int64_t>(x_.dims[2]) == static_cast<int64_t>(residual_.dims[3]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of x must equal dimension 3 of residual, got %s and %s",
                   kMHCHPostBdaFwd,
                   x_,
                   residual_);
    FTRAIN_REQUIRE(bias_ == nullptr || (bias_ == nullptr ? 0 : static_cast<int64_t>(bias_->dims[0])) ==
                                           static_cast<int64_t>(residual_.dims[3]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of bias must equal dimension 3 of residual, got %s and %s",
                   kMHCHPostBdaFwd,
                   (*bias_),
                   residual_);
}

bool HPostBdaFwdProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    for (const FTrainTensor* tensor : {&h_res_, &residual_, &h_post_, &x_, bias_, &output_}) {
        if (tensor == nullptr) { continue; }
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
FTrainDataType computeType(const HPostBdaFwdProblem& problem) {
    const FTrainDataType first = problem.getResidualDataType();
    if (first == problem.getXDataType() && first == problem.getOutputDataType() &&
        (first == FTRAIN_DATA_TYPE_BF16 || first == FTRAIN_DATA_TYPE_FP16)) {
        return first;
    }
    return FTRAIN_DATA_TYPE_FP32;
}

// The Meta of an implementation of the H-post BDA forward: the entry points a Plan takes it through.
struct HPostBdaFwdPrimMeta final {
    bool (*isApplicable)(const HPostBdaFwdProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const HPostBdaFwdProblem& problem);
};

// The Meta of TImpl, an implementation of the H-post BDA forward: it has a static isApplicable(const
// HPostBdaFwdProblem&) and a constructor from const HPostBdaFwdProblem&.
template<typename TImpl>
HPostBdaFwdPrimMeta makeHPostBdaFwdPrimMeta() {
    return HPostBdaFwdPrimMeta{[](const HPostBdaFwdProblem& problem) { return TImpl::isApplicable(problem); },
                               [](const HPostBdaFwdProblem& problem) -> std::unique_ptr<Primitive> {
                                   return std::make_unique<TImpl>(problem);
                               }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerHPostBdaFwdPrim(std::map<std::string, HPostBdaFwdPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeHPostBdaFwdPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "MHCHPostBdaFwd: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the H-post BDA forward, in develop's registration order.
std::map<std::string, HPostBdaFwdPrimMeta> registerAllPrims() {
    std::map<std::string, HPostBdaFwdPrimMeta> result;
    registerHPostBdaFwdPrim<Bf16HPostBdaFwd>(result);
    registerHPostBdaFwdPrim<Bf16HPostBdaFwdGeneric>(result);
    registerHPostBdaFwdPrim<Bf16HPostBdaFwdVectorized>(result);
    registerHPostBdaFwdPrim<Fp32HPostBdaFwd>(result);
    registerHPostBdaFwdPrim<Fp32HPostBdaFwdGeneric>(result);
    registerHPostBdaFwdPrim<Fp32HPostBdaFwdVectorized>(result);
    registerHPostBdaFwdPrim<Fp16HPostBdaFwd>(result);
    registerHPostBdaFwdPrim<Fp16HPostBdaFwdGeneric>(result);
    registerHPostBdaFwdPrim<Fp16HPostBdaFwdVectorized>(result);
    return result;
}

// Every registered implementation of the H-post BDA forward by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, HPostBdaFwdPrimMeta> all_prims = registerAllPrims();

// develop's HPostBdaFwdRegistrationOrderFinder::findCandidates: the registered names of the call's dtype chain, its
// preferred implementation first.
std::vector<std::string> findCandidates(const HPostBdaFwdProblem& problem) {
    const char* base = nullptr;
    switch (computeType(problem)) {
        case FTRAIN_DATA_TYPE_BF16: base = "Bf16HPostBdaFwd"; break;
        case FTRAIN_DATA_TYPE_FP16: base = "Fp16HPostBdaFwd"; break;
        case FTRAIN_DATA_TYPE_FP32: base = "Fp32HPostBdaFwd"; break;
        default: return {};
    }
    const auto batch           = problem.getBatchStride();
    const auto channels        = problem.getChannels();
    const bool vector_friendly = batch >= 511 || (batch >= 480 && channels >= 1020) || (batch >= 255 && batch <= 256) ||
                                 (batch >= 191 && batch <= 192 && channels >= 768 && channels % 256 >= 240);
    const bool vector_channels = problem.hasVectorChannels() || (vector_friendly && problem.hasVectorChannels(true) &&
                                                                 (problem.getDevice().arch == "gfx938"));
    const auto preferred       = (vector_channels && (problem.getStreams() == 2 || problem.getStreams() == 4 ||
                                                problem.getStreams() == 8 || problem.getStreams() == 16))
                                     ? std::string("Vectorized")
                                     : std::string("");
    std::vector<std::string> candidates{std::string(base) + preferred};
    for (const char* suffix : {"", "Vectorized"}) {
        if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
    }
    if (problem.getStreams() != 2 && problem.getStreams() != 4 && problem.getStreams() != 8 &&
        problem.getStreams() != 16) {
        candidates.insert(candidates.begin(), std::string(base) + "Generic");
    } else {
        candidates.emplace_back(std::string(base) + "Generic");
    }
    return candidates;
}

void findHandSelectedPrims(std::vector<const char*>& names, const HPostBdaFwdProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const HPostBdaFwdProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace mhc
}  // namespace ftrain

FTrainMHCHPostBdaFwdPlanStruct::FTrainMHCHPostBdaFwdPlanStruct(const FTrainMHCHPostBdaFwdArgs& args) {
    const ftrain::mhc::HPostBdaFwdProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::mhc::GenericHPostBdaFwd::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "MHCHPostBdaFwd: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::mhc::GenericHPostBdaFwd::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::mhc::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::mhc::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::mhc::GenericHPostBdaFwd>(problem));
    for (const char* name : names) {
        const auto found = ftrain::mhc::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::mhc::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "MHCHPostBdaFwd: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
