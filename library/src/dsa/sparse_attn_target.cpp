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
#include "flash_train/dsa/sparse_attn_target.hpp"
#include "flash_train/dsa/sparse_attn_target/bf16_sparse_attn_target.hpp"
#include "flash_train/dsa/sparse_attn_target/fp16_sparse_attn_target.hpp"
#include "flash_train/dsa/sparse_attn_target/fp32_sparse_attn_target.hpp"
#include "flash_train/dsa/sparse_attn_target/mixed_fp32_sparse_attn_target.hpp"
#include "flash_train/dsa/sparse_attn_target/generic_sparse_attn_target.hpp"

namespace {

// The sparse attention target's name: at the head of its messages.
constexpr const char* kDSASparseAttnTarget = "DSASparseAttnTarget";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(
                FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kDSASparseAttnTarget, name);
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
namespace dsa {

SparseAttnTargetProblem::SparseAttnTargetProblem(const FTrainDSASparseAttnTargetArgs& args, const Device& device,
                                                 const Restrictions& restrictions)
    : q_(args.q), k_(args.k), lse_(args.lse), topk_indices_(args.topk_indices), target_(args.target),
      softmax_scale_(args.softmax_scale), topk_indices_global_(args.topk_indices_global), device_(device),
      restrictions_(restrictions) {
    const FTrainTensor* const tensors[5] = {&q_, &k_, &lse_, &topk_indices_, &target_};
    const char* const names[5]           = {"q", "k", "lse", "topk_indices", "target"};
    for (std::size_t index = 0; index < 5; ++index) {
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kDSASparseAttnTarget,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kDSASparseAttnTarget,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    FTRAIN_REQUIRE(lse_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: lse must be FP32, got %s",
                   kDSASparseAttnTarget,
                   lse_);
    FTRAIN_REQUIRE(topk_indices_.data_type == FTRAIN_DATA_TYPE_INT32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: topk_indices must be INT32, got %s",
                   kDSASparseAttnTarget,
                   topk_indices_);
    FTRAIN_REQUIRE(target_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: target must be FP32, got %s",
                   kDSASparseAttnTarget,
                   target_);

    FTRAIN_REQUIRE(q_.num_dims == 4,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: q must be (B,Sq,Hq,D), got %s",
                   kDSASparseAttnTarget,
                   q_);
    FTRAIN_REQUIRE(
        k_.num_dims == 3, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: k must be (B,Sk,1,D), got %s", kDSASparseAttnTarget, k_);
    FTRAIN_REQUIRE(lse_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: lse must be (B,Sq,Hq), got %s",
                   kDSASparseAttnTarget,
                   lse_);
    FTRAIN_REQUIRE(topk_indices_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: topk_indices must be (B,Sq,topk), got %s",
                   kDSASparseAttnTarget,
                   topk_indices_);
    FTRAIN_REQUIRE(target_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: target must be (B,Sq,topk), got %s",
                   kDSASparseAttnTarget,
                   target_);
    FTRAIN_REQUIRE(static_cast<int64_t>(k_.dims[0]) == static_cast<int64_t>(q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of k must equal dimension 0 of q, got %s and %s",
                   kDSASparseAttnTarget,
                   k_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(k_.dims[2]) == static_cast<int64_t>(q_.dims[3]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of k must equal dimension 3 of q, got %s and %s",
                   kDSASparseAttnTarget,
                   k_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(lse_.dims[0]) == static_cast<int64_t>(q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of lse must equal dimension 0 of q, got %s and %s",
                   kDSASparseAttnTarget,
                   lse_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(lse_.dims[1]) == static_cast<int64_t>(q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of lse must equal dimension 1 of q, got %s and %s",
                   kDSASparseAttnTarget,
                   lse_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(lse_.dims[2]) == static_cast<int64_t>(q_.dims[2]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of lse must equal dimension 2 of q, got %s and %s",
                   kDSASparseAttnTarget,
                   lse_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(topk_indices_.dims[0]) == static_cast<int64_t>(q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of topk_indices must equal dimension 0 of q, got %s and %s",
                   kDSASparseAttnTarget,
                   topk_indices_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(topk_indices_.dims[1]) == static_cast<int64_t>(q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of topk_indices must equal dimension 1 of q, got %s and %s",
                   kDSASparseAttnTarget,
                   topk_indices_,
                   q_);
    FTRAIN_REQUIRE(sameShape(target_, topk_indices_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: target must have topk_indices's shape, got %s and %s",
                   kDSASparseAttnTarget,
                   target_,
                   topk_indices_);
    FTRAIN_REQUIRE(topk_indices_.dims[2] > 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of topk_indices must be positive, got %u",
                   kDSASparseAttnTarget,
                   topk_indices_.dims[2]);

    FTRAIN_REQUIRE(std::isfinite(softmax_scale_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: softmax_scale must be finite, got %g",
                   kDSASparseAttnTarget,
                   static_cast<double>(softmax_scale_));
}

bool SparseAttnTargetProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    for (const FTrainTensor* tensor : {&q_, &k_, &lse_, &topk_indices_, &target_}) {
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
FTrainDataType computeType(const SparseAttnTargetProblem& problem) {
    const FTrainDataType first = problem.getQueryDataType();
    if (first == problem.getKeyDataType() && (first == FTRAIN_DATA_TYPE_BF16 || first == FTRAIN_DATA_TYPE_FP16)) {
        return first;
    }
    return FTRAIN_DATA_TYPE_FP32;
}

// The Meta of an implementation of the sparse attention target: the entry points a Plan takes it through.
struct SparseAttnTargetPrimMeta final {
    bool (*isApplicable)(const SparseAttnTargetProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const SparseAttnTargetProblem& problem);
};

// The Meta of TImpl, an implementation of the sparse attention target: it has a static isApplicable(const
// SparseAttnTargetProblem&) and a constructor from const SparseAttnTargetProblem&.
template<typename TImpl>
SparseAttnTargetPrimMeta makeSparseAttnTargetPrimMeta() {
    return SparseAttnTargetPrimMeta{[](const SparseAttnTargetProblem& problem) { return TImpl::isApplicable(problem); },
                                    [](const SparseAttnTargetProblem& problem) -> std::unique_ptr<Primitive> {
                                        return std::make_unique<TImpl>(problem);
                                    }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerSparseAttnTargetPrim(std::map<std::string, SparseAttnTargetPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeSparseAttnTargetPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "DSASparseAttnTarget: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the sparse attention target, in develop's registration order.
std::map<std::string, SparseAttnTargetPrimMeta> registerAllPrims() {
    std::map<std::string, SparseAttnTargetPrimMeta> result;
    registerSparseAttnTargetPrim<Bf16SparseAttnTarget>(result);
    registerSparseAttnTargetPrim<Bf16SparseAttnTargetGlobalQ>(result);
    registerSparseAttnTargetPrim<Bf16SparseAttnTargetTarget512>(result);
    registerSparseAttnTargetPrim<Bf16SparseAttnTargetTarget576>(result);
    registerSparseAttnTargetPrim<Fp32SparseAttnTarget>(result);
    registerSparseAttnTargetPrim<Fp16SparseAttnTarget>(result);
    registerSparseAttnTargetPrim<MixedFp32SparseAttnTarget>(result);
    registerSparseAttnTargetPrim<Bf16SparseAttnTargetTarget512Ring5>(result);
    registerSparseAttnTargetPrim<Bf16SparseAttnTargetNativeSmallHeads>(result);
    registerSparseAttnTargetPrim<Bf16SparseAttnTargetTarget512Padded>(result);
    registerSparseAttnTargetPrim<Bf16SparseAttnTargetTarget512Ring4>(result);
    return result;
}

// Every registered implementation of the sparse attention target by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, SparseAttnTargetPrimMeta> all_prims = registerAllPrims();

// develop's SparseAttnTargetRegistrationOrderFinder::findCandidates: the registered names of the call's dtype chain,
// its preferred implementation first. The 1 helper of develop's finder struct stands before it, reading the device off
// the Problem.
const char* preferredBf16Suffix(const SparseAttnTargetProblem& problem) {
    const auto width = problem.getHeadDim();
    const auto heads = problem.getQueryHeads();
    const auto topk  = problem.getSelectionWidth();
    if (width == 512 && (heads == 64 || heads == 128) && (topk == 512 || topk == 1024 || topk == 1152) &&
        problem.getBatch() == 1 && problem.getQueryLength() >= 1024 &&
        problem.getKeyLength() <= 2147483647ULL / (2 * 512)) {
        return "Target512";
    }
    if (problem.hasFixedTarget576Geometry()) return "Target576";
    // The native CTAs pay a launch/latency penalty on very small grids.
    if (problem.hasNativeSmallHeadsGeometry() &&
        ((problem.getQueryLength() >= 4096 && problem.getKeyLength() >= 4096) ||
         (problem.getQueryLength() >= 64 &&
          (problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")))) {
        return "NativeSmallHeads";
    }
    if (problem.hasNativePadded512Geometry() &&
        (problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")) {
        return "Target512Padded";
    }
    if (problem.getQueryLength() >= 64 && problem.hasNativeTarget576Geometry() &&
        (problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")) {
        return "Target576";
    }
    if (width == 64 || width == 128 || width == 256 || width == 448 || width == 512 || width == 576) {
        return "GlobalQ";
    }
    return "";
}

std::vector<std::string> findCandidates(const SparseAttnTargetProblem& problem) {
    const char* base = nullptr;
    switch (computeType(problem)) {
        case FTRAIN_DATA_TYPE_BF16: base = "Bf16SparseAttnTarget"; break;
        case FTRAIN_DATA_TYPE_FP16: base = "Fp16SparseAttnTarget"; break;
        case FTRAIN_DATA_TYPE_FP32:
            base = (problem.getQueryDataType() != problem.getKeyDataType()) ? "MixedFp32SparseAttnTarget"
                                                                            : "Fp32SparseAttnTarget";
            break;
        default: return {};
    }
    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return {base}; }
    const std::string preferred = preferredBf16Suffix(problem);
    std::vector<std::string> candidates{std::string(base) + preferred};
    for (const char* suffix : {"",
                               "GlobalQ",
                               "Target512",
                               "Target576",
                               "NativeSmallHeads",
                               "Target512Ring5",
                               "Target512Padded",
                               "Target512Ring4"}) {
        if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
    }
    return candidates;
}

void findHandSelectedPrims(std::vector<const char*>& names, const SparseAttnTargetProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const SparseAttnTargetProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace dsa
}  // namespace ftrain

FTrainDSASparseAttnTargetPlanStruct::FTrainDSASparseAttnTargetPlanStruct(const FTrainDSASparseAttnTargetArgs& args) {
    const ftrain::dsa::SparseAttnTargetProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::dsa::GenericSparseAttnTarget::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "DSASparseAttnTarget: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::dsa::GenericSparseAttnTarget::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::dsa::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::dsa::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::dsa::GenericSparseAttnTarget>(problem));
    for (const char* name : names) {
        const auto found = ftrain::dsa::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::dsa::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "DSASparseAttnTarget: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
