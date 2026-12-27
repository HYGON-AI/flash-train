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
#include "flash_train/dsa/dense_attn_score.hpp"
#include "flash_train/dsa/dense_attn_score/bf16_dense_attn_score.hpp"
#include "flash_train/dsa/dense_attn_score/fp16_dense_attn_score.hpp"
#include "flash_train/dsa/dense_attn_score/fp32_dense_attn_score.hpp"
#include "flash_train/dsa/dense_attn_score/mixed_fp32_dense_attn_score.hpp"
#include "flash_train/dsa/dense_attn_score/generic_dense_attn_score.hpp"

namespace {

// The dense attention score's name: at the head of its messages.
constexpr const char* kDSADenseAttnScore = "DSADenseAttnScore";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(
                FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kDSADenseAttnScore, name);
        }
        bytes *= dim;
    }
}

}  // namespace

namespace ftrain {
namespace dsa {

DenseAttnScoreProblem::DenseAttnScoreProblem(const FTrainDSADenseAttnScoreArgs& args, const Device& device,
                                             const Restrictions& restrictions)
    : q_(args.q), k_(args.k), lse_(args.lse), out_(args.out), denom_(args.denom), ratio_(args.ratio),
      softmax_scale_(args.softmax_scale), device_(device), restrictions_(restrictions) {
    const FTrainTensor* const tensors[5] = {&q_, &k_, &lse_, &out_, &denom_};
    const char* const names[5]           = {"q", "k", "lse", "out", "denom"};
    for (std::size_t index = 0; index < 5; ++index) {
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kDSADenseAttnScore,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kDSADenseAttnScore,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    FTRAIN_REQUIRE(lse_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: lse must be FP32, got %s",
                   kDSADenseAttnScore,
                   lse_);
    FTRAIN_REQUIRE(out_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: out must be FP32, got %s",
                   kDSADenseAttnScore,
                   out_);
    FTRAIN_REQUIRE(denom_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: denom must be FP32, got %s",
                   kDSADenseAttnScore,
                   denom_);

    FTRAIN_REQUIRE(ratio_ > 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: ratio must be positive, got %lld",
                   kDSADenseAttnScore,
                   static_cast<long long>(ratio_));
    FTRAIN_REQUIRE(
        q_.num_dims == 4, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: q must be (B,Sq,Hq,D), got %s", kDSADenseAttnScore, q_);
    FTRAIN_REQUIRE(
        k_.num_dims == 4, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: k must be (B,Sk,1,D), got %s", kDSADenseAttnScore, k_);
    FTRAIN_REQUIRE(lse_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: lse must be (B,Sq,Hq), got %s",
                   kDSADenseAttnScore,
                   lse_);
    FTRAIN_REQUIRE(out_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: out must be (B,Sq,Sk), got %s",
                   kDSADenseAttnScore,
                   out_);
    FTRAIN_REQUIRE(denom_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: denom must be (B,Sq), got %s",
                   kDSADenseAttnScore,
                   denom_);
    FTRAIN_REQUIRE(static_cast<int64_t>(k_.dims[0]) == static_cast<int64_t>(q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of k must equal dimension 0 of q, got %s and %s",
                   kDSADenseAttnScore,
                   k_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(k_.dims[3]) == static_cast<int64_t>(q_.dims[3]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 3 of k must equal dimension 3 of q, got %s and %s",
                   kDSADenseAttnScore,
                   k_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(lse_.dims[0]) == static_cast<int64_t>(q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of lse must equal dimension 0 of q, got %s and %s",
                   kDSADenseAttnScore,
                   lse_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(lse_.dims[1]) == static_cast<int64_t>(q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of lse must equal dimension 1 of q, got %s and %s",
                   kDSADenseAttnScore,
                   lse_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(lse_.dims[2]) == static_cast<int64_t>(q_.dims[2]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of lse must equal dimension 2 of q, got %s and %s",
                   kDSADenseAttnScore,
                   lse_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(out_.dims[0]) == static_cast<int64_t>(q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of out must equal dimension 0 of q, got %s and %s",
                   kDSADenseAttnScore,
                   out_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(out_.dims[1]) == static_cast<int64_t>(q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of out must equal dimension 1 of q, got %s and %s",
                   kDSADenseAttnScore,
                   out_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(out_.dims[2]) == static_cast<int64_t>(k_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of out must equal dimension 1 of k, got %s and %s",
                   kDSADenseAttnScore,
                   out_,
                   k_);
    FTRAIN_REQUIRE(static_cast<int64_t>(denom_.dims[0]) == static_cast<int64_t>(q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of denom must equal dimension 0 of q, got %s and %s",
                   kDSADenseAttnScore,
                   denom_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(denom_.dims[1]) == static_cast<int64_t>(q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of denom must equal dimension 1 of q, got %s and %s",
                   kDSADenseAttnScore,
                   denom_,
                   q_);

    FTRAIN_REQUIRE(k_.dims[2] == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: k must have a single KV head, got %s",
                   kDSADenseAttnScore,
                   k_);

    FTRAIN_REQUIRE(std::isfinite(softmax_scale_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: softmax_scale must be finite, got %g",
                   kDSADenseAttnScore,
                   static_cast<double>(softmax_scale_));
}

bool DenseAttnScoreProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    if (ratio_ > limit) { return false; }
    for (const FTrainTensor* tensor : {&q_, &k_, &lse_, &out_, &denom_}) {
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
FTrainDataType computeType(const DenseAttnScoreProblem& problem) {
    const FTrainDataType first = problem.getQueryDataType();
    if (first == problem.getKeyDataType() && (first == FTRAIN_DATA_TYPE_BF16 || first == FTRAIN_DATA_TYPE_FP16)) {
        return first;
    }
    return FTRAIN_DATA_TYPE_FP32;
}

// The Meta of an implementation of the dense attention score: the entry points a Plan takes it through.
struct DenseAttnScorePrimMeta final {
    bool (*isApplicable)(const DenseAttnScoreProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const DenseAttnScoreProblem& problem);
};

// The Meta of TImpl, an implementation of the dense attention score: it has a static isApplicable(const
// DenseAttnScoreProblem&) and a constructor from const DenseAttnScoreProblem&.
template<typename TImpl>
DenseAttnScorePrimMeta makeDenseAttnScorePrimMeta() {
    return DenseAttnScorePrimMeta{[](const DenseAttnScoreProblem& problem) { return TImpl::isApplicable(problem); },
                                  [](const DenseAttnScoreProblem& problem) -> std::unique_ptr<Primitive> {
                                      return std::make_unique<TImpl>(problem);
                                  }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerDenseAttnScorePrim(std::map<std::string, DenseAttnScorePrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeDenseAttnScorePrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "DSADenseAttnScore: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the dense attention score, in develop's registration order.
std::map<std::string, DenseAttnScorePrimMeta> registerAllPrims() {
    std::map<std::string, DenseAttnScorePrimMeta> result;
    registerDenseAttnScorePrim<Bf16DenseAttnScoreRingTeacher>(result);
    registerDenseAttnScorePrim<Bf16DenseAttnScorePadding>(result);
    registerDenseAttnScorePrim<Bf16DenseAttnScoreRingTeacherBpermute>(result);
    registerDenseAttnScorePrim<Bf16DenseAttnScore>(result);
    registerDenseAttnScorePrim<Bf16DenseAttnScoreLargeD>(result);
    registerDenseAttnScorePrim<Bf16DenseAttnScoreHoisted>(result);
    registerDenseAttnScorePrim<Fp32DenseAttnScore>(result);
    registerDenseAttnScorePrim<Fp16DenseAttnScore>(result);
    registerDenseAttnScorePrim<MixedFp32DenseAttnScore>(result);
    return result;
}

// Every registered implementation of the dense attention score by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, DenseAttnScorePrimMeta> all_prims = registerAllPrims();

// develop's DenseAttnScoreRegistrationOrderFinder::findCandidates: the registered names of the call's dtype chain, its
// preferred implementation first.
std::vector<std::string> findCandidates(const DenseAttnScoreProblem& problem) {
    const char* base = nullptr;
    switch (computeType(problem)) {
        case FTRAIN_DATA_TYPE_BF16: base = "Bf16DenseAttnScore"; break;
        case FTRAIN_DATA_TYPE_FP16: base = "Fp16DenseAttnScore"; break;
        case FTRAIN_DATA_TYPE_FP32:
            base = (problem.getQueryDataType() != problem.getKeyDataType()) ? "MixedFp32DenseAttnScore"
                                                                            : "Fp32DenseAttnScore";
            break;
        default: return {};
    }
    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return {base}; }
    auto preferred =
        ((problem.getHeadDim() == 512 || problem.getHeadDim() == 576) &&
         (problem.getQueryHeads() == 16 || problem.getQueryHeads() == 32 || problem.getQueryHeads() == 64 ||
          problem.getQueryHeads() == 128))
            ? std::string("RingTeacher")
            : ([&] {
                  if (problem.getQueryHeads() > 64 || problem.getHeadDim() > 128) { return std::string("LargeD"); }
                  if (problem.getQueryHeads() <= 64 && problem.getQueryHeads() % 16 == 0 &&
                      (problem.getHeadDim() == 64 || problem.getHeadDim() == 128) && problem.getKeyLength() >= 128) {
                      return std::string("Hoisted");
                  }
                  return std::string("");
              }());
    // gfx936/gfx938 measurements favor bpermute for H64/D512, including
    // tail tiles. Primitive applicability retains the device support gate.
    if (problem.getQueryHeads() == 64 && problem.getHeadDim() == 512) { preferred = "RingTeacherBpermute"; }
    if (problem.getQueryHeads() == 64 && problem.getHeadDim() == 576 && problem.getRatio() == 1 &&
        problem.getQueryLength() >= 2048 && problem.getKeyLength() >= 2048) {
        const bool measured_ring_shape = problem.getQueryLength() == 4096 && problem.getKeyLength() == 4096;
        // The classifier revalidates the upper heads and falls back to
        // the full computation when the padded representation is absent.
        preferred = measured_ring_shape && problem.getDevice().arch != "gfx938" ? "RingTeacher" : "Padding";
    }
    std::vector<std::string> candidates{std::string(base) + preferred};
    for (const char* suffix : {"Padding", "RingTeacherBpermute", "RingTeacher", "", "LargeD", "Hoisted"}) {
        if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
    }
    return candidates;
}

void findHandSelectedPrims(std::vector<const char*>& names, const DenseAttnScoreProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const DenseAttnScoreProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace dsa
}  // namespace ftrain

FTrainDSADenseAttnScorePlanStruct::FTrainDSADenseAttnScorePlanStruct(const FTrainDSADenseAttnScoreArgs& args) {
    const ftrain::dsa::DenseAttnScoreProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::dsa::GenericDenseAttnScore::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "DSADenseAttnScore: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::dsa::GenericDenseAttnScore::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::dsa::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::dsa::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::dsa::GenericDenseAttnScore>(problem));
    for (const char* name : names) {
        const auto found = ftrain::dsa::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::dsa::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "DSADenseAttnScore: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
