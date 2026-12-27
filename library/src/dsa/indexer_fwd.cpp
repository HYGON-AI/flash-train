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
#include "flash_train/dsa/indexer_fwd.hpp"
#include "flash_train/dsa/indexer_fwd/bf16_indexer_fwd.hpp"
#include "flash_train/dsa/indexer_fwd/fp16_indexer_fwd.hpp"
#include "flash_train/dsa/indexer_fwd/fp32_indexer_fwd.hpp"
#include "flash_train/dsa/indexer_fwd/mixed_fp32_indexer_fwd.hpp"
#include "flash_train/dsa/indexer_fwd/generic_indexer_fwd.hpp"

namespace {

// The indexer forward's name: at the head of its messages.
constexpr const char* kDSAIndexerFwd = "DSAIndexerFwd";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kDSAIndexerFwd, name);
        }
        bytes *= dim;
    }
}

}  // namespace

namespace ftrain {
namespace dsa {

IndexerFwdProblem::IndexerFwdProblem(const FTrainDSAIndexerFwdArgs& args, const Device& device,
                                     const Restrictions& restrictions)
    : q_(args.q), k_(args.k), w_(args.w), scores_(args.scores), ratio_(args.ratio), sm_scale_(args.sm_scale),
      device_(device), restrictions_(restrictions) {
    const FTrainTensor* const tensors[4] = {&q_, &k_, &w_, &scores_};
    const char* const names[4]           = {"q", "k", "w", "scores"};
    for (std::size_t index = 0; index < 4; ++index) {
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kDSAIndexerFwd,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kDSAIndexerFwd,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    FTRAIN_REQUIRE(scores_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: scores must be FP32, got %s",
                   kDSAIndexerFwd,
                   scores_);

    FTRAIN_REQUIRE(ratio_ > 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: ratio must be positive, got %lld",
                   kDSAIndexerFwd,
                   static_cast<long long>(ratio_));
    FTRAIN_REQUIRE(
        q_.num_dims == 4, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: q must be (B,Sq,Hq,D), got %s", kDSAIndexerFwd, q_);
    FTRAIN_REQUIRE(
        k_.num_dims == 4, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: k must be (B,Sk,1,D), got %s", kDSAIndexerFwd, k_);
    FTRAIN_REQUIRE(
        w_.num_dims == 3, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: w must be (B,Sq,Hq), got %s", kDSAIndexerFwd, w_);
    FTRAIN_REQUIRE(scores_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: scores must be (B,Sq,Sk), got %s",
                   kDSAIndexerFwd,
                   scores_);
    FTRAIN_REQUIRE(k_.num_dims == 4 && k_.dims[2] == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: k must be (B,Sk,1,D), got %s",
                   kDSAIndexerFwd,
                   k_);
    FTRAIN_REQUIRE(static_cast<int64_t>(k_.dims[0]) == static_cast<int64_t>(q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of k must equal dimension 0 of q, got %s and %s",
                   kDSAIndexerFwd,
                   k_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(k_.dims[3]) == static_cast<int64_t>(q_.dims[3]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 3 of k must equal dimension 3 of q, got %s and %s",
                   kDSAIndexerFwd,
                   k_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(w_.dims[0]) == static_cast<int64_t>(q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of w must equal dimension 0 of q, got %s and %s",
                   kDSAIndexerFwd,
                   w_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(w_.dims[1]) == static_cast<int64_t>(q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of w must equal dimension 1 of q, got %s and %s",
                   kDSAIndexerFwd,
                   w_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(w_.dims[2]) == static_cast<int64_t>(q_.dims[2]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of w must equal dimension 2 of q, got %s and %s",
                   kDSAIndexerFwd,
                   w_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(scores_.dims[0]) == static_cast<int64_t>(q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of scores must equal dimension 0 of q, got %s and %s",
                   kDSAIndexerFwd,
                   scores_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(scores_.dims[1]) == static_cast<int64_t>(q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of scores must equal dimension 1 of q, got %s and %s",
                   kDSAIndexerFwd,
                   scores_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(scores_.dims[2]) == static_cast<int64_t>(k_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of scores must equal dimension 1 of k, got %s and %s",
                   kDSAIndexerFwd,
                   scores_,
                   k_);

    FTRAIN_REQUIRE(std::isfinite(sm_scale_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: sm_scale must be finite, got %g",
                   kDSAIndexerFwd,
                   static_cast<double>(sm_scale_));
}

bool IndexerFwdProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    if (ratio_ > limit) { return false; }
    for (const FTrainTensor* tensor : {&q_, &k_, &w_, &scores_}) {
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
FTrainDataType computeType(const IndexerFwdProblem& problem) {
    const FTrainDataType first = problem.getQueryDataType();
    if (first == problem.getKeyDataType() && first == problem.getWeightsDataType() &&
        (first == FTRAIN_DATA_TYPE_BF16 || first == FTRAIN_DATA_TYPE_FP16)) {
        return first;
    }
    return FTRAIN_DATA_TYPE_FP32;
}

// The Meta of an implementation of the indexer forward: the entry points a Plan takes it through.
struct IndexerFwdPrimMeta final {
    bool (*isApplicable)(const IndexerFwdProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const IndexerFwdProblem& problem);
};

// The Meta of TImpl, an implementation of the indexer forward: it has a static isApplicable(const
// IndexerFwdProblem&) and a constructor from const IndexerFwdProblem&.
template<typename TImpl>
IndexerFwdPrimMeta makeIndexerFwdPrimMeta() {
    return IndexerFwdPrimMeta{[](const IndexerFwdProblem& problem) { return TImpl::isApplicable(problem); },
                              [](const IndexerFwdProblem& problem) -> std::unique_ptr<Primitive> {
                                  return std::make_unique<TImpl>(problem);
                              }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerIndexerFwdPrim(std::map<std::string, IndexerFwdPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeIndexerFwdPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "DSAIndexerFwd: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the indexer forward, in develop's registration order.
std::map<std::string, IndexerFwdPrimMeta> registerAllPrims() {
    std::map<std::string, IndexerFwdPrimMeta> result;
    registerIndexerFwdPrim<Bf16IndexerFwdMultiQuery>(result);
    registerIndexerFwdPrim<Bf16IndexerFwdTransposed>(result);
    registerIndexerFwdPrim<Bf16IndexerFwd>(result);
    registerIndexerFwdPrim<Bf16IndexerFwdLargeD>(result);
    registerIndexerFwdPrim<Bf16IndexerFwdHoisted>(result);
    registerIndexerFwdPrim<Bf16IndexerFwdPrefetch>(result);
    registerIndexerFwdPrim<Bf16IndexerFwdScoreRing>(result);
    registerIndexerFwdPrim<Fp32IndexerFwd>(result);
    registerIndexerFwdPrim<Fp16IndexerFwd>(result);
    registerIndexerFwdPrim<MixedFp32IndexerFwd>(result);
    return result;
}

// Every registered implementation of the indexer forward by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, IndexerFwdPrimMeta> all_prims = registerAllPrims();

// develop's IndexerFwdRegistrationOrderFinder::findCandidates: the registered names of the call's dtype chain, its
// preferred implementation first.
std::vector<std::string> findCandidates(const IndexerFwdProblem& problem) {
    const char* base = nullptr;
    switch (computeType(problem)) {
        case FTRAIN_DATA_TYPE_BF16: base = "Bf16IndexerFwd"; break;
        case FTRAIN_DATA_TYPE_FP16: base = "Fp16IndexerFwd"; break;
        case FTRAIN_DATA_TYPE_FP32:
            base = (problem.getQueryDataType() != problem.getKeyDataType() ||
                    problem.getQueryDataType() != problem.getWeightsDataType())
                       ? "MixedFp32IndexerFwd"
                       : "Fp32IndexerFwd";
            break;
        default: return {};
    }
    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return {base}; }
    const auto preferred =
        (problem.getHeadDim() == 128 &&
         (problem.getQueryHeads() == 16 || problem.getQueryHeads() == 32 || problem.getQueryHeads() == 64))
            ? ((problem.getQueryHeads() == 32 || problem.getQueryHeads() == 64) && problem.getQueryLength() >= 512
                   ? std::string("Transposed")
                   : std::string("MultiQuery"))
            : ([&] {
                  if (problem.getQueryHeads() > 64 || problem.getHeadDim() > 128 ||
                      (problem.getQueryHeads() <= 4 && problem.getQueryLength() >= 4096)) {
                      return std::string("LargeD");
                  }
                  if (problem.getQueryHeads() <= 64 && problem.getQueryHeads() % 16 == 0 &&
                      (problem.getHeadDim() == 64 || problem.getHeadDim() == 128) && problem.getKeyLength() >= 256) {
                      return std::string("Prefetch");
                  }
                  return std::string("");
              }());
    std::vector<std::string> candidates{std::string(base) + preferred};
    // Hoisted remains selectable; gfx936 measurements favor Prefetch/MultiQuery/Transposed.
    for (const char* suffix : {"MultiQuery", "Transposed", "", "LargeD", "Hoisted", "Prefetch", "ScoreRing"}) {
        if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
    }
    return candidates;
}

void findHandSelectedPrims(std::vector<const char*>& names, const IndexerFwdProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const IndexerFwdProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace dsa
}  // namespace ftrain

FTrainDSAIndexerFwdPlanStruct::FTrainDSAIndexerFwdPlanStruct(const FTrainDSAIndexerFwdArgs& args) {
    const ftrain::dsa::IndexerFwdProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::dsa::GenericIndexerFwd::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "DSAIndexerFwd: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::dsa::GenericIndexerFwd::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::dsa::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::dsa::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::dsa::GenericIndexerFwd>(problem));
    for (const char* name : names) {
        const auto found = ftrain::dsa::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::dsa::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "DSAIndexerFwd: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
