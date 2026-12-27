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
#include "flash_train/dsa/sparse_indexer_predict.hpp"
#include "flash_train/dsa/sparse_indexer_predict/bf16_sparse_indexer_predict.hpp"
#include "flash_train/dsa/sparse_indexer_predict/fp16_sparse_indexer_predict.hpp"
#include "flash_train/dsa/sparse_indexer_predict/fp32_sparse_indexer_predict.hpp"
#include "flash_train/dsa/sparse_indexer_predict/mixed_fp32_sparse_indexer_predict.hpp"
#include "flash_train/dsa/sparse_indexer_predict/generic_sparse_indexer_predict.hpp"

namespace {

// The sparse indexer predict's name: at the head of its messages.
constexpr const char* kDSASparseIndexerPredict = "DSASparseIndexerPredict";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(
                FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kDSASparseIndexerPredict, name);
        }
        bytes *= dim;
    }
}

}  // namespace

namespace ftrain {
namespace dsa {

SparseIndexerPredictProblem::SparseIndexerPredictProblem(const FTrainDSASparseIndexerPredictArgs& args,
                                                         const Device& device, const Restrictions& restrictions)
    : q_(args.q), k_(args.k), w_(args.w), topk_indices_(args.topk_indices), predict_(args.predict),
      sm_scale_(args.sm_scale), topk_indices_global_(args.topk_indices_global), device_(device),
      restrictions_(restrictions) {
    const FTrainTensor* const tensors[5] = {&q_, &k_, &w_, &topk_indices_, &predict_};
    const char* const names[5]           = {"q", "k", "w", "topk_indices", "predict"};
    for (std::size_t index = 0; index < 5; ++index) {
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kDSASparseIndexerPredict,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kDSASparseIndexerPredict,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    FTRAIN_REQUIRE(topk_indices_.data_type == FTRAIN_DATA_TYPE_INT32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: topk_indices must be INT32, got %s",
                   kDSASparseIndexerPredict,
                   topk_indices_);
    FTRAIN_REQUIRE(predict_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: predict must be FP32, got %s",
                   kDSASparseIndexerPredict,
                   predict_);

    FTRAIN_REQUIRE(q_.num_dims == 4,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: q must be (B,Sq,Hq,D), got %s",
                   kDSASparseIndexerPredict,
                   q_);
    FTRAIN_REQUIRE(k_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: k must be (B,Sk,1,D), got %s",
                   kDSASparseIndexerPredict,
                   k_);
    FTRAIN_REQUIRE(w_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: w must be (B,Sq,Hq), got %s",
                   kDSASparseIndexerPredict,
                   w_);
    FTRAIN_REQUIRE(topk_indices_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: topk_indices must be (B,Sq,topk), got %s",
                   kDSASparseIndexerPredict,
                   topk_indices_);
    FTRAIN_REQUIRE(predict_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: predict must be (B,Sq,topk), got %s",
                   kDSASparseIndexerPredict,
                   predict_);
    FTRAIN_REQUIRE(static_cast<int64_t>(k_.dims[0]) == static_cast<int64_t>(q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of k must equal dimension 0 of q, got %s and %s",
                   kDSASparseIndexerPredict,
                   k_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(k_.dims[2]) == static_cast<int64_t>(q_.dims[3]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of k must equal dimension 3 of q, got %s and %s",
                   kDSASparseIndexerPredict,
                   k_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(w_.dims[0]) == static_cast<int64_t>(q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of w must equal dimension 0 of q, got %s and %s",
                   kDSASparseIndexerPredict,
                   w_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(w_.dims[1]) == static_cast<int64_t>(q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of w must equal dimension 1 of q, got %s and %s",
                   kDSASparseIndexerPredict,
                   w_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(w_.dims[2]) == static_cast<int64_t>(q_.dims[2]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of w must equal dimension 2 of q, got %s and %s",
                   kDSASparseIndexerPredict,
                   w_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(topk_indices_.dims[0]) == static_cast<int64_t>(q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of topk_indices must equal dimension 0 of q, got %s and %s",
                   kDSASparseIndexerPredict,
                   topk_indices_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(topk_indices_.dims[1]) == static_cast<int64_t>(q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of topk_indices must equal dimension 1 of q, got %s and %s",
                   kDSASparseIndexerPredict,
                   topk_indices_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(predict_.dims[0]) == static_cast<int64_t>(topk_indices_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of predict must equal dimension 0 of topk_indices, got %s and %s",
                   kDSASparseIndexerPredict,
                   predict_,
                   topk_indices_);
    FTRAIN_REQUIRE(static_cast<int64_t>(predict_.dims[1]) == static_cast<int64_t>(topk_indices_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of predict must equal dimension 1 of topk_indices, got %s and %s",
                   kDSASparseIndexerPredict,
                   predict_,
                   topk_indices_);
    FTRAIN_REQUIRE(static_cast<int64_t>(predict_.dims[2]) == static_cast<int64_t>(topk_indices_.dims[2]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of predict must equal dimension 2 of topk_indices, got %s and %s",
                   kDSASparseIndexerPredict,
                   predict_,
                   topk_indices_);
    FTRAIN_REQUIRE(topk_indices_.dims[2] > 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of topk_indices must be positive, got %u",
                   kDSASparseIndexerPredict,
                   topk_indices_.dims[2]);

    FTRAIN_REQUIRE(std::isfinite(sm_scale_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: sm_scale must be finite, got %g",
                   kDSASparseIndexerPredict,
                   static_cast<double>(sm_scale_));
}

bool SparseIndexerPredictProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    for (const FTrainTensor* tensor : {&q_, &k_, &w_, &topk_indices_, &predict_}) {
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
FTrainDataType computeType(const SparseIndexerPredictProblem& problem) {
    const FTrainDataType first = problem.getQueryDataType();
    if (first == problem.getKeyDataType() && first == problem.getWeightsDataType() &&
        (first == FTRAIN_DATA_TYPE_BF16 || first == FTRAIN_DATA_TYPE_FP16)) {
        return first;
    }
    return FTRAIN_DATA_TYPE_FP32;
}

// The Meta of an implementation of the sparse indexer predict: the entry points a Plan takes it through.
struct SparseIndexerPredictPrimMeta final {
    bool (*isApplicable)(const SparseIndexerPredictProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const SparseIndexerPredictProblem& problem);
};

// The Meta of TImpl, an implementation of the sparse indexer predict: it has a static isApplicable(const
// SparseIndexerPredictProblem&) and a constructor from const SparseIndexerPredictProblem&.
template<typename TImpl>
SparseIndexerPredictPrimMeta makeSparseIndexerPredictPrimMeta() {
    return SparseIndexerPredictPrimMeta{
        [](const SparseIndexerPredictProblem& problem) { return TImpl::isApplicable(problem); },
        [](const SparseIndexerPredictProblem& problem) -> std::unique_ptr<Primitive> {
            return std::make_unique<TImpl>(problem);
        }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerSparseIndexerPredictPrim(std::map<std::string, SparseIndexerPredictPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeSparseIndexerPredictPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "DSASparseIndexerPredict: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the sparse indexer predict, in develop's registration order.
std::map<std::string, SparseIndexerPredictPrimMeta> registerAllPrims() {
    std::map<std::string, SparseIndexerPredictPrimMeta> result;
    registerSparseIndexerPredictPrim<Bf16SparseIndexerPredictSingle>(result);
    registerSparseIndexerPredictPrim<Bf16SparseIndexerPredictShared>(result);
    registerSparseIndexerPredictPrim<Bf16SparseIndexerPredictSharedNormCache>(result);
    registerSparseIndexerPredictPrim<Bf16SparseIndexerPredict>(result);
    registerSparseIndexerPredictPrim<Bf16SparseIndexerPredictGlobalQ>(result);
    registerSparseIndexerPredictPrim<Bf16SparseIndexerPredictGlobalQMmacReduce>(result);
    registerSparseIndexerPredictPrim<Fp32SparseIndexerPredict>(result);
    registerSparseIndexerPredictPrim<Fp16SparseIndexerPredict>(result);
    registerSparseIndexerPredictPrim<MixedFp32SparseIndexerPredict>(result);
    registerSparseIndexerPredictPrim<Bf16SparseIndexerPredictWideGlobal>(result);
    registerSparseIndexerPredictPrim<Bf16SparseIndexerPredictWideGlobalShared>(result);
    return result;
}

// Every registered implementation of the sparse indexer predict by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, SparseIndexerPredictPrimMeta> all_prims = registerAllPrims();

// develop's SparseIndexerPredictRegistrationOrderFinder::findCandidates: the registered names of the call's dtype
// chain, its preferred implementation first.
std::vector<std::string> findCandidates(const SparseIndexerPredictProblem& problem) {
    const char* base = nullptr;
    switch (computeType(problem)) {
        case FTRAIN_DATA_TYPE_BF16: base = "Bf16SparseIndexerPredict"; break;
        case FTRAIN_DATA_TYPE_FP16: base = "Fp16SparseIndexerPredict"; break;
        case FTRAIN_DATA_TYPE_FP32:
            base = (problem.getQueryDataType() != problem.getKeyDataType() ||
                    problem.getQueryDataType() != problem.getWeightsDataType())
                       ? "MixedFp32SparseIndexerPredict"
                       : "Fp32SparseIndexerPredict";
            break;
        default: return {};
    }
    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return {base}; }
    auto preferred =
        (problem.getHeadDim() == 128 &&
         (problem.getQueryHeads() == 16 || problem.getQueryHeads() == 32 || problem.getQueryHeads() == 64) &&
         !problem.getTopkIndicesGlobal())
            ? ((problem.getQueryHeads() == 16 || problem.getQueryLength() < 512 || problem.getKeyLength() < 512 ||
                problem.getSelectionWidth() < 512)
                   ? std::string("Single")
                   : ((problem.getQueryHeads() == 32 && problem.getSelectionWidth() == 2048)
                          ? std::string("SharedNormCache")
                          : std::string("Shared")))
            : ((problem.getHeadDim() == 64 || problem.getHeadDim() == 128 || problem.getHeadDim() == 256 ||
                problem.getHeadDim() == 448 || problem.getHeadDim() == 512 || problem.getHeadDim() == 576)
                   ? std::string("GlobalQ")
                   : std::string(""));
    // D256 has only the MMAC-reduction implementation on gfx936/gfx938;
    // all other BF16 implementations are limited to D128. Device support
    // remains the primitive's responsibility; the filtered Plan is unchanged.
    // D64 showed no stable gain; D128 retains the faster Single/Shared policy.
    if (problem.getHeadDim() == 256) { preferred = "GlobalQMmacReduce"; }
    std::vector<std::string> candidates;
    if (problem.isWideGlobalPool()) {
        if (problem.getQueryHeads() == 64) candidates.emplace_back(std::string(base) + "WideGlobalShared");
        candidates.emplace_back(std::string(base) + "WideGlobal");
    }
    candidates.emplace_back(std::string(base) + preferred);
    for (const char* suffix : {"GlobalQMmacReduce", "Single", "Shared", "SharedNormCache", "", "GlobalQ"}) {
        if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
    }
    return candidates;
}

void findHandSelectedPrims(std::vector<const char*>& names, const SparseIndexerPredictProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const SparseIndexerPredictProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace dsa
}  // namespace ftrain

FTrainDSASparseIndexerPredictPlanStruct::FTrainDSASparseIndexerPredictPlanStruct(
    const FTrainDSASparseIndexerPredictArgs& args) {
    const ftrain::dsa::SparseIndexerPredictProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::dsa::GenericSparseIndexerPredict::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "DSASparseIndexerPredict: generic implementation %s does not support problem, tell develop to "
                   "update " "generic implementation",
                   ftrain::dsa::GenericSparseIndexerPredict::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::dsa::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::dsa::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::dsa::GenericSparseIndexerPredict>(problem));
    for (const char* name : names) {
        const auto found = ftrain::dsa::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::dsa::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "DSASparseIndexerPredict: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
