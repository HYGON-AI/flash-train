// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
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
#include "flash_train/dsa/indexer_bwd_dense.hpp"
#include "flash_train/dsa/indexer_bwd_dense/bf16_indexer_bwd_dense.hpp"
#include "flash_train/dsa/indexer_bwd_dense/fp16_indexer_bwd_dense.hpp"
#include "flash_train/dsa/indexer_bwd_dense/fp32_indexer_bwd_dense.hpp"
#include "flash_train/dsa/indexer_bwd_dense/mixed_fp32_indexer_bwd_dense.hpp"
#include "flash_train/dsa/indexer_bwd_dense/generic_indexer_bwd_dense.hpp"

namespace {

// The indexer backward's name: at the head of its messages.
constexpr const char* kDSAIndexerBwdDense = "DSAIndexerBwdDense";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(
                FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kDSAIndexerBwdDense, name);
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

IndexerBwdDenseProblem::IndexerBwdDenseProblem(const FTrainDSAIndexerBwdDenseArgs& args, const Device& device,
                                               const Restrictions& restrictions)
    : index_q_(args.index_q), weights_(args.weights), index_k_(args.index_k), attn_score_(args.attn_score),
      attn_l1norm_(args.attn_l1norm), index_score_(args.index_score), index_lse_(args.index_lse),
      grad_index_score_(args.grad_index_score), dq_(args.dq), dw_(args.dw), dk_(args.dk), grad_loss_(args.grad_loss),
      ratio_(args.ratio), sm_scale_(args.sm_scale), loss_coeff_(args.loss_coeff), device_(device),
      restrictions_(restrictions) {
    const FTrainTensor* const tensors[12] = {&index_q_,
                                             &weights_,
                                             &index_k_,
                                             &attn_score_,
                                             &attn_l1norm_,
                                             &index_score_,
                                             &index_lse_,
                                             &grad_index_score_,
                                             &dq_,
                                             &dw_,
                                             &dk_,
                                             &grad_loss_};
    const char* const names[12]           = {"index_q",
                                             "weights",
                                             "index_k",
                                             "attn_score",
                                             "attn_l1norm",
                                             "index_score",
                                             "index_lse",
                                             "grad_index_score",
                                             "dq",
                                             "dw",
                                             "dk",
                                             "grad_loss"};
    for (std::size_t index = 0; index < 12; ++index) {
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kDSAIndexerBwdDense,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kDSAIndexerBwdDense,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    FTRAIN_REQUIRE(attn_score_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: attn_score must be FP32, got %s",
                   kDSAIndexerBwdDense,
                   attn_score_);
    FTRAIN_REQUIRE(attn_l1norm_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: attn_l1norm must be FP32, got %s",
                   kDSAIndexerBwdDense,
                   attn_l1norm_);
    FTRAIN_REQUIRE(index_score_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: index_score must be FP32, got %s",
                   kDSAIndexerBwdDense,
                   index_score_);
    FTRAIN_REQUIRE(index_lse_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: index_lse must be FP32, got %s",
                   kDSAIndexerBwdDense,
                   index_lse_);
    FTRAIN_REQUIRE(grad_index_score_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_index_score must be FP32, got %s",
                   kDSAIndexerBwdDense,
                   grad_index_score_);

    FTRAIN_REQUIRE(grad_loss_.num_dims == 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_loss must be a scalar of rank zero, got %s",
                   kDSAIndexerBwdDense,
                   grad_loss_);
    FTRAIN_REQUIRE(ratio_ > 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: ratio must be positive, got %lld",
                   kDSAIndexerBwdDense,
                   static_cast<long long>(ratio_));
    FTRAIN_REQUIRE(ratio_ > 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: ratio must be positive, got %lld",
                   kDSAIndexerBwdDense,
                   static_cast<long long>(ratio_));
    FTRAIN_REQUIRE(index_q_.num_dims == 4,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: index_q must be (B,Sq,H,D), got %s",
                   kDSAIndexerBwdDense,
                   index_q_);
    FTRAIN_REQUIRE(weights_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: weights must be (B,Sq,H), got %s",
                   kDSAIndexerBwdDense,
                   weights_);
    FTRAIN_REQUIRE(index_k_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: index_k must be (B,Sk,D), got %s",
                   kDSAIndexerBwdDense,
                   index_k_);
    FTRAIN_REQUIRE(attn_score_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: attn_score must be (B,Sq,Sk), got %s",
                   kDSAIndexerBwdDense,
                   attn_score_);
    FTRAIN_REQUIRE(attn_l1norm_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: attn_l1norm must be (B,Sq), got %s",
                   kDSAIndexerBwdDense,
                   attn_l1norm_);
    FTRAIN_REQUIRE(index_score_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: index_score must be (B,Sq,Sk), got %s",
                   kDSAIndexerBwdDense,
                   index_score_);
    FTRAIN_REQUIRE(index_lse_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: index_lse must be (B,Sq), got %s",
                   kDSAIndexerBwdDense,
                   index_lse_);
    FTRAIN_REQUIRE(grad_index_score_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_index_score must be (B,Sq,Sk), got %s",
                   kDSAIndexerBwdDense,
                   grad_index_score_);
    FTRAIN_REQUIRE(dq_.num_dims == 4,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dq must be (B,Sq,H,D), got %s",
                   kDSAIndexerBwdDense,
                   dq_);
    FTRAIN_REQUIRE(
        dw_.num_dims == 3, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: dw must be (B,Sq,H), got %s", kDSAIndexerBwdDense, dw_);
    FTRAIN_REQUIRE(
        dk_.num_dims == 3, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: dk must be (B,Sk,D), got %s", kDSAIndexerBwdDense, dk_);
    FTRAIN_REQUIRE(sameShape(grad_index_score_, index_score_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_index_score must have index_score's shape, got %s and %s",
                   kDSAIndexerBwdDense,
                   grad_index_score_,
                   index_score_);
    FTRAIN_REQUIRE(sameShape(attn_score_, index_score_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: attn_score must have index_score's shape, got %s and %s",
                   kDSAIndexerBwdDense,
                   attn_score_,
                   index_score_);
    FTRAIN_REQUIRE(static_cast<int64_t>(index_k_.dims[0]) == static_cast<int64_t>(index_q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of index_k must equal dimension 0 of index_q, got %s and %s",
                   kDSAIndexerBwdDense,
                   index_k_,
                   index_q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(index_k_.dims[2]) == static_cast<int64_t>(index_q_.dims[3]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of index_k must equal dimension 3 of index_q, got %s and %s",
                   kDSAIndexerBwdDense,
                   index_k_,
                   index_q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(index_score_.dims[0]) == static_cast<int64_t>(index_q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of index_score must equal dimension 0 of index_q, got %s and %s",
                   kDSAIndexerBwdDense,
                   index_score_,
                   index_q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(index_score_.dims[1]) == static_cast<int64_t>(index_q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of index_score must equal dimension 1 of index_q, got %s and %s",
                   kDSAIndexerBwdDense,
                   index_score_,
                   index_q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(index_score_.dims[2]) == static_cast<int64_t>(index_k_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of index_score must equal dimension 1 of index_k, got %s and %s",
                   kDSAIndexerBwdDense,
                   index_score_,
                   index_k_);
    FTRAIN_REQUIRE(static_cast<int64_t>(attn_l1norm_.dims[0]) == static_cast<int64_t>(index_q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of attn_l1norm must equal dimension 0 of index_q, got %s and %s",
                   kDSAIndexerBwdDense,
                   attn_l1norm_,
                   index_q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(attn_l1norm_.dims[1]) == static_cast<int64_t>(index_q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of attn_l1norm must equal dimension 1 of index_q, got %s and %s",
                   kDSAIndexerBwdDense,
                   attn_l1norm_,
                   index_q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(index_lse_.dims[0]) == static_cast<int64_t>(index_q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of index_lse must equal dimension 0 of index_q, got %s and %s",
                   kDSAIndexerBwdDense,
                   index_lse_,
                   index_q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(index_lse_.dims[1]) == static_cast<int64_t>(index_q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of index_lse must equal dimension 1 of index_q, got %s and %s",
                   kDSAIndexerBwdDense,
                   index_lse_,
                   index_q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(weights_.dims[0]) == static_cast<int64_t>(index_q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of weights must equal dimension 0 of index_q, got %s and %s",
                   kDSAIndexerBwdDense,
                   weights_,
                   index_q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(weights_.dims[1]) == static_cast<int64_t>(index_q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of weights must equal dimension 1 of index_q, got %s and %s",
                   kDSAIndexerBwdDense,
                   weights_,
                   index_q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(weights_.dims[2]) == static_cast<int64_t>(index_q_.dims[2]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of weights must equal dimension 2 of index_q, got %s and %s",
                   kDSAIndexerBwdDense,
                   weights_,
                   index_q_);
    FTRAIN_REQUIRE(sameShape(dq_, index_q_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dq must have index_q's shape, got %s and %s",
                   kDSAIndexerBwdDense,
                   dq_,
                   index_q_);
    FTRAIN_REQUIRE(sameShape(dw_, weights_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dw must have weights's shape, got %s and %s",
                   kDSAIndexerBwdDense,
                   dw_,
                   weights_);
    FTRAIN_REQUIRE(sameShape(dk_, index_k_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dk must have index_k's shape, got %s and %s",
                   kDSAIndexerBwdDense,
                   dk_,
                   index_k_);

    FTRAIN_REQUIRE(std::isfinite(sm_scale_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: sm_scale must be finite, got %g",
                   kDSAIndexerBwdDense,
                   static_cast<double>(sm_scale_));
    FTRAIN_REQUIRE(std::isfinite(loss_coeff_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: loss_coeff must be finite, got %g",
                   kDSAIndexerBwdDense,
                   static_cast<double>(loss_coeff_));
}

bool IndexerBwdDenseProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    if (ratio_ > limit) { return false; }
    for (const FTrainTensor* tensor : {&index_q_,
                                       &weights_,
                                       &index_k_,
                                       &attn_score_,
                                       &attn_l1norm_,
                                       &index_score_,
                                       &index_lse_,
                                       &grad_index_score_,
                                       &dq_,
                                       &dw_,
                                       &dk_,
                                       &grad_loss_}) {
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
FTrainDataType computeType(const IndexerBwdDenseProblem& problem) {
    const FTrainDataType first = problem.getIndexQDataType();
    if (first == problem.getWeightsDataType() && first == problem.getIndexKDataType() &&
        (first == FTRAIN_DATA_TYPE_BF16 || first == FTRAIN_DATA_TYPE_FP16)) {
        return first;
    }
    return FTRAIN_DATA_TYPE_FP32;
}

// The Meta of an implementation of the indexer backward: the entry points a Plan takes it through.
struct IndexerBwdDensePrimMeta final {
    bool (*isApplicable)(const IndexerBwdDenseProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const IndexerBwdDenseProblem& problem);
};

// The Meta of TImpl, an implementation of the indexer backward: it has a static isApplicable(const
// IndexerBwdDenseProblem&) and a constructor from const IndexerBwdDenseProblem&.
template<typename TImpl>
IndexerBwdDensePrimMeta makeIndexerBwdDensePrimMeta() {
    return IndexerBwdDensePrimMeta{[](const IndexerBwdDenseProblem& problem) { return TImpl::isApplicable(problem); },
                                   [](const IndexerBwdDenseProblem& problem) -> std::unique_ptr<Primitive> {
                                       return std::make_unique<TImpl>(problem);
                                   }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerIndexerBwdDensePrim(std::map<std::string, IndexerBwdDensePrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeIndexerBwdDensePrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "DSAIndexerBwdDense: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the indexer backward, in develop's registration order.
std::map<std::string, IndexerBwdDensePrimMeta> registerAllPrims() {
    std::map<std::string, IndexerBwdDensePrimMeta> result;
    registerIndexerBwdDensePrim<Bf16IndexerBwdDense>(result);
    registerIndexerBwdDensePrim<Bf16IndexerBwdDenseOrdered>(result);
    registerIndexerBwdDensePrim<Bf16IndexerBwdDenseTwoWavePair>(result);
    registerIndexerBwdDensePrim<Bf16IndexerBwdDenseTwoWaveProof>(result);
    registerIndexerBwdDensePrim<Bf16IndexerBwdDenseTwoWave>(result);
    registerIndexerBwdDensePrim<Fp32IndexerBwdDense>(result);
    registerIndexerBwdDensePrim<Fp16IndexerBwdDense>(result);
    registerIndexerBwdDensePrim<MixedFp32IndexerBwdDense>(result);
    registerIndexerBwdDensePrim<Bf16IndexerBwdDenseWide>(result);
    registerIndexerBwdDensePrim<Bf16IndexerBwdDenseWideOrdered>(result);
    registerIndexerBwdDensePrim<Fp16IndexerBwdDenseWide>(result);
    registerIndexerBwdDensePrim<Fp16IndexerBwdDenseWideOrdered>(result);
    registerIndexerBwdDensePrim<Fp32IndexerBwdDenseWide>(result);
    registerIndexerBwdDensePrim<Fp32IndexerBwdDenseWideOrdered>(result);
    registerIndexerBwdDensePrim<MixedFp32IndexerBwdDenseWide>(result);
    registerIndexerBwdDensePrim<MixedFp32IndexerBwdDenseWideOrdered>(result);
    return result;
}

// Every registered implementation of the indexer backward by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, IndexerBwdDensePrimMeta> all_prims = registerAllPrims();

// develop's IndexerBwdDenseRegistrationOrderFinder::findCandidates: the registered names of the call's dtype chain, its
// preferred implementation first.
std::vector<std::string> findCandidates(const IndexerBwdDenseProblem& problem) {
    const char* base = nullptr;
    switch (computeType(problem)) {
        case FTRAIN_DATA_TYPE_BF16: base = "Bf16IndexerBwdDense"; break;
        case FTRAIN_DATA_TYPE_FP16: base = "Fp16IndexerBwdDense"; break;
        case FTRAIN_DATA_TYPE_FP32:
            base = (problem.getIndexQDataType() != problem.getIndexKDataType() ||
                    problem.getIndexQDataType() != problem.getWeightsDataType())
                       ? "MixedFp32IndexerBwdDense"
                       : "Fp32IndexerBwdDense";
            break;
        default: return {};
    }
    const auto wide           = std::string(base) + (problem.usesOrderedBackward() ? "WideOrdered" : "Wide");
    const auto alternate_wide = std::string(base) + (problem.usesOrderedBackward() ? "Wide" : "WideOrdered");
    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return {wide, base, alternate_wide}; }
    const auto preferred = (problem.getHeads() == 64 && problem.getHeadDim() == 128 && problem.getRatio() > 0 &&
                            problem.getQueryLength() >= 512)
                               ? std::string("TwoWave")
                               : std::string("");
    std::vector<std::string> candidates{std::string(base) + preferred};
    if (problem.usesOrderedBackward()) candidates.insert(candidates.begin(), "Bf16IndexerBwdDenseOrdered");
    for (const char* suffix : {"", "TwoWave"}) {
        if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
    }
    // Preserve the established algorithm order, resolving its former internal schedule here.
    const auto algorithms = candidates;
    candidates.clear();
    const auto append = [&](const std::string& name) {
        if (std::find(candidates.begin(), candidates.end(), name) == candidates.end()) candidates.push_back(name);
    };
    const auto resolve = [&](std::string name) {
        if (name != std::string(base) + "TwoWave") return name;
        if (problem.getRatio() > 1 && problem.getRatio() % 2 == 0) return name + "Pair";
        if (problem.getRatio() == 1 && problem.getKeyLength() >= 2048 && problem.hasUnitSmScale() &&
            problem.getBatch() * problem.getKeyLength() * 128ULL * 2 >=
                (problem.getBatch() * problem.getQueryLength() + 16) * sizeof(int))
            return name + "Proof";
        return name;
    };
    // Preserve the native BF16 two-wave and short-wide routes.
    if (problem.usesOrderedBackward())
        append("Bf16IndexerBwdDenseOrdered");
    else if (preferred == "TwoWave")
        append(resolve(algorithms.front()));
    append(wide);
    for (const auto& algorithm : algorithms) append(resolve(algorithm));
    append(std::string(base) + "TwoWave");
    append(std::string(base) + "TwoWavePair");
    append(std::string(base) + "TwoWaveProof");

    append(alternate_wide);
    return candidates;
}

void findHandSelectedPrims(std::vector<const char*>& names, const IndexerBwdDenseProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const IndexerBwdDenseProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace dsa
}  // namespace ftrain

FTrainDSAIndexerBwdDensePlanStruct::FTrainDSAIndexerBwdDensePlanStruct(const FTrainDSAIndexerBwdDenseArgs& args) {
    const ftrain::dsa::IndexerBwdDenseProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::dsa::GenericIndexerBwdDense::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "DSAIndexerBwdDense: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::dsa::GenericIndexerBwdDense::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::dsa::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::dsa::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::dsa::GenericIndexerBwdDense>(problem));
    for (const char* name : names) {
        const auto found = ftrain::dsa::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::dsa::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "DSAIndexerBwdDense: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
