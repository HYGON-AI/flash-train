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
#include "flash_train/dsa/mmac_device.hpp"
#include "flash_train/dsa/indexer_bwd_sparse.hpp"
#include "flash_train/dsa/indexer_bwd_sparse/bf16_indexer_bwd_sparse.hpp"
#include "flash_train/dsa/indexer_bwd_sparse/fp16_indexer_bwd_sparse.hpp"
#include "flash_train/dsa/indexer_bwd_sparse/fp32_indexer_bwd_sparse.hpp"
#include "flash_train/dsa/indexer_bwd_sparse/mixed_fp32_indexer_bwd_sparse.hpp"
#include "flash_train/dsa/indexer_bwd_sparse/generic_indexer_bwd_sparse.hpp"

namespace {

// The sparse indexer backward's name: at the head of its messages.
constexpr const char* kDSAIndexerBwdSparse = "DSAIndexerBwdSparse";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(
                FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kDSAIndexerBwdSparse, name);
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

IndexerBwdSparseProblem::IndexerBwdSparseProblem(const FTrainDSAIndexerBwdSparseArgs& args, const Device& device,
                                                 const Restrictions& restrictions)
    : index_q_(args.index_q), weights_(args.weights), index_k_(args.index_k), attn_score_(args.attn_score),
      index_score_(args.index_score), topk_indices_(args.topk_indices), grad_attn_score_(args.grad_attn_score),
      dq_(args.dq), dw_(args.dw), dk_(args.dk), grad_loss_(args.grad_loss), sm_scale_(args.sm_scale),
      loss_coeff_(args.loss_coeff), topk_indices_global_(args.topk_indices_global), device_(device),
      restrictions_(restrictions) {
    const FTrainTensor* const tensors[11] = {&index_q_,
                                             &weights_,
                                             &index_k_,
                                             &attn_score_,
                                             &index_score_,
                                             &topk_indices_,
                                             &grad_attn_score_,
                                             &dq_,
                                             &dw_,
                                             &dk_,
                                             &grad_loss_};
    const char* const names[11]           = {"index_q",
                                             "weights",
                                             "index_k",
                                             "attn_score",
                                             "index_score",
                                             "topk_indices",
                                             "grad_attn_score",
                                             "dq",
                                             "dw",
                                             "dk",
                                             "grad_loss"};
    for (std::size_t index = 0; index < 11; ++index) {
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kDSAIndexerBwdSparse,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kDSAIndexerBwdSparse,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    FTRAIN_REQUIRE(attn_score_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: attn_score must be FP32, got %s",
                   kDSAIndexerBwdSparse,
                   attn_score_);
    FTRAIN_REQUIRE(index_score_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: index_score must be FP32, got %s",
                   kDSAIndexerBwdSparse,
                   index_score_);
    FTRAIN_REQUIRE(topk_indices_.data_type == FTRAIN_DATA_TYPE_INT32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: topk_indices must be INT32, got %s",
                   kDSAIndexerBwdSparse,
                   topk_indices_);
    FTRAIN_REQUIRE(grad_attn_score_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_attn_score must be FP32, got %s",
                   kDSAIndexerBwdSparse,
                   grad_attn_score_);

    FTRAIN_REQUIRE(grad_loss_.num_dims == 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_loss must be a scalar of rank zero, got %s",
                   kDSAIndexerBwdSparse,
                   grad_loss_);
    FTRAIN_REQUIRE(index_q_.num_dims == 4,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: index_q must be (B,Sq,H,D), got %s",
                   kDSAIndexerBwdSparse,
                   index_q_);
    FTRAIN_REQUIRE(weights_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: weights must be (B,Sq,H), got %s",
                   kDSAIndexerBwdSparse,
                   weights_);
    FTRAIN_REQUIRE(index_k_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: index_k must be (B,Sk,D), got %s",
                   kDSAIndexerBwdSparse,
                   index_k_);
    FTRAIN_REQUIRE(attn_score_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: attn_score must be (B,Sq,K), got %s",
                   kDSAIndexerBwdSparse,
                   attn_score_);
    FTRAIN_REQUIRE(index_score_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: index_score must be (B,Sq,K), got %s",
                   kDSAIndexerBwdSparse,
                   index_score_);
    FTRAIN_REQUIRE(topk_indices_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: topk_indices must be (B,Sq,K), got %s",
                   kDSAIndexerBwdSparse,
                   topk_indices_);
    FTRAIN_REQUIRE(grad_attn_score_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_attn_score must be (B,Sq,K), got %s",
                   kDSAIndexerBwdSparse,
                   grad_attn_score_);
    FTRAIN_REQUIRE(dq_.num_dims == 4,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dq must be (B,Sq,H,D), got %s",
                   kDSAIndexerBwdSparse,
                   dq_);
    FTRAIN_REQUIRE(dw_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dw must be (B,Sq,H), got %s",
                   kDSAIndexerBwdSparse,
                   dw_);
    FTRAIN_REQUIRE(dk_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dk must be (B,Sk,D), got %s",
                   kDSAIndexerBwdSparse,
                   dk_);
    FTRAIN_REQUIRE(sameShape(attn_score_, index_score_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: attn_score must have index_score's shape, got %s and %s",
                   kDSAIndexerBwdSparse,
                   attn_score_,
                   index_score_);
    FTRAIN_REQUIRE(sameShape(grad_attn_score_, index_score_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_attn_score must have index_score's shape, got %s and %s",
                   kDSAIndexerBwdSparse,
                   grad_attn_score_,
                   index_score_);
    FTRAIN_REQUIRE(sameShape(topk_indices_, index_score_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: topk_indices must have index_score's shape, got %s and %s",
                   kDSAIndexerBwdSparse,
                   topk_indices_,
                   index_score_);
    FTRAIN_REQUIRE(static_cast<int64_t>(index_k_.dims[0]) == static_cast<int64_t>(index_q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of index_k must equal dimension 0 of index_q, got %s and %s",
                   kDSAIndexerBwdSparse,
                   index_k_,
                   index_q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(index_k_.dims[2]) == static_cast<int64_t>(index_q_.dims[3]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of index_k must equal dimension 3 of index_q, got %s and %s",
                   kDSAIndexerBwdSparse,
                   index_k_,
                   index_q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(index_score_.dims[0]) == static_cast<int64_t>(index_q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of index_score must equal dimension 0 of index_q, got %s and %s",
                   kDSAIndexerBwdSparse,
                   index_score_,
                   index_q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(index_score_.dims[1]) == static_cast<int64_t>(index_q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of index_score must equal dimension 1 of index_q, got %s and %s",
                   kDSAIndexerBwdSparse,
                   index_score_,
                   index_q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(weights_.dims[0]) == static_cast<int64_t>(index_q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of weights must equal dimension 0 of index_q, got %s and %s",
                   kDSAIndexerBwdSparse,
                   weights_,
                   index_q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(weights_.dims[1]) == static_cast<int64_t>(index_q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of weights must equal dimension 1 of index_q, got %s and %s",
                   kDSAIndexerBwdSparse,
                   weights_,
                   index_q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(weights_.dims[2]) == static_cast<int64_t>(index_q_.dims[2]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of weights must equal dimension 2 of index_q, got %s and %s",
                   kDSAIndexerBwdSparse,
                   weights_,
                   index_q_);
    FTRAIN_REQUIRE(sameShape(dq_, index_q_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dq must have index_q's shape, got %s and %s",
                   kDSAIndexerBwdSparse,
                   dq_,
                   index_q_);
    FTRAIN_REQUIRE(sameShape(dw_, weights_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dw must have weights's shape, got %s and %s",
                   kDSAIndexerBwdSparse,
                   dw_,
                   weights_);
    FTRAIN_REQUIRE(sameShape(dk_, index_k_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dk must have index_k's shape, got %s and %s",
                   kDSAIndexerBwdSparse,
                   dk_,
                   index_k_);
    FTRAIN_REQUIRE(topk_indices_.dims[2] > 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of topk_indices must be positive, got %u",
                   kDSAIndexerBwdSparse,
                   topk_indices_.dims[2]);

    FTRAIN_REQUIRE(std::isfinite(sm_scale_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: sm_scale must be finite, got %g",
                   kDSAIndexerBwdSparse,
                   static_cast<double>(sm_scale_));
    FTRAIN_REQUIRE(std::isfinite(loss_coeff_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: loss_coeff must be finite, got %g",
                   kDSAIndexerBwdSparse,
                   static_cast<double>(loss_coeff_));
}

bool IndexerBwdSparseProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    for (const FTrainTensor* tensor : {&index_q_,
                                       &weights_,
                                       &index_k_,
                                       &attn_score_,
                                       &index_score_,
                                       &topk_indices_,
                                       &grad_attn_score_,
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
FTrainDataType computeType(const IndexerBwdSparseProblem& problem) {
    const FTrainDataType first = problem.getIndexQDataType();
    if (first == problem.getWeightsDataType() && first == problem.getIndexKDataType() &&
        (first == FTRAIN_DATA_TYPE_BF16 || first == FTRAIN_DATA_TYPE_FP16)) {
        return first;
    }
    return FTRAIN_DATA_TYPE_FP32;
}

// The Meta of an implementation of the sparse indexer backward: the entry points a Plan takes it through.
struct IndexerBwdSparsePrimMeta final {
    bool (*isApplicable)(const IndexerBwdSparseProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const IndexerBwdSparseProblem& problem);
};

// The Meta of TImpl, an implementation of the sparse indexer backward: it has a static isApplicable(const
// IndexerBwdSparseProblem&) and a constructor from const IndexerBwdSparseProblem&.
template<typename TImpl>
IndexerBwdSparsePrimMeta makeIndexerBwdSparsePrimMeta() {
    return IndexerBwdSparsePrimMeta{[](const IndexerBwdSparseProblem& problem) { return TImpl::isApplicable(problem); },
                                    [](const IndexerBwdSparseProblem& problem) -> std::unique_ptr<Primitive> {
                                        return std::make_unique<TImpl>(problem);
                                    }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerIndexerBwdSparsePrim(std::map<std::string, IndexerBwdSparsePrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeIndexerBwdSparsePrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "DSAIndexerBwdSparse: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the sparse indexer backward, in develop's registration order.
std::map<std::string, IndexerBwdSparsePrimMeta> registerAllPrims() {
    std::map<std::string, IndexerBwdSparsePrimMeta> result;
    registerIndexerBwdSparsePrim<Bf16IndexerBwdSparsePaddedBufferCast>(result);
    registerIndexerBwdSparsePrim<Bf16IndexerBwdSparsePaddedFlatCast>(result);
    registerIndexerBwdSparsePrim<Bf16IndexerBwdSparse>(result);
    registerIndexerBwdSparsePrim<Bf16IndexerBwdSparseGenericCast>(result);
    registerIndexerBwdSparsePrim<Bf16IndexerBwdSparseAligned>(result);
    registerIndexerBwdSparsePrim<Bf16IndexerBwdSparseAlignedCast>(result);
    registerIndexerBwdSparsePrim<Bf16IndexerBwdSparseCachedScores>(result);
    registerIndexerBwdSparsePrim<Bf16IndexerBwdSparseCachedScoresCast>(result);
    registerIndexerBwdSparsePrim<Bf16IndexerBwdSparseTwoWave>(result);
    registerIndexerBwdSparsePrim<Bf16IndexerBwdSparseTwoWaveCast>(result);
    registerIndexerBwdSparsePrim<Bf16IndexerBwdSparseOrdered>(result);
    registerIndexerBwdSparsePrim<Bf16IndexerBwdSparseOrderedCsr>(result);
    registerIndexerBwdSparsePrim<Fp32IndexerBwdSparse>(result);
    registerIndexerBwdSparsePrim<Fp16IndexerBwdSparse>(result);
    registerIndexerBwdSparsePrim<MixedFp32IndexerBwdSparse>(result);
    registerIndexerBwdSparsePrim<Bf16IndexerBwdSparseOrderedHash>(result);
    registerIndexerBwdSparsePrim<Fp16IndexerBwdSparseOrderedHash>(result);
    registerIndexerBwdSparsePrim<Fp32IndexerBwdSparseOrderedHash>(result);
    registerIndexerBwdSparsePrim<MixedFp32IndexerBwdSparseOrderedHash>(result);
    registerIndexerBwdSparsePrim<Bf16IndexerBwdSparseOrderedSorted>(result);
    registerIndexerBwdSparsePrim<Fp16IndexerBwdSparseOrderedSorted>(result);
    registerIndexerBwdSparsePrim<Fp32IndexerBwdSparseOrderedSorted>(result);
    registerIndexerBwdSparsePrim<MixedFp32IndexerBwdSparseOrderedSorted>(result);
    return result;
}

// Every registered implementation of the sparse indexer backward by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, IndexerBwdSparsePrimMeta> all_prims = registerAllPrims();

// develop's IndexerBwdSparseRegistrationOrderFinder::findCandidates: the registered names of the call's dtype chain,
// its preferred implementation first.
std::vector<std::string> findCandidates(const IndexerBwdSparseProblem& problem) {
    const char* base = nullptr;
    switch (computeType(problem)) {
        case FTRAIN_DATA_TYPE_BF16: base = "Bf16IndexerBwdSparse"; break;
        case FTRAIN_DATA_TYPE_FP16: base = "Fp16IndexerBwdSparse"; break;
        case FTRAIN_DATA_TYPE_FP32:
            base = (problem.getIndexQDataType() != problem.getIndexKDataType() ||
                    problem.getIndexQDataType() != problem.getWeightsDataType())
                       ? "MixedFp32IndexerBwdSparse"
                       : "Fp32IndexerBwdSparse";
            break;
        default: return {};
    }
    const auto ordered_hash   = std::string(base) + "OrderedHash";
    const auto ordered_sorted = std::string(base) + "OrderedSorted";
    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) {
        return problem.usesOrderedBackward() ? std::vector<std::string>{ordered_hash, ordered_sorted, base}
                                             : std::vector<std::string>{base, ordered_hash, ordered_sorted};
    }
    const auto preferred =
        (problem.getHeadDim() == 128 && problem.getHeads() == 64 && problem.getSelectionWidth() == 2048 &&
         problem.getQueryLength() == 4096 && problem.getKeyLength() == 4096 && !problem.getTopkIndicesGlobal())
            ? std::string("PaddedBufferCast")
            : ([&] {
                  auto algorithm = std::string("");
                  if (problem.getHeadDim() == 128 &&
                      (problem.getHeads() == 32 || problem.getHeads() == 16 || problem.getHeads() == 8) &&
                      problem.getSelectionWidth() == 2048 && problem.getQueryLength() == 4096 &&
                      problem.getKeyLength() == 4096) {
                      algorithm = std::string("CachedScores");
                  } else if (problem.getHeadDim() == 128 && problem.getHeads() == 64 &&
                             ((problem.getSelectionWidth() == 1024 && problem.getQueryLength() >= 2048) ||
                              (problem.getSelectionWidth() == 2048 && problem.getQueryLength() == 4096 &&
                               problem.getKeyLength() == 4096))) {
                      algorithm = std::string("TwoWave");
                  } else if (problem.getHeadDim() == 128 && problem.getHeads() == 64 &&
                             problem.getSelectionWidth() % 16 == 0) {
                      algorithm = std::string("Aligned");
                  }
                  if (static_cast<std::uint64_t>(problem.getBatch()) * problem.getKeyLength() * problem.getHeadDim() >=
                      (1u << 17)) {
                      algorithm = algorithm.empty() ? "GenericCast" : algorithm + "Cast";
                  }
                  return algorithm;
              }());
    std::vector<std::string> candidates{std::string(base) + preferred};
    if (problem.usesOrderedBackward()) {
        const bool short_pool = problem.getBatch() == 1 && problem.getHeadDim() == 128 && problem.getHeads() == 64 &&
                                problem.getSelectionWidth() == 512 && problem.getKeyLength() <= 256 &&
                                problem.getQueryLength() <= 1024 && (problem.getDevice().arch == "gfx936");
        // The ordered hash keeps duplicate positions in input order and skips absent key/query pairs.
        if (short_pool) {
            candidates.insert(candidates.begin(), {ordered_hash, "Bf16IndexerBwdSparseOrdered", ordered_sorted});
        } else {
            candidates.insert(candidates.begin(), {"Bf16IndexerBwdSparseOrdered", ordered_hash, ordered_sorted});
        }
    } else {
        candidates.push_back(ordered_hash);
        candidates.push_back(ordered_sorted);
    }
    const auto& device = problem.getDevice();
    if (problem.usesWideOrderedCsr(supportsArchitecture(device.arch) && device.arch != "gfx938")) {
        candidates.insert(candidates.begin(), "Bf16IndexerBwdSparseOrderedCsr");
    }
    // On gfx936 the flat padded path trails the buffer path at B=1/2/4.
    // Keep it available for explicit selection, including spans the buffer path rejects.
    for (const char* suffix : {"PaddedBufferCast",
                               "PaddedFlatCast",
                               "",
                               "GenericCast",
                               "Aligned",
                               "AlignedCast",
                               "CachedScores",
                               "CachedScoresCast",
                               "TwoWave",
                               "TwoWaveCast"}) {
        if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
    }
    return candidates;
}

void findHandSelectedPrims(std::vector<const char*>& names, const IndexerBwdSparseProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const IndexerBwdSparseProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace dsa
}  // namespace ftrain

FTrainDSAIndexerBwdSparsePlanStruct::FTrainDSAIndexerBwdSparsePlanStruct(const FTrainDSAIndexerBwdSparseArgs& args) {
    const ftrain::dsa::IndexerBwdSparseProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::dsa::GenericIndexerBwdSparse::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "DSAIndexerBwdSparse: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::dsa::GenericIndexerBwdSparse::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::dsa::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::dsa::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::dsa::GenericIndexerBwdSparse>(problem));
    for (const char* name : names) {
        const auto found = ftrain::dsa::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::dsa::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "DSAIndexerBwdSparse: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
