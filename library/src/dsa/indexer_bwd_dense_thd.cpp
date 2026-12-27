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
#include "flash_train/dsa/mmac_device.hpp"
#include "flash_train/dsa/indexer_bwd_dense_thd.hpp"
#include "flash_train/dsa/indexer_bwd_dense_thd/bf16_indexer_bwd_dense_thd.hpp"
#include "flash_train/dsa/indexer_bwd_dense_thd/fp16_indexer_bwd_dense_thd.hpp"
#include "flash_train/dsa/indexer_bwd_dense_thd/fp32_indexer_bwd_dense_thd.hpp"
#include "flash_train/dsa/indexer_bwd_dense_thd/mixed_fp32_indexer_bwd_dense_thd.hpp"
#include "flash_train/dsa/indexer_bwd_dense_thd/generic_indexer_bwd_dense_thd.hpp"

namespace {

// The THD indexer backward's name: at the head of its messages.
constexpr const char* kDSAIndexerBwdDenseThd = "DSAIndexerBwdDenseThd";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(
                FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kDSAIndexerBwdDenseThd, name);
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

IndexerBwdDenseThdProblem::IndexerBwdDenseThdProblem(const FTrainDSAIndexerBwdDenseThdArgs& args, const Device& device,
                                                     const Restrictions& restrictions)
    : index_q_(args.index_q), weights_(args.weights), index_k_(args.index_k), attn_score_(args.attn_score),
      attn_l1norm_(args.attn_l1norm), index_score_(args.index_score), index_lse_(args.index_lse),
      cu_seqlens_q_(args.cu_seqlens_q), cu_seqlens_k_(args.cu_seqlens_k), q_causal_offsets_(args.q_causal_offsets),
      grad_index_score_(args.grad_index_score), dq_(args.dq), dw_(args.dw), dk_(args.dk), grad_loss_(args.grad_loss),
      ratio_(args.ratio), sm_scale_(args.sm_scale), loss_coeff_(args.loss_coeff), device_(device),
      restrictions_(restrictions) {
    const FTrainTensor* const tensors[15] = {&index_q_,
                                             &weights_,
                                             &index_k_,
                                             &attn_score_,
                                             &attn_l1norm_,
                                             &index_score_,
                                             &index_lse_,
                                             &cu_seqlens_q_,
                                             &cu_seqlens_k_,
                                             q_causal_offsets_,
                                             &grad_index_score_,
                                             &dq_,
                                             &dw_,
                                             &dk_,
                                             &grad_loss_};
    const char* const names[15]           = {"index_q",
                                             "weights",
                                             "index_k",
                                             "attn_score",
                                             "attn_l1norm",
                                             "index_score",
                                             "index_lse",
                                             "cu_seqlens_q",
                                             "cu_seqlens_k",
                                             "q_causal_offsets",
                                             "grad_index_score",
                                             "dq",
                                             "dw",
                                             "dk",
                                             "grad_loss"};
    for (std::size_t index = 0; index < 15; ++index) {
        if (tensors[index] == nullptr) { continue; }
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kDSAIndexerBwdDenseThd,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kDSAIndexerBwdDenseThd,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    FTRAIN_REQUIRE(attn_score_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: attn_score must be FP32, got %s",
                   kDSAIndexerBwdDenseThd,
                   attn_score_);
    FTRAIN_REQUIRE(attn_l1norm_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: attn_l1norm must be FP32, got %s",
                   kDSAIndexerBwdDenseThd,
                   attn_l1norm_);
    FTRAIN_REQUIRE(index_score_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: index_score must be FP32, got %s",
                   kDSAIndexerBwdDenseThd,
                   index_score_);
    FTRAIN_REQUIRE(index_lse_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: index_lse must be FP32, got %s",
                   kDSAIndexerBwdDenseThd,
                   index_lse_);
    FTRAIN_REQUIRE(cu_seqlens_q_.data_type == FTRAIN_DATA_TYPE_INT32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens_q must be INT32, got %s",
                   kDSAIndexerBwdDenseThd,
                   cu_seqlens_q_);
    FTRAIN_REQUIRE(cu_seqlens_k_.data_type == FTRAIN_DATA_TYPE_INT32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens_k must be INT32, got %s",
                   kDSAIndexerBwdDenseThd,
                   cu_seqlens_k_);
    if (q_causal_offsets_ != nullptr) {
        FTRAIN_REQUIRE((*q_causal_offsets_).data_type == FTRAIN_DATA_TYPE_INT32,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: q_causal_offsets must be INT32, got %s",
                       kDSAIndexerBwdDenseThd,
                       (*q_causal_offsets_));
    }
    FTRAIN_REQUIRE(grad_index_score_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_index_score must be FP32, got %s",
                   kDSAIndexerBwdDenseThd,
                   grad_index_score_);

    FTRAIN_REQUIRE(grad_loss_.num_dims == 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_loss must be a scalar of rank zero, got %s",
                   kDSAIndexerBwdDenseThd,
                   grad_loss_);
    FTRAIN_REQUIRE(ratio_ > 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: ratio must be positive, got %lld",
                   kDSAIndexerBwdDenseThd,
                   static_cast<long long>(ratio_));
    FTRAIN_REQUIRE(ratio_ > 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: ratio must be positive, got %lld",
                   kDSAIndexerBwdDenseThd,
                   static_cast<long long>(ratio_));
    FTRAIN_REQUIRE(index_q_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: index_q must be (Tq,H,D), got %s",
                   kDSAIndexerBwdDenseThd,
                   index_q_);
    FTRAIN_REQUIRE(weights_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: weights must be (Tq,H), got %s",
                   kDSAIndexerBwdDenseThd,
                   weights_);
    FTRAIN_REQUIRE(index_k_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: index_k must be (Tk,D), got %s",
                   kDSAIndexerBwdDenseThd,
                   index_k_);
    FTRAIN_REQUIRE(attn_score_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: attn_score must be (Tq,max_seqlen_kv), got %s",
                   kDSAIndexerBwdDenseThd,
                   attn_score_);
    FTRAIN_REQUIRE(attn_l1norm_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: attn_l1norm must be (Tq), got %s",
                   kDSAIndexerBwdDenseThd,
                   attn_l1norm_);
    FTRAIN_REQUIRE(index_score_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: index_score must be (Tq,max_seqlen_kv), got %s",
                   kDSAIndexerBwdDenseThd,
                   index_score_);
    FTRAIN_REQUIRE(index_lse_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: index_lse must be (Tq), got %s",
                   kDSAIndexerBwdDenseThd,
                   index_lse_);
    FTRAIN_REQUIRE(cu_seqlens_q_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens_q must be (B+1), got %s",
                   kDSAIndexerBwdDenseThd,
                   cu_seqlens_q_);
    FTRAIN_REQUIRE(cu_seqlens_k_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens_k must be (B+1), got %s",
                   kDSAIndexerBwdDenseThd,
                   cu_seqlens_k_);
    FTRAIN_REQUIRE(q_causal_offsets_ == nullptr || (*q_causal_offsets_).num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: q_causal_offsets must be (B), got %s",
                   kDSAIndexerBwdDenseThd,
                   (*q_causal_offsets_));
    FTRAIN_REQUIRE(grad_index_score_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_index_score must be (Tq,max_seqlen_kv), got %s",
                   kDSAIndexerBwdDenseThd,
                   grad_index_score_);
    FTRAIN_REQUIRE(dq_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dq must be (Tq,H,D), got %s",
                   kDSAIndexerBwdDenseThd,
                   dq_);
    FTRAIN_REQUIRE(dw_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dw must be (Tq,H), got %s",
                   kDSAIndexerBwdDenseThd,
                   dw_);
    FTRAIN_REQUIRE(dk_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dk must be (Tk,D), got %s",
                   kDSAIndexerBwdDenseThd,
                   dk_);
    FTRAIN_REQUIRE(sameShape(grad_index_score_, index_score_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_index_score must have index_score's shape, got %s and %s",
                   kDSAIndexerBwdDenseThd,
                   grad_index_score_,
                   index_score_);
    FTRAIN_REQUIRE(sameShape(attn_score_, index_score_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: attn_score must have index_score's shape, got %s and %s",
                   kDSAIndexerBwdDenseThd,
                   attn_score_,
                   index_score_);
    FTRAIN_REQUIRE(static_cast<int64_t>(index_k_.dims[1]) == static_cast<int64_t>(index_q_.dims[2]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of index_k must equal dimension 2 of index_q, got %s and %s",
                   kDSAIndexerBwdDenseThd,
                   index_k_,
                   index_q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(index_score_.dims[0]) == static_cast<int64_t>(index_q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of index_score must equal dimension 0 of index_q, got %s and %s",
                   kDSAIndexerBwdDenseThd,
                   index_score_,
                   index_q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(attn_l1norm_.dims[0]) == static_cast<int64_t>(index_q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of attn_l1norm must equal dimension 0 of index_q, got %s and %s",
                   kDSAIndexerBwdDenseThd,
                   attn_l1norm_,
                   index_q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(index_lse_.dims[0]) == static_cast<int64_t>(index_q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of index_lse must equal dimension 0 of index_q, got %s and %s",
                   kDSAIndexerBwdDenseThd,
                   index_lse_,
                   index_q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(weights_.dims[0]) == static_cast<int64_t>(index_q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of weights must equal dimension 0 of index_q, got %s and %s",
                   kDSAIndexerBwdDenseThd,
                   weights_,
                   index_q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(weights_.dims[1]) == static_cast<int64_t>(index_q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of weights must equal dimension 1 of index_q, got %s and %s",
                   kDSAIndexerBwdDenseThd,
                   weights_,
                   index_q_);
    FTRAIN_REQUIRE(sameShape(dq_, index_q_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dq must have index_q's shape, got %s and %s",
                   kDSAIndexerBwdDenseThd,
                   dq_,
                   index_q_);
    FTRAIN_REQUIRE(sameShape(dw_, weights_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dw must have weights's shape, got %s and %s",
                   kDSAIndexerBwdDenseThd,
                   dw_,
                   weights_);
    FTRAIN_REQUIRE(sameShape(dk_, index_k_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dk must have index_k's shape, got %s and %s",
                   kDSAIndexerBwdDenseThd,
                   dk_,
                   index_k_);
    FTRAIN_REQUIRE(static_cast<int64_t>(cu_seqlens_q_.dims[0]) == static_cast<int64_t>(cu_seqlens_k_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of cu_seqlens_q must equal dimension 0 of cu_seqlens_k, got %s and %s",
                   kDSAIndexerBwdDenseThd,
                   cu_seqlens_q_,
                   cu_seqlens_k_);
    FTRAIN_REQUIRE(static_cast<int64_t>(cu_seqlens_q_.dims[0]) >= 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens_q must hold at least two entries",
                   kDSAIndexerBwdDenseThd);
    FTRAIN_REQUIRE(q_causal_offsets_ == nullptr ||
                       (q_causal_offsets_ == nullptr ? 0 : static_cast<int64_t>(q_causal_offsets_->dims[0])) ==
                           static_cast<int64_t>(cu_seqlens_q_.dims[0]) - 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an inconsistent dimension",
                   kDSAIndexerBwdDenseThd,
                   "q_causal_offsets");
    FTRAIN_REQUIRE(static_cast<int64_t>(attn_score_.dims[1]) != 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: the score row width must be positive",
                   kDSAIndexerBwdDenseThd);
    FTRAIN_REQUIRE(static_cast<int64_t>(attn_score_.dims[0]) == static_cast<int64_t>(index_q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of attn_score must equal dimension 0 of index_q, got %s and %s",
                   kDSAIndexerBwdDenseThd,
                   attn_score_,
                   index_q_);

    FTRAIN_REQUIRE(std::isfinite(sm_scale_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: sm_scale must be finite, got %g",
                   kDSAIndexerBwdDenseThd,
                   static_cast<double>(sm_scale_));
    FTRAIN_REQUIRE(std::isfinite(loss_coeff_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: loss_coeff must be finite, got %g",
                   kDSAIndexerBwdDenseThd,
                   static_cast<double>(loss_coeff_));
}

bool IndexerBwdDenseThdProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    if (ratio_ > limit) { return false; }
    for (const FTrainTensor* tensor : {&index_q_,
                                       &weights_,
                                       &index_k_,
                                       &attn_score_,
                                       &attn_l1norm_,
                                       &index_score_,
                                       &index_lse_,
                                       &cu_seqlens_q_,
                                       &cu_seqlens_k_,
                                       q_causal_offsets_,
                                       &grad_index_score_,
                                       &dq_,
                                       &dw_,
                                       &dk_,
                                       &grad_loss_}) {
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
FTrainDataType computeType(const IndexerBwdDenseThdProblem& problem) {
    const FTrainDataType first = problem.getIndexQDataType();
    if (first == problem.getWeightsDataType() && first == problem.getIndexKDataType() &&
        (first == FTRAIN_DATA_TYPE_BF16 || first == FTRAIN_DATA_TYPE_FP16)) {
        return first;
    }
    return FTRAIN_DATA_TYPE_FP32;
}

// The Meta of an implementation of the THD indexer backward: the entry points a Plan takes it through.
struct IndexerBwdDenseThdPrimMeta final {
    bool (*isApplicable)(const IndexerBwdDenseThdProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const IndexerBwdDenseThdProblem& problem);
};

// The Meta of TImpl, an implementation of the THD indexer backward: it has a static isApplicable(const
// IndexerBwdDenseThdProblem&) and a constructor from const IndexerBwdDenseThdProblem&.
template<typename TImpl>
IndexerBwdDenseThdPrimMeta makeIndexerBwdDenseThdPrimMeta() {
    return IndexerBwdDenseThdPrimMeta{
        [](const IndexerBwdDenseThdProblem& problem) { return TImpl::isApplicable(problem); },
        [](const IndexerBwdDenseThdProblem& problem) -> std::unique_ptr<Primitive> {
            return std::make_unique<TImpl>(problem);
        }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerIndexerBwdDenseThdPrim(std::map<std::string, IndexerBwdDenseThdPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeIndexerBwdDenseThdPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "DSAIndexerBwdDenseThd: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the THD indexer backward, in develop's registration order.
std::map<std::string, IndexerBwdDenseThdPrimMeta> registerAllPrims() {
    std::map<std::string, IndexerBwdDenseThdPrimMeta> result;
    registerIndexerBwdDenseThdPrim<Bf16IndexerBwdDenseThd>(result);
    registerIndexerBwdDenseThdPrim<Bf16IndexerBwdDenseThdOrdered>(result);
    registerIndexerBwdDenseThdPrim<Bf16IndexerBwdDenseThdShortWide>(result);
    registerIndexerBwdDenseThdPrim<Bf16IndexerBwdDenseThdTwoWavePair>(result);
    registerIndexerBwdDenseThdPrim<Bf16IndexerBwdDenseThdTwoWave>(result);
    registerIndexerBwdDenseThdPrim<Fp32IndexerBwdDenseThd>(result);
    registerIndexerBwdDenseThdPrim<Fp16IndexerBwdDenseThd>(result);
    registerIndexerBwdDenseThdPrim<MixedFp32IndexerBwdDenseThd>(result);
    registerIndexerBwdDenseThdPrim<Bf16IndexerBwdDenseThdWide>(result);
    registerIndexerBwdDenseThdPrim<Bf16IndexerBwdDenseThdWideOrdered>(result);
    registerIndexerBwdDenseThdPrim<Fp16IndexerBwdDenseThdWide>(result);
    registerIndexerBwdDenseThdPrim<Fp16IndexerBwdDenseThdWideOrdered>(result);
    registerIndexerBwdDenseThdPrim<Fp32IndexerBwdDenseThdWide>(result);
    registerIndexerBwdDenseThdPrim<Fp32IndexerBwdDenseThdWideOrdered>(result);
    registerIndexerBwdDenseThdPrim<MixedFp32IndexerBwdDenseThdWide>(result);
    registerIndexerBwdDenseThdPrim<MixedFp32IndexerBwdDenseThdWideOrdered>(result);
    return result;
}

// Every registered implementation of the THD indexer backward by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, IndexerBwdDenseThdPrimMeta> all_prims = registerAllPrims();

// develop's IndexerBwdDenseThdRegistrationOrderFinder::findCandidates: the registered names of the call's dtype chain,
// its preferred implementation first.
std::vector<std::string> findCandidates(const IndexerBwdDenseThdProblem& problem) {
    const char* base = nullptr;
    switch (computeType(problem)) {
        case FTRAIN_DATA_TYPE_BF16: base = "Bf16IndexerBwdDenseThd"; break;
        case FTRAIN_DATA_TYPE_FP16: base = "Fp16IndexerBwdDenseThd"; break;
        case FTRAIN_DATA_TYPE_FP32:
            base = (problem.getIndexQDataType() != problem.getIndexKDataType() ||
                    problem.getIndexQDataType() != problem.getWeightsDataType())
                       ? "MixedFp32IndexerBwdDenseThd"
                       : "Fp32IndexerBwdDenseThd";
            break;
        default: return {};
    }
    const auto wide           = std::string(base) + (problem.usesOrderedBackward() ? "WideOrdered" : "Wide");
    const auto alternate_wide = std::string(base) + (problem.usesOrderedBackward() ? "Wide" : "WideOrdered");
    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return {wide, base, alternate_wide}; }
    const bool short_wide = problem.isShortWideGeometry() && supportsArchitecture(problem.getDevice().arch);
    const auto preferred  = (problem.getHeads() == 64 && problem.getHeadDim() == 128 && problem.getRatio() > 0 &&
                            (problem.getTotalQ() >= 512 || (short_wide && !problem.usesOrderedBackward())))
                                ? std::string("TwoWave")
                                : std::string("");
    std::vector<std::string> candidates{std::string(base) + preferred};
    if (problem.usesOrderedBackward()) candidates.insert(candidates.begin(), "Bf16IndexerBwdDenseThdOrdered");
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
        if (problem.getRatio() > 1 && problem.getRatio() % 2 == 0 && problem.getNumSequences() == 1)
            return name + "Pair";
        return name;
    };
    if (short_wide) append("Bf16IndexerBwdDenseThdShortWide");
    // Preserve the native BF16 two-wave and short-wide routes.
    if (problem.usesOrderedBackward())
        append("Bf16IndexerBwdDenseThdOrdered");
    else if (preferred == "TwoWave")
        append(resolve(algorithms.front()));
    append(wide);
    for (const auto& algorithm : algorithms) append(resolve(algorithm));
    append(std::string(base) + "TwoWave");
    append(std::string(base) + "TwoWavePair");

    append(alternate_wide);
    return candidates;
}

void findHandSelectedPrims(std::vector<const char*>& names, const IndexerBwdDenseThdProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const IndexerBwdDenseThdProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace dsa
}  // namespace ftrain

FTrainDSAIndexerBwdDenseThdPlanStruct::FTrainDSAIndexerBwdDenseThdPlanStruct(
    const FTrainDSAIndexerBwdDenseThdArgs& args) {
    const ftrain::dsa::IndexerBwdDenseThdProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::dsa::GenericIndexerBwdDenseThd::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "DSAIndexerBwdDenseThd: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::dsa::GenericIndexerBwdDenseThd::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::dsa::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::dsa::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::dsa::GenericIndexerBwdDenseThd>(problem));
    for (const char* name : names) {
        const auto found = ftrain::dsa::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::dsa::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "DSAIndexerBwdDenseThd: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
