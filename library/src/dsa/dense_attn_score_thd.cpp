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
#include "flash_train/dsa/dense_attn_score_thd.hpp"
#include "flash_train/dsa/dense_attn_score_thd/bf16_dense_attn_score_thd.hpp"
#include "flash_train/dsa/dense_attn_score_thd/fp16_dense_attn_score_thd.hpp"
#include "flash_train/dsa/dense_attn_score_thd/fp32_dense_attn_score_thd.hpp"
#include "flash_train/dsa/dense_attn_score_thd/mixed_fp32_dense_attn_score_thd.hpp"
#include "flash_train/dsa/dense_attn_score_thd/generic_dense_attn_score_thd.hpp"

namespace {

// The THD dense attention score's name: at the head of its messages.
constexpr const char* kDSADenseAttnScoreThd = "DSADenseAttnScoreThd";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(
                FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kDSADenseAttnScoreThd, name);
        }
        bytes *= dim;
    }
}

}  // namespace

namespace ftrain {
namespace dsa {

DenseAttnScoreThdProblem::DenseAttnScoreThdProblem(const FTrainDSADenseAttnScoreThdArgs& args, const Device& device,
                                                   const Restrictions& restrictions)
    : q_(args.q), k_(args.k), lse_(args.lse), out_(args.out), denom_(args.denom), cu_seqlens_q_(args.cu_seqlens_q),
      cu_seqlens_kv_(args.cu_seqlens_kv), q_causal_offsets_(args.q_causal_offsets), ratio_(args.ratio),
      softmax_scale_(args.softmax_scale), max_seqlen_kv_(args.max_seqlen_kv), device_(device),
      restrictions_(restrictions) {
    const FTrainTensor* const tensors[8] = {
        &q_, &k_, &lse_, &out_, &denom_, &cu_seqlens_q_, &cu_seqlens_kv_, q_causal_offsets_};
    const char* const names[8] = {"q", "k", "lse", "out", "denom", "cu_seqlens_q", "cu_seqlens_kv", "q_causal_offsets"};
    for (std::size_t index = 0; index < 8; ++index) {
        if (tensors[index] == nullptr) { continue; }
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kDSADenseAttnScoreThd,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kDSADenseAttnScoreThd,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    FTRAIN_REQUIRE(lse_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: lse must be FP32, got %s",
                   kDSADenseAttnScoreThd,
                   lse_);
    FTRAIN_REQUIRE(out_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: out must be FP32, got %s",
                   kDSADenseAttnScoreThd,
                   out_);
    FTRAIN_REQUIRE(denom_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: denom must be FP32, got %s",
                   kDSADenseAttnScoreThd,
                   denom_);
    FTRAIN_REQUIRE(cu_seqlens_q_.data_type == FTRAIN_DATA_TYPE_INT32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens_q must be INT32, got %s",
                   kDSADenseAttnScoreThd,
                   cu_seqlens_q_);
    FTRAIN_REQUIRE(cu_seqlens_kv_.data_type == FTRAIN_DATA_TYPE_INT32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens_kv must be INT32, got %s",
                   kDSADenseAttnScoreThd,
                   cu_seqlens_kv_);
    if (q_causal_offsets_ != nullptr) {
        FTRAIN_REQUIRE((*q_causal_offsets_).data_type == FTRAIN_DATA_TYPE_INT32,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: q_causal_offsets must be INT32, got %s",
                       kDSADenseAttnScoreThd,
                       (*q_causal_offsets_));
    }

    FTRAIN_REQUIRE(ratio_ > 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: ratio must be positive, got %lld",
                   kDSADenseAttnScoreThd,
                   static_cast<long long>(ratio_));
    FTRAIN_REQUIRE(
        q_.num_dims == 3, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: q must be (Tq,Hq,D), got %s", kDSADenseAttnScoreThd, q_);
    FTRAIN_REQUIRE(
        k_.num_dims == 3, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: k must be (Tk,1,D), got %s", kDSADenseAttnScoreThd, k_);
    FTRAIN_REQUIRE(lse_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: lse must be (Tq,Hq), got %s",
                   kDSADenseAttnScoreThd,
                   lse_);
    FTRAIN_REQUIRE(cu_seqlens_q_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens_q must be (B+1), got %s",
                   kDSADenseAttnScoreThd,
                   cu_seqlens_q_);
    FTRAIN_REQUIRE(cu_seqlens_kv_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens_kv must be (B+1), got %s",
                   kDSADenseAttnScoreThd,
                   cu_seqlens_kv_);
    FTRAIN_REQUIRE(q_causal_offsets_ == nullptr || (*q_causal_offsets_).num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: q_causal_offsets must be (B), got %s",
                   kDSADenseAttnScoreThd,
                   (*q_causal_offsets_));
    FTRAIN_REQUIRE(out_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: out must be (Tq,max_seqlen_kv), got %s",
                   kDSADenseAttnScoreThd,
                   out_);
    FTRAIN_REQUIRE(denom_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: denom must be (Tq), got %s",
                   kDSADenseAttnScoreThd,
                   denom_);
    FTRAIN_REQUIRE(static_cast<int64_t>(k_.dims[2]) == static_cast<int64_t>(q_.dims[2]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of k must equal dimension 2 of q, got %s and %s",
                   kDSADenseAttnScoreThd,
                   k_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(lse_.dims[0]) == static_cast<int64_t>(q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of lse must equal dimension 0 of q, got %s and %s",
                   kDSADenseAttnScoreThd,
                   lse_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(lse_.dims[1]) == static_cast<int64_t>(q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of lse must equal dimension 1 of q, got %s and %s",
                   kDSADenseAttnScoreThd,
                   lse_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(out_.dims[0]) == static_cast<int64_t>(q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of out must equal dimension 0 of q, got %s and %s",
                   kDSADenseAttnScoreThd,
                   out_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(out_.dims[0]) == static_cast<int64_t>(denom_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of out must equal dimension 0 of denom, got %s and %s",
                   kDSADenseAttnScoreThd,
                   out_,
                   denom_);
    FTRAIN_REQUIRE(static_cast<int64_t>(out_.dims[1]) == max_seqlen_kv_,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of out must be max_seqlen_kv, got %s and %lld",
                   kDSADenseAttnScoreThd,
                   out_,
                   static_cast<long long>(max_seqlen_kv_));
    FTRAIN_REQUIRE(static_cast<int64_t>(cu_seqlens_q_.dims[0]) == static_cast<int64_t>(cu_seqlens_kv_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of cu_seqlens_q must equal dimension 0 of cu_seqlens_kv, got %s and %s",
                   kDSADenseAttnScoreThd,
                   cu_seqlens_q_,
                   cu_seqlens_kv_);
    FTRAIN_REQUIRE(static_cast<int64_t>(cu_seqlens_q_.dims[0]) >= 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens_q must hold at least two entries",
                   kDSADenseAttnScoreThd);
    FTRAIN_REQUIRE(q_causal_offsets_ == nullptr ||
                       (q_causal_offsets_ == nullptr ? 0 : static_cast<int64_t>(q_causal_offsets_->dims[0])) ==
                           static_cast<int64_t>(cu_seqlens_q_.dims[0]) - 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an inconsistent dimension",
                   kDSADenseAttnScoreThd,
                   "q_causal_offsets");
    FTRAIN_REQUIRE(max_seqlen_kv_ > 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: max_seqlen_kv must be positive, got %lld",
                   kDSADenseAttnScoreThd,
                   static_cast<long long>(max_seqlen_kv_));

    FTRAIN_REQUIRE(k_.dims[1] == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: k must have a single KV head, got %s",
                   kDSADenseAttnScoreThd,
                   k_);

    FTRAIN_REQUIRE(std::isfinite(softmax_scale_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: softmax_scale must be finite, got %g",
                   kDSADenseAttnScoreThd,
                   static_cast<double>(softmax_scale_));
}

bool DenseAttnScoreThdProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    if (ratio_ > limit) { return false; }
    if (max_seqlen_kv_ > limit) { return false; }
    for (const FTrainTensor* tensor :
         {&q_, &k_, &lse_, &out_, &denom_, &cu_seqlens_q_, &cu_seqlens_kv_, q_causal_offsets_}) {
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
FTrainDataType computeType(const DenseAttnScoreThdProblem& problem) {
    const FTrainDataType first = problem.getQueryDataType();
    if (first == problem.getKeyDataType() && (first == FTRAIN_DATA_TYPE_BF16 || first == FTRAIN_DATA_TYPE_FP16)) {
        return first;
    }
    return FTRAIN_DATA_TYPE_FP32;
}

// The Meta of an implementation of the THD dense attention score: the entry points a Plan takes it through.
struct DenseAttnScoreThdPrimMeta final {
    bool (*isApplicable)(const DenseAttnScoreThdProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const DenseAttnScoreThdProblem& problem);
};

// The Meta of TImpl, an implementation of the THD dense attention score: it has a static isApplicable(const
// DenseAttnScoreThdProblem&) and a constructor from const DenseAttnScoreThdProblem&.
template<typename TImpl>
DenseAttnScoreThdPrimMeta makeDenseAttnScoreThdPrimMeta() {
    return DenseAttnScoreThdPrimMeta{
        [](const DenseAttnScoreThdProblem& problem) { return TImpl::isApplicable(problem); },
        [](const DenseAttnScoreThdProblem& problem) -> std::unique_ptr<Primitive> {
            return std::make_unique<TImpl>(problem);
        }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerDenseAttnScoreThdPrim(std::map<std::string, DenseAttnScoreThdPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeDenseAttnScoreThdPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "DSADenseAttnScoreThd: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the THD dense attention score, in develop's registration order.
std::map<std::string, DenseAttnScoreThdPrimMeta> registerAllPrims() {
    std::map<std::string, DenseAttnScoreThdPrimMeta> result;
    registerDenseAttnScoreThdPrim<Bf16DenseAttnScoreThd>(result);
    registerDenseAttnScoreThdPrim<Bf16DenseAttnScoreThdRingTeacher>(result);
    registerDenseAttnScoreThdPrim<Bf16DenseAttnScoreThdRingTeacherBpermute>(result);
    registerDenseAttnScoreThdPrim<Fp32DenseAttnScoreThd>(result);
    registerDenseAttnScoreThdPrim<Fp16DenseAttnScoreThd>(result);
    registerDenseAttnScoreThdPrim<MixedFp32DenseAttnScoreThd>(result);
    return result;
}

// Every registered implementation of the THD dense attention score by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, DenseAttnScoreThdPrimMeta> all_prims = registerAllPrims();

// develop's DenseAttnScoreThdRegistrationOrderFinder::findCandidates: the registered names of the call's dtype chain,
// its preferred implementation first.
std::vector<std::string> findCandidates(const DenseAttnScoreThdProblem& problem) {
    const char* base = nullptr;
    switch (computeType(problem)) {
        case FTRAIN_DATA_TYPE_BF16: base = "Bf16DenseAttnScoreThd"; break;
        case FTRAIN_DATA_TYPE_FP16: base = "Fp16DenseAttnScoreThd"; break;
        case FTRAIN_DATA_TYPE_FP32:
            base = (problem.getQueryDataType() != problem.getKeyDataType()) ? "MixedFp32DenseAttnScoreThd"
                                                                            : "Fp32DenseAttnScoreThd";
            break;
        default: return {};
    }
    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return {base}; }
    auto preferred = ((problem.getHeadDim() == 512 || problem.getHeadDim() == 576) &&
                      (problem.getQueryHeads() == 16 || problem.getQueryHeads() == 32 ||
                       problem.getQueryHeads() == 64 || problem.getQueryHeads() == 128))
                         ? std::string("RingTeacher")
                         : std::string("");
    // Use the gfx938-measured order for H64/D512, including ragged
    // segments and tail tiles. Primitives retain device support checks.
    if (problem.getQueryHeads() == 64 && problem.getHeadDim() == 512) {
        return {std::string(base) + "RingTeacherBpermute", std::string(base) + "RingTeacher", base};
    }
    std::vector<std::string> candidates{std::string(base) + preferred};
    for (const char* suffix : {"RingTeacherBpermute", "", "RingTeacher"}) {
        if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
    }
    return candidates;
}

void findHandSelectedPrims(std::vector<const char*>& names, const DenseAttnScoreThdProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const DenseAttnScoreThdProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace dsa
}  // namespace ftrain

FTrainDSADenseAttnScoreThdPlanStruct::FTrainDSADenseAttnScoreThdPlanStruct(const FTrainDSADenseAttnScoreThdArgs& args) {
    const ftrain::dsa::DenseAttnScoreThdProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::dsa::GenericDenseAttnScoreThd::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "DSADenseAttnScoreThd: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::dsa::GenericDenseAttnScoreThd::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::dsa::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::dsa::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::dsa::GenericDenseAttnScoreThd>(problem));
    for (const char* name : names) {
        const auto found = ftrain::dsa::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::dsa::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "DSADenseAttnScoreThd: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
