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
#include "flash_train/dsa/sparse_attn_fwd_indexer.hpp"
#include "flash_train/dsa/sparse_attn_fwd_indexer/bf16_sparse_attn_fwd_indexer.hpp"
#include "flash_train/dsa/sparse_attn_fwd_indexer/fp16_sparse_attn_fwd_indexer.hpp"
#include "flash_train/dsa/sparse_attn_fwd_indexer/fp32_sparse_attn_fwd_indexer.hpp"
#include "flash_train/dsa/sparse_attn_fwd_indexer/mixed_fp32_sparse_attn_fwd_indexer.hpp"
#include "flash_train/dsa/sparse_attn_fwd_indexer/generic_sparse_attn_fwd_indexer.hpp"

namespace {

// The sparse attention forward with indexer outputs's name: at the head of its messages.
constexpr const char* kDSASparseAttnFwdIndexer = "DSASparseAttnFwdIndexer";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(
                FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kDSASparseAttnFwdIndexer, name);
        }
        bytes *= dim;
    }
}

}  // namespace

namespace ftrain {
namespace dsa {

SparseAttnFwdIndexerProblem::SparseAttnFwdIndexerProblem(const FTrainDSASparseAttnFwdIndexerArgs& args,
                                                         const Device& device, const Restrictions& restrictions)
    : q_(args.q), kv_(args.kv), attn_sink_(args.attn_sink), topk_indices_(args.topk_indices),
      topk_length_(args.topk_length), out_(args.out), max_logits_(args.max_logits), lse_(args.lse),
      lse_indexer_(args.lse_indexer), softmax_scale_(args.softmax_scale), indexer_topk_(args.indexer_topk),
      device_(device), restrictions_(restrictions) {
    const FTrainTensor* const tensors[9] = {
        &q_, &kv_, &attn_sink_, &topk_indices_, topk_length_, &out_, &max_logits_, &lse_, &lse_indexer_};
    const char* const names[9] = {
        "q", "kv", "attn_sink", "topk_indices", "topk_length", "out", "max_logits", "lse", "lse_indexer"};
    for (std::size_t index = 0; index < 9; ++index) {
        if (tensors[index] == nullptr) { continue; }
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kDSASparseAttnFwdIndexer,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kDSASparseAttnFwdIndexer,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    FTRAIN_REQUIRE(attn_sink_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: attn_sink must be FP32, got %s",
                   kDSASparseAttnFwdIndexer,
                   attn_sink_);
    FTRAIN_REQUIRE(topk_indices_.data_type == FTRAIN_DATA_TYPE_INT32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: topk_indices must be INT32, got %s",
                   kDSASparseAttnFwdIndexer,
                   topk_indices_);
    if (topk_length_ != nullptr) {
        FTRAIN_REQUIRE((*topk_length_).data_type == FTRAIN_DATA_TYPE_INT32,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: topk_length must be INT32, got %s",
                       kDSASparseAttnFwdIndexer,
                       (*topk_length_));
    }
    FTRAIN_REQUIRE(max_logits_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: max_logits must be FP32, got %s",
                   kDSASparseAttnFwdIndexer,
                   max_logits_);
    FTRAIN_REQUIRE(lse_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: lse must be FP32, got %s",
                   kDSASparseAttnFwdIndexer,
                   lse_);
    FTRAIN_REQUIRE(lse_indexer_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: lse_indexer must be FP32, got %s",
                   kDSASparseAttnFwdIndexer,
                   lse_indexer_);

    FTRAIN_REQUIRE(q_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: q must be (Tq,Hq,D), got %s",
                   kDSASparseAttnFwdIndexer,
                   q_);
    FTRAIN_REQUIRE(kv_.num_dims == 2 || kv_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: kv must be (Tk,D), got %s",
                   kDSASparseAttnFwdIndexer,
                   kv_);
    FTRAIN_REQUIRE(attn_sink_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: attn_sink must be (Hq), got %s",
                   kDSASparseAttnFwdIndexer,
                   attn_sink_);
    FTRAIN_REQUIRE(topk_indices_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: topk_indices must be (Tq,K), got %s",
                   kDSASparseAttnFwdIndexer,
                   topk_indices_);
    FTRAIN_REQUIRE(topk_length_ == nullptr || (*topk_length_).num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: topk_length must be (Tq), got %s",
                   kDSASparseAttnFwdIndexer,
                   (*topk_length_));
    FTRAIN_REQUIRE(out_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: out must be (Tq,Hq,Dv), got %s",
                   kDSASparseAttnFwdIndexer,
                   out_);
    FTRAIN_REQUIRE(max_logits_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: max_logits must be (Tq,Hq), got %s",
                   kDSASparseAttnFwdIndexer,
                   max_logits_);
    FTRAIN_REQUIRE(lse_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: lse must be (Tq,Hq), got %s",
                   kDSASparseAttnFwdIndexer,
                   lse_);
    FTRAIN_REQUIRE(lse_indexer_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: lse_indexer must be (Tq,Hq), got %s",
                   kDSASparseAttnFwdIndexer,
                   lse_indexer_);
    FTRAIN_REQUIRE(static_cast<int64_t>(kv_.dims[kv_.num_dims - 1]) == static_cast<int64_t>(q_.dims[2]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an inconsistent dimension",
                   kDSASparseAttnFwdIndexer,
                   "kv");
    FTRAIN_REQUIRE(static_cast<int64_t>(out_.dims[0]) == static_cast<int64_t>(q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of out must equal dimension 0 of q, got %s and %s",
                   kDSASparseAttnFwdIndexer,
                   out_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(out_.dims[1]) == static_cast<int64_t>(q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of out must equal dimension 1 of q, got %s and %s",
                   kDSASparseAttnFwdIndexer,
                   out_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(max_logits_.dims[0]) == static_cast<int64_t>(q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of max_logits must equal dimension 0 of q, got %s and %s",
                   kDSASparseAttnFwdIndexer,
                   max_logits_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(max_logits_.dims[1]) == static_cast<int64_t>(q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of max_logits must equal dimension 1 of q, got %s and %s",
                   kDSASparseAttnFwdIndexer,
                   max_logits_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(lse_.dims[0]) == static_cast<int64_t>(q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of lse must equal dimension 0 of q, got %s and %s",
                   kDSASparseAttnFwdIndexer,
                   lse_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(lse_.dims[1]) == static_cast<int64_t>(q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of lse must equal dimension 1 of q, got %s and %s",
                   kDSASparseAttnFwdIndexer,
                   lse_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(lse_indexer_.dims[0]) == static_cast<int64_t>(q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of lse_indexer must equal dimension 0 of q, got %s and %s",
                   kDSASparseAttnFwdIndexer,
                   lse_indexer_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(lse_indexer_.dims[1]) == static_cast<int64_t>(q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of lse_indexer must equal dimension 1 of q, got %s and %s",
                   kDSASparseAttnFwdIndexer,
                   lse_indexer_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(attn_sink_.dims[0]) == static_cast<int64_t>(q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of attn_sink must equal dimension 1 of q, got %s and %s",
                   kDSASparseAttnFwdIndexer,
                   attn_sink_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(topk_indices_.dims[0]) == static_cast<int64_t>(q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of topk_indices must equal dimension 0 of q, got %s and %s",
                   kDSASparseAttnFwdIndexer,
                   topk_indices_,
                   q_);
    FTRAIN_REQUIRE(
        topk_length_ == nullptr || (topk_length_ == nullptr ? 0 : static_cast<int64_t>(topk_length_->dims[0])) ==
                                       static_cast<int64_t>(q_.dims[0]),
        FTRAIN_STATUS_INVALID_ARGUMENT,
        "%s: dimension 0 of topk_length must equal dimension 0 of q, got %s and %s",
        kDSASparseAttnFwdIndexer,
        (*topk_length_),
        q_);

    FTRAIN_REQUIRE(std::isfinite(softmax_scale_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: softmax_scale must be finite, got %g",
                   kDSASparseAttnFwdIndexer,
                   static_cast<double>(softmax_scale_));
}

bool SparseAttnFwdIndexerProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    if (indexer_topk_ > limit) { return false; }
    for (const FTrainTensor* tensor :
         {&q_, &kv_, &attn_sink_, &topk_indices_, topk_length_, &out_, &max_logits_, &lse_, &lse_indexer_}) {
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
FTrainDataType computeType(const SparseAttnFwdIndexerProblem& problem) {
    const FTrainDataType first = problem.getQueryDataType();
    if (first == problem.getKvDataType() && (first == FTRAIN_DATA_TYPE_BF16 || first == FTRAIN_DATA_TYPE_FP16)) {
        return first;
    }
    return FTRAIN_DATA_TYPE_FP32;
}

// The Meta of an implementation of the sparse attention forward with indexer outputs: the entry points a Plan takes it
// through.
struct SparseAttnFwdIndexerPrimMeta final {
    bool (*isApplicable)(const SparseAttnFwdIndexerProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const SparseAttnFwdIndexerProblem& problem);
};

// The Meta of TImpl, an implementation of the sparse attention forward with indexer outputs: it has a static
// isApplicable(const SparseAttnFwdIndexerProblem&) and a constructor from const SparseAttnFwdIndexerProblem&.
template<typename TImpl>
SparseAttnFwdIndexerPrimMeta makeSparseAttnFwdIndexerPrimMeta() {
    return SparseAttnFwdIndexerPrimMeta{
        [](const SparseAttnFwdIndexerProblem& problem) { return TImpl::isApplicable(problem); },
        [](const SparseAttnFwdIndexerProblem& problem) -> std::unique_ptr<Primitive> {
            return std::make_unique<TImpl>(problem);
        }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerSparseAttnFwdIndexerPrim(std::map<std::string, SparseAttnFwdIndexerPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeSparseAttnFwdIndexerPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "DSASparseAttnFwdIndexer: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the sparse attention forward with indexer outputs, in develop's registration order.
std::map<std::string, SparseAttnFwdIndexerPrimMeta> registerAllPrims() {
    std::map<std::string, SparseAttnFwdIndexerPrimMeta> result;
    registerSparseAttnFwdIndexerPrim<Bf16SparseAttnFwdIndexer>(result);
    registerSparseAttnFwdIndexerPrim<Bf16SparseAttnFwdIndexerTileIndex>(result);
    registerSparseAttnFwdIndexerPrim<Bf16SparseAttnFwdIndexerWindow640>(result);
    registerSparseAttnFwdIndexerPrim<Bf16SparseAttnFwdIndexerMla64>(result);
    registerSparseAttnFwdIndexerPrim<Bf16SparseAttnFwdIndexerMlaMasked>(result);
    registerSparseAttnFwdIndexerPrim<Bf16SparseAttnFwdIndexerMlaTail160>(result);
    registerSparseAttnFwdIndexerPrim<Bf16SparseAttnFwdIndexerMlaTail256>(result);
    registerSparseAttnFwdIndexerPrim<Bf16SparseAttnFwdIndexerMlaPartial2>(result);
    registerSparseAttnFwdIndexerPrim<Bf16SparseAttnFwdIndexerMlaPartial4>(result);
    registerSparseAttnFwdIndexerPrim<Fp32SparseAttnFwdIndexer>(result);
    registerSparseAttnFwdIndexerPrim<Fp16SparseAttnFwdIndexer>(result);
    registerSparseAttnFwdIndexerPrim<MixedFp32SparseAttnFwdIndexer>(result);
    return result;
}

// Every registered implementation of the sparse attention forward with indexer outputs by name, in name order,
// registered as the program starts; the generic one is not registered.
const std::map<std::string, SparseAttnFwdIndexerPrimMeta> all_prims = registerAllPrims();

// develop's SparseAttnFwdIndexerRegistrationOrderFinder::findCandidates: the registered names of the call's dtype
// chain, its preferred implementation first.
std::vector<std::string> findCandidates(const SparseAttnFwdIndexerProblem& problem) {
    const char* base = nullptr;
    switch (computeType(problem)) {
        case FTRAIN_DATA_TYPE_BF16: base = "Bf16SparseAttnFwdIndexer"; break;
        case FTRAIN_DATA_TYPE_FP16: base = "Fp16SparseAttnFwdIndexer"; break;
        case FTRAIN_DATA_TYPE_FP32:
            base = (problem.getQueryDataType() != problem.getKvDataType()) ? "MixedFp32SparseAttnFwdIndexer"
                                                                           : "Fp32SparseAttnFwdIndexer";
            break;
        default: return {};
    }
    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return {base}; }
    std::string partial_alternative;
    const auto preferred = [&] {
        // Use the gfx938-measured threshold for both length-port modes.
        // Device/ISA support remains the primitive's responsibility.
        const auto heads          = problem.getHeads();
        const auto width          = problem.getHeadDim();
        const auto keys           = problem.getSelectionWidth();
        const bool fixed_k2k      = keys == 2048 || keys == 2051;
        const bool aligned_prefix = (problem.getIndexerTopk() % 64) == 0;
        if ((heads == 8 || heads == 16 || heads == 32) && width == 576 && keys == 2051 && aligned_prefix &&
            (problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")) {
            return std::string("MlaPartial2");
        }
        if (heads > 0 && heads < 64 && width == 576 && keys == 2048) {
            if (problem.getHeads() == 8 || problem.getHeads() == 16 || problem.getHeads() == 32) {
                const bool four_waves = problem.getTokens() <= 72;
                partial_alternative   = four_waves ? "MlaPartial2" : "MlaPartial4";
                return four_waves ? std::string("MlaPartial4") : std::string("MlaPartial2");
            }
            return std::string("MlaPartial4");
        }
        if ((problem.getHeads() == 8 || problem.getHeads() == 16 || problem.getHeads() == 32) &&
            problem.getHeadDim() == 512 &&
            (problem.getSelectionWidth() == 2048 || problem.getSelectionWidth() == 2051)) {
            return std::string("MlaPartial2");
        }
        if (problem.getTokens() < 1024 &&
            !(fixed_k2k && aligned_prefix && (heads == 64 || heads == 128) && (width == 512 || width == 576) &&
              (problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938"))) {
            return std::string("");
        }
        if ((problem.getHeads() == 64 || problem.getHeads() == 128) && problem.getHeadDim() == 512 &&
            problem.getSelectionWidth() == 160) {
            return std::string("MlaTail160");
        }
        if ((problem.getHeads() == 64 || problem.getHeads() == 128) && problem.getHeadDim() == 512 &&
            problem.getSelectionWidth() == 256 && problem.getTopkLengthMemory() == nullptr) {
            return std::string("MlaTail256");
        }
        if ((problem.getHeads() == 64 || problem.getHeads() == 128) && problem.getHeadDim() == 512 &&
            (problem.getSelectionWidth() == 1024 || problem.getSelectionWidth() == 1152 ||
             (problem.getSelectionWidth() == 2048 || problem.getSelectionWidth() == 2051))) {
            return std::string("MlaMasked");
        }
        if ((problem.getHeads() == 64 || problem.getHeads() == 128) &&
            ((problem.getHeadDim() == 512 &&
              (problem.getSelectionWidth() == 128 || problem.getSelectionWidth() == 256 ||
               problem.getSelectionWidth() == 512 || problem.getSelectionWidth() == 640 ||
               problem.getSelectionWidth() == 1024 || problem.getSelectionWidth() == 1152 ||
               problem.getSelectionWidth() == 2048)) ||
             (width == 576 &&
              (keys == 2048 || (keys == 2051 && aligned_prefix &&
                                (problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")))))) {
            return std::string("Mla64");
        }
        return std::string("");
    }();
    std::string schedule = preferred;
    if (preferred.empty()) {
        if (problem.getHeadDim() == 512 && problem.getSelectionWidth() == 640 && problem.getIndexerTopk() == 512) {
            schedule = "Window640";
        } else if ((problem.getHeadDim() == 512 &&
                    (problem.getSelectionWidth() == 1024 || problem.getSelectionWidth() == 1152)) ||
                   (problem.getHeadDim() == 576 && problem.getSelectionWidth() == 2048)) {
            schedule = "TileIndex";
        }
    }
    std::vector<std::string> candidates{std::string(base) + schedule};
    if (schedule != preferred) candidates.emplace_back(std::string(base) + preferred);
    if (!partial_alternative.empty()) candidates.emplace_back(std::string(base) + partial_alternative);
    for (const char* suffix : {"",
                               "Mla64",
                               "MlaMasked",
                               "MlaTail160",
                               "MlaTail256",
                               "MlaPartial2",
                               "MlaPartial4",
                               "TileIndex",
                               "Window640"}) {
        if (preferred != suffix && schedule != suffix &&
            (partial_alternative.empty() || partial_alternative != suffix)) {
            candidates.emplace_back(std::string(base) + suffix);
        }
    }
    return candidates;
}

void findHandSelectedPrims(std::vector<const char*>& names, const SparseAttnFwdIndexerProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const SparseAttnFwdIndexerProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace dsa
}  // namespace ftrain

FTrainDSASparseAttnFwdIndexerPlanStruct::FTrainDSASparseAttnFwdIndexerPlanStruct(
    const FTrainDSASparseAttnFwdIndexerArgs& args) {
    const ftrain::dsa::SparseAttnFwdIndexerProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::dsa::GenericSparseAttnFwdIndexer::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "DSASparseAttnFwdIndexer: generic implementation %s does not support problem, tell develop to "
                   "update " "generic implementation",
                   ftrain::dsa::GenericSparseAttnFwdIndexer::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::dsa::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::dsa::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::dsa::GenericSparseAttnFwdIndexer>(problem));
    for (const char* name : names) {
        const auto found = ftrain::dsa::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::dsa::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "DSASparseAttnFwdIndexer: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
