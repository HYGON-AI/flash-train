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
#include "flash_train/dsa/sparse_attn_bwd.hpp"
#include "flash_train/dsa/sparse_attn_bwd/bf16_sparse_attn_bwd.hpp"
#include "flash_train/dsa/sparse_attn_bwd/fp16_sparse_attn_bwd.hpp"
#include "flash_train/dsa/sparse_attn_bwd/fp32_sparse_attn_bwd.hpp"
#include "flash_train/dsa/sparse_attn_bwd/mixed_fp32_sparse_attn_bwd.hpp"
#include "flash_train/dsa/sparse_attn_bwd/generic_sparse_attn_bwd.hpp"

namespace {

// The sparse attention backward's name: at the head of its messages.
constexpr const char* kDSASparseAttnBwd = "DSASparseAttnBwd";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(
                FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kDSASparseAttnBwd, name);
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

SparseAttnBwdProblem::SparseAttnBwdProblem(const FTrainDSASparseAttnBwdArgs& args, const Device& device,
                                           const Restrictions& restrictions)
    : q_(args.q), kv_(args.kv), out_(args.out), dout_(args.dout), lse_(args.lse), attn_sink_(args.attn_sink),
      topk_indices_(args.topk_indices), topk_length_(args.topk_length), dq_(args.dq), dkv_(args.dkv),
      dsink_(args.dsink), softmax_scale_(args.softmax_scale), device_(device), restrictions_(restrictions) {
    const FTrainTensor* const tensors[11] = {
        &q_, &kv_, &out_, &dout_, &lse_, &attn_sink_, &topk_indices_, topk_length_, &dq_, &dkv_, &dsink_};
    const char* const names[11] = {
        "q", "kv", "out", "dout", "lse", "attn_sink", "topk_indices", "topk_length", "dq", "dkv", "dsink"};
    for (std::size_t index = 0; index < 11; ++index) {
        if (tensors[index] == nullptr) { continue; }
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kDSASparseAttnBwd,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kDSASparseAttnBwd,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    FTRAIN_REQUIRE(lse_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: lse must be FP32, got %s",
                   kDSASparseAttnBwd,
                   lse_);
    FTRAIN_REQUIRE(attn_sink_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: attn_sink must be FP32, got %s",
                   kDSASparseAttnBwd,
                   attn_sink_);
    FTRAIN_REQUIRE(topk_indices_.data_type == FTRAIN_DATA_TYPE_INT32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: topk_indices must be INT32, got %s",
                   kDSASparseAttnBwd,
                   topk_indices_);
    if (topk_length_ != nullptr) {
        FTRAIN_REQUIRE((*topk_length_).data_type == FTRAIN_DATA_TYPE_INT32,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: topk_length must be INT32, got %s",
                       kDSASparseAttnBwd,
                       (*topk_length_));
    }
    FTRAIN_REQUIRE(dsink_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dsink must be FP32, got %s",
                   kDSASparseAttnBwd,
                   dsink_);

    FTRAIN_REQUIRE(
        q_.num_dims == 3, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: q must be (Tq,Hq,D), got %s", kDSASparseAttnBwd, q_);
    FTRAIN_REQUIRE(kv_.num_dims == 2 || kv_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: kv must be (Tk,D) or (Tk,1,D), got %s",
                   kDSASparseAttnBwd,
                   kv_);
    FTRAIN_REQUIRE(out_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: out must be (Tq,Hq,Dv), got %s",
                   kDSASparseAttnBwd,
                   out_);
    FTRAIN_REQUIRE(dout_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dout must be (Tq,Hq,Dv), got %s",
                   kDSASparseAttnBwd,
                   dout_);
    FTRAIN_REQUIRE(
        lse_.num_dims == 2, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: lse must be (Tq,Hq), got %s", kDSASparseAttnBwd, lse_);
    FTRAIN_REQUIRE(attn_sink_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: attn_sink must be (Hq), got %s",
                   kDSASparseAttnBwd,
                   attn_sink_);
    FTRAIN_REQUIRE(topk_indices_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: topk_indices must be (Tq,K), got %s",
                   kDSASparseAttnBwd,
                   topk_indices_);
    FTRAIN_REQUIRE(topk_length_ == nullptr || (*topk_length_).num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: topk_length must be (Tq), got %s",
                   kDSASparseAttnBwd,
                   (*topk_length_));
    FTRAIN_REQUIRE(
        dq_.num_dims == 3, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: dq must be (Tq,Hq,D), got %s", kDSASparseAttnBwd, dq_);
    FTRAIN_REQUIRE(dkv_.num_dims == 2 || dkv_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dkv must be (Tk,D) or (Tk,1,D), got %s",
                   kDSASparseAttnBwd,
                   dkv_);
    FTRAIN_REQUIRE(dsink_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dsink must be (Hq), got %s",
                   kDSASparseAttnBwd,
                   dsink_);
    FTRAIN_REQUIRE(static_cast<int64_t>(kv_.dims[0]) != 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: kv must hold at least one entry",
                   kDSASparseAttnBwd);
    FTRAIN_REQUIRE(!(static_cast<int64_t>(kv_.num_dims) == 3 && static_cast<int64_t>(kv_.dims[1]) != 1),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an inconsistent dimension",
                   kDSASparseAttnBwd,
                   "kv");
    FTRAIN_REQUIRE(static_cast<int64_t>(kv_.dims[kv_.num_dims - 1]) == static_cast<int64_t>(q_.dims[2]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an inconsistent dimension",
                   kDSASparseAttnBwd,
                   "kv");
    FTRAIN_REQUIRE(sameShape(dkv_, kv_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dkv must have kv's shape, got %s and %s",
                   kDSASparseAttnBwd,
                   dkv_,
                   kv_);
    FTRAIN_REQUIRE(sameShape(out_, dout_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: out must have dout's shape, got %s and %s",
                   kDSASparseAttnBwd,
                   out_,
                   dout_);
    FTRAIN_REQUIRE(static_cast<int64_t>(out_.dims[0]) == static_cast<int64_t>(q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of out must equal dimension 0 of q, got %s and %s",
                   kDSASparseAttnBwd,
                   out_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(out_.dims[1]) == static_cast<int64_t>(q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of out must equal dimension 1 of q, got %s and %s",
                   kDSASparseAttnBwd,
                   out_,
                   q_);
    const std::int64_t value_dim = static_cast<int64_t>(out_.dims[2]);
    FTRAIN_REQUIRE(!(value_dim <= 0 || value_dim > static_cast<int64_t>(q_.dims[2])),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: the value width must lie in 1..head_dim",
                   kDSASparseAttnBwd);
    FTRAIN_REQUIRE(sameShape(dq_, q_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dq must have q's shape, got %s and %s",
                   kDSASparseAttnBwd,
                   dq_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(lse_.dims[0]) == static_cast<int64_t>(q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of lse must equal dimension 0 of q, got %s and %s",
                   kDSASparseAttnBwd,
                   lse_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(lse_.dims[1]) == static_cast<int64_t>(q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of lse must equal dimension 1 of q, got %s and %s",
                   kDSASparseAttnBwd,
                   lse_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(attn_sink_.dims[0]) == static_cast<int64_t>(q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of attn_sink must equal dimension 1 of q, got %s and %s",
                   kDSASparseAttnBwd,
                   attn_sink_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(dsink_.dims[0]) == static_cast<int64_t>(q_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of dsink must equal dimension 1 of q, got %s and %s",
                   kDSASparseAttnBwd,
                   dsink_,
                   q_);
    FTRAIN_REQUIRE(static_cast<int64_t>(topk_indices_.dims[0]) == static_cast<int64_t>(q_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of topk_indices must equal dimension 0 of q, got %s and %s",
                   kDSASparseAttnBwd,
                   topk_indices_,
                   q_);
    FTRAIN_REQUIRE(
        topk_length_ == nullptr || (topk_length_ == nullptr ? 0 : static_cast<int64_t>(topk_length_->dims[0])) ==
                                       static_cast<int64_t>(q_.dims[0]),
        FTRAIN_STATUS_INVALID_ARGUMENT,
        "%s: dimension 0 of topk_length must equal dimension 0 of q, got %s and %s",
        kDSASparseAttnBwd,
        (*topk_length_),
        q_);
    FTRAIN_REQUIRE(topk_indices_.dims[1] > 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of topk_indices must be positive, got %u",
                   kDSASparseAttnBwd,
                   topk_indices_.dims[1]);

    FTRAIN_REQUIRE(std::isfinite(softmax_scale_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: softmax_scale must be finite, got %g",
                   kDSASparseAttnBwd,
                   static_cast<double>(softmax_scale_));
}

bool SparseAttnBwdProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    for (const FTrainTensor* tensor :
         {&q_, &kv_, &out_, &dout_, &lse_, &attn_sink_, &topk_indices_, topk_length_, &dq_, &dkv_, &dsink_}) {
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

bool SparseAttnBwdProblem::prefersGlmOrderedBackward() const noexcept {
    if (computeType(*this) != FTRAIN_DATA_TYPE_BF16 || getKvTokens() == 0 ||
        (getSelectionWidth() != 2048 && getSelectionWidth() != 2051))
        return false;
    const auto heads = getHeads(), tokens = getTokens(), width = getHeadDim();
    if (width == 512 && heads == 64 && tokens >= 1024) return true;
    if (!usesCachedBackward() || usesLowMemoryWorkspace() || getValueDim() != 512 || !getTopkLengthMemory() ||
        (heads != 8 && heads != 16 && heads != 32) || tokens < 4096 || tokens > 8193 || getKvTokens() > 8192 ||
        width != 512)
        return false;
    return device_.arch == "gfx938";
}

// The compute type develop's torch layer derived from the tensors' dtypes: uniform BF16 or FP16 storage is its
// own type, and all FP32 storage, or any mix, computes in FP32.
FTrainDataType computeType(const SparseAttnBwdProblem& problem) {
    const FTrainDataType first = problem.getQueryDataType();
    if (first == problem.getKvDataType() && (first == FTRAIN_DATA_TYPE_BF16 || first == FTRAIN_DATA_TYPE_FP16)) {
        return first;
    }
    return FTRAIN_DATA_TYPE_FP32;
}

// The Meta of an implementation of the sparse attention backward: the entry points a Plan takes it through.
struct SparseAttnBwdPrimMeta final {
    bool (*isApplicable)(const SparseAttnBwdProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const SparseAttnBwdProblem& problem);
};

// The Meta of TImpl, an implementation of the sparse attention backward: it has a static isApplicable(const
// SparseAttnBwdProblem&) and a constructor from const SparseAttnBwdProblem&.
template<typename TImpl>
SparseAttnBwdPrimMeta makeSparseAttnBwdPrimMeta() {
    return SparseAttnBwdPrimMeta{[](const SparseAttnBwdProblem& problem) { return TImpl::isApplicable(problem); },
                                 [](const SparseAttnBwdProblem& problem) -> std::unique_ptr<Primitive> {
                                     return std::make_unique<TImpl>(problem);
                                 }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerSparseAttnBwdPrim(std::map<std::string, SparseAttnBwdPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeSparseAttnBwdPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "DSASparseAttnBwd: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the sparse attention backward, in develop's registration order.
std::map<std::string, SparseAttnBwdPrimMeta> registerAllPrims() {
    std::map<std::string, SparseAttnBwdPrimMeta> result;
    registerSparseAttnBwdPrim<Bf16SparseAttnBwd>(result);
    registerSparseAttnBwdPrim<Bf16SparseAttnBwdPacked>(result);
    registerSparseAttnBwdPrim<Bf16SparseAttnBwdCached>(result);
    registerSparseAttnBwdPrim<Bf16SparseAttnBwdCachedLowMemory>(result);
    registerSparseAttnBwdPrim<Bf16SparseAttnBwdRegisterFused>(result);
    registerSparseAttnBwdPrim<Bf16SparseAttnBwdPackedSplit>(result);
    registerSparseAttnBwdPrim<Bf16SparseAttnBwdCachedNoPrefetch>(result);
    registerSparseAttnBwdPrim<Bf16SparseAttnBwdCachedLocal>(result);
    registerSparseAttnBwdPrim<Bf16SparseAttnBwdCachedLocalAligned>(result);
    registerSparseAttnBwdPrim<Bf16SparseAttnBwdCachedGrouped>(result);
    registerSparseAttnBwdPrim<Bf16SparseAttnBwdCachedCompact>(result);
    registerSparseAttnBwdPrim<Bf16SparseAttnBwdCachedGlmPair>(result);
    registerSparseAttnBwdPrim<Bf16SparseAttnBwdCachedGlmLocal>(result);
    registerSparseAttnBwdPrim<Bf16SparseAttnBwdCachedPadded>(result);
    registerSparseAttnBwdPrim<Bf16SparseAttnBwdOrdered>(result);
    registerSparseAttnBwdPrim<Bf16SparseAttnBwdCachedGlobalIndices>(result);
    registerSparseAttnBwdPrim<Bf16SparseAttnBwdCachedNoPrefetchGlobalIndices>(result);
    registerSparseAttnBwdPrim<Bf16SparseAttnBwdCachedGlm>(result);
    registerSparseAttnBwdPrim<Bf16SparseAttnBwdCachedGlmGlobalIndices>(result);
    registerSparseAttnBwdPrim<Fp32SparseAttnBwd>(result);
    registerSparseAttnBwdPrim<Fp16SparseAttnBwd>(result);
    registerSparseAttnBwdPrim<MixedFp32SparseAttnBwd>(result);
    registerSparseAttnBwdPrim<Bf16SparseAttnBwdLongOrdered>(result);
    return result;
}

// Every registered implementation of the sparse attention backward by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, SparseAttnBwdPrimMeta> all_prims = registerAllPrims();

// develop's SparseAttnBwdRegistrationOrderFinder::findCandidates: the registered names of the call's dtype chain, its
// preferred implementation first.
std::vector<std::string> findCandidates(const SparseAttnBwdProblem& problem) {
    const char* base = nullptr;
    switch (computeType(problem)) {
        case FTRAIN_DATA_TYPE_BF16: base = "Bf16SparseAttnBwd"; break;
        case FTRAIN_DATA_TYPE_FP16: base = "Fp16SparseAttnBwd"; break;
        case FTRAIN_DATA_TYPE_FP32:
            base = (problem.getQueryDataType() != problem.getKvDataType()) ? "MixedFp32SparseAttnBwd"
                                                                           : "Fp32SparseAttnBwd";
            break;
        default: return {};
    }
    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return {base}; }
    const auto T = problem.getTokens(), H = problem.getHeads(), D = problem.getHeadDim();
    const auto S = problem.getKvTokens(), K = problem.getSelectionWidth();
    const bool long_ordered = sparseAttnBwdLongOrderedShape(T, H, D, problem.getValueDim(), S, K) &&
                              (problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938");
    if (problem.usesOrderedBackward()) {
        if (long_ordered) return {"Bf16SparseAttnBwdLongOrdered", "Bf16SparseAttnBwdOrdered"};
        return {"Bf16SparseAttnBwdOrdered"};
    }
    const bool glm_flash_tp = sparseAttnBwdCachedGlmFlashTp(problem, problem.getDevice());
    const bool glm_flash_h8 = problem.usesCachedBackward() &&
                              sparseAttnBwdGlmFlashH8Shape(T,
                                                           H,
                                                           D,
                                                           problem.getValueDim(),
                                                           S,
                                                           K,
                                                           problem.getTopkLengthMemory() != nullptr,
                                                           problem.usesLowMemoryWorkspace()) &&
                              (problem.getDevice().arch == "gfx938");
    const bool csa_low_memory = problem.usesCachedBackward() && problem.usesLowMemoryWorkspace() &&
                                sparseAttnBwdCsaLowMemoryShape(T, H, D, problem.getValueDim(), S, K) &&
                                (problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938");
    const auto preferred = [&] {
        if (glm_flash_tp || glm_flash_h8 || csa_low_memory) return std::string("Cached");
        // The short SWA/HCA packed schedule avoids the generic fused fallback.
        if (problem.usesCachedBackward() && problem.usesLowMemoryWorkspace() && T == 4096 &&
            (H == 8 || H == 16 || H == 32) && D == 512 && problem.getValueDim() == 512 &&
            ((K == 128 && S == T) || (K == 160 && S == T + 32)) &&
            (problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")) {
            return std::string("Packed");
        }
        // Small-head CSA uses the same packed split schedule in both workspace
        // modes. The full-head low-memory launcher has a different tiling.
        if (problem.usesCachedBackward() && problem.usesLowMemoryWorkspace() && T == 4096 &&
            (H == 8 || H == 16 || H == 32) && D == 512 && problem.getValueDim() == 512 && K == 640 &&
            (S == 5120 || S == 6144 || S == 8192) &&
            (problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")) {
            return std::string("PackedSplit");
        }
        if (problem.getHeadDim() == 512 && (problem.getHeads() == 64 || problem.getHeads() == 128) &&
            problem.getTokens() >= 256 && problem.getKvTokens() > 0 &&
            (problem.getSelectionWidth() == 128 || problem.getSelectionWidth() == 160)) {
            return std::string("RegisterFused");
        }
        if ((problem.getHeadDim() == 512 || problem.getHeadDim() == 576) && problem.usesCachedBackward()) {
            return problem.usesLowMemoryWorkspace() ? std::string("CachedLowMemory") : std::string("Cached");
        }
        return (problem.getHeadDim() == 512 || problem.getHeadDim() == 576) ? std::string("Packed") : std::string("");
    }();
    // Refine the previously selected implementation into its old internal
    // schedule. Preserve the measured ordering among the original records.
    std::string schedule = preferred;
    if (preferred == "Cached" && !glm_flash_tp && !glm_flash_h8) {
        const bool split  = D == 512 && (K >= 256 || (T >= 256 && K >= 128 && (H == 64 || H == 128)));
        const bool cached = (split && (H == 64 || H == 128)) || (D == 576 && problem.getValueDim() == 512 && K >= 128 &&
                                                                 (H == 8 || H == 16 || H == 32 || H == 64 || H == 128));
        if (!cached && problem.getValueDim() == D) {
            schedule = split ? "PackedSplit" : "Packed";
        } else if (D == 576 && problem.getValueDim() == 512) {
            if ((T == 4096 || T == 4097) && S == 4096 && (K == 2048 || K == 2051) && H == 64) {
                schedule = "CachedPadded";
            } else if ((T == 4096 || T == 4097) && S == 4096 && K == 2048 && H == 32) {
                schedule = "CachedGlmPair";
            } else if (H == 64 && T >= 2048 && K >= 1024 && K <= 8192 && S >= K && T * K <= 2147483647ULL) {
                schedule = "CachedGlmLocal";
            }
        } else if (D == 512 && H == 64 && T >= 2048 && S >= K && K <= 8192 && T * K <= 2147483647ULL &&
                   (K == 128 || K == 160 || K >= 1024)) {
            if (T == 4096 && S == 5120 && K == 1152) {
                schedule = problem.getTopkLengthMemory() ? "CachedCompact" : "CachedGrouped";
            } else {
                schedule = S % 8 == 0 ? "CachedLocalAligned" : "CachedLocal";
            }
        } else if (D == 512 && H == 128 && K < 1024) {
            schedule = "CachedNoPrefetch";
        }
    } else if (preferred == "Packed" && D == 512 && (K >= 256 || (T >= 256 && K >= 128 && (H == 64 || H == 128)))) {
        schedule = "PackedSplit";
    }
    if (schedule == "Cached" && D == 576 && problem.getValueDim() == 512) schedule = "CachedGlm";
    if (K > 8192 && (schedule == "Cached" || schedule == "CachedNoPrefetch" || schedule == "CachedGlm")) {
        schedule += "GlobalIndices";
    }
    std::vector<std::string> candidates{std::string(base) + schedule};
    if (schedule != preferred) candidates.emplace_back(std::string(base) + preferred);
    if (problem.prefersGlmOrderedBackward()) {
        candidates.insert(candidates.begin() + glm_flash_h8, "Bf16SparseAttnBwdOrdered");
    }
    if (long_ordered) { candidates.insert(candidates.begin(), "Bf16SparseAttnBwdLongOrdered"); }
    for (const char* suffix : {"",
                               "Packed",
                               "Cached",
                               "CachedLowMemory",
                               "RegisterFused",
                               "PackedSplit",
                               "CachedNoPrefetch",
                               "CachedLocal",
                               "CachedLocalAligned",
                               "CachedGrouped",
                               "CachedCompact",
                               "CachedGlmPair",
                               "CachedGlmLocal",
                               "CachedPadded",
                               "CachedGlobalIndices",
                               "CachedNoPrefetchGlobalIndices",
                               "CachedGlm",
                               "CachedGlmGlobalIndices"}) {
        if (preferred != suffix && schedule != suffix) candidates.emplace_back(std::string(base) + suffix);
    }
    if (!long_ordered) candidates.emplace_back("Bf16SparseAttnBwdLongOrdered");
    return candidates;
}

void findHandSelectedPrims(std::vector<const char*>& names, const SparseAttnBwdProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const SparseAttnBwdProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace dsa
}  // namespace ftrain

FTrainDSASparseAttnBwdPlanStruct::FTrainDSASparseAttnBwdPlanStruct(const FTrainDSASparseAttnBwdArgs& args) {
    const ftrain::dsa::SparseAttnBwdProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::dsa::GenericSparseAttnBwd::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "DSASparseAttnBwd: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::dsa::GenericSparseAttnBwd::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::dsa::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::dsa::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::dsa::GenericSparseAttnBwd>(problem));
    for (const char* name : names) {
        const auto found = ftrain::dsa::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::dsa::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "DSASparseAttnBwd: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
