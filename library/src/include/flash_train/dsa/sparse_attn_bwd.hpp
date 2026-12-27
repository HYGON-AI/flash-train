// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_SPARSE_ATTN_BWD_HPP_
#define FTRAIN_DSA_SPARSE_ATTN_BWD_HPP_

#include <cstdint>
#include <memory>
#include <vector>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/plan/dsa.h"
#include "flash_train/primitive.hpp"
#include "flash_train/restrict.hpp"

namespace ftrain {
namespace dsa {

// One sparse attention backward call's parameters as a support checklist: walking the getters is the
// whole list of properties an implementation needs to decide whether it supports the call. Each token's
// head attends over its selected entries as the sparse attention forward does, whose out and lse the
// call brings back; dq, dkv and dsink are the gradients of that out with respect to q, kv and the
// attention sink under dout. Whether the backward must be ordered, and whether a Primitive that has a
// schedule of a smaller workspace takes it, are the Restrictions'. The tensors are args' own: args must
// outlive the Problem. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent,
// such as a Tensor whose memory is null, and with FTRAIN_STATUS_OVERFLOW when a tensor's byte size does
// not fit in uint64_t.
class SparseAttnBwdProblem final {
  public:
    explicit SparseAttnBwdProblem(const FTrainDSASparseAttnBwdArgs& args, const Device& device,
                                  const Restrictions& restrictions);

    void* getQueryMemory() const noexcept { return q_.memory; }
    void* getKvMemory() const noexcept { return kv_.memory; }
    void* getOutMemory() const noexcept { return out_.memory; }
    void* getDoutMemory() const noexcept { return dout_.memory; }
    void* getLseMemory() const noexcept { return lse_.memory; }
    void* getAttnSinkMemory() const noexcept { return attn_sink_.memory; }
    void* getTopkIndicesMemory() const noexcept { return topk_indices_.memory; }
    void* getTopkLengthMemory() const noexcept { return topk_length_ == nullptr ? nullptr : topk_length_->memory; }
    void* getDqMemory() const noexcept { return dq_.memory; }
    void* getDkvMemory() const noexcept { return dkv_.memory; }
    void* getDsinkMemory() const noexcept { return dsink_.memory; }

    uint32_t getTokens() const noexcept { return q_.dims[0]; }
    uint32_t getKvTokens() const noexcept { return kv_.dims[0]; }
    // Hq.
    uint32_t getHeads() const noexcept { return q_.dims[1]; }
    // D, the head dimension of q and of each KV token.
    uint32_t getHeadDim() const noexcept { return q_.dims[2]; }
    // Dv, the columns of out and the leading columns of each KV token.
    uint32_t getValueDim() const noexcept { return out_.dims[2]; }
    // K.
    uint32_t getSelectionWidth() const noexcept { return topk_indices_.dims[1]; }

    FTrainDataType getQueryDataType() const noexcept { return q_.data_type; }
    FTrainDataType getKvDataType() const noexcept { return kv_.data_type; }
    FTrainDataType getOutDataType() const noexcept { return out_.data_type; }
    FTrainDataType getDoutDataType() const noexcept { return dout_.data_type; }
    FTrainDataType getDqDataType() const noexcept { return dq_.data_type; }
    FTrainDataType getDkvDataType() const noexcept { return dkv_.data_type; }

    float getSoftmaxScale() const noexcept { return softmax_scale_; }

    // The device the call runs on and what the support rules read of it.
    const Device& getDevice() const noexcept { return device_; }

    // The process's Restrictions, which the selection and the implementations read.
    const Restrictions& getRestrictions() const noexcept { return restrictions_; }

    // Whether a kernel can index every operand with signed 32-bit integers: each operand's element
    // count fit an int32_t.
    bool hasInt32Indexing() const noexcept;

    bool prefersGlmOrderedBackward() const noexcept;

    bool usesCachedBackward() const noexcept { return true; }

    bool usesLowMemoryWorkspace() const noexcept { return restrictions_.low_memory_workspace; }

    bool usesOrderedBackward() const noexcept { return restrictions_.force_deterministic; }

  private:
    const FTrainTensor& q_;
    const FTrainTensor& kv_;
    const FTrainTensor& out_;
    const FTrainTensor& dout_;
    const FTrainTensor& lse_;
    const FTrainTensor& attn_sink_;
    const FTrainTensor& topk_indices_;
    const FTrainTensor* topk_length_;
    const FTrainTensor& dq_;
    const FTrainTensor& dkv_;
    const FTrainTensor& dsink_;
    float softmax_scale_{};
    Device device_;
    Restrictions restrictions_;
};

// The compute type develop's torch layer derived from the tensors' dtypes: uniform BF16 or FP16 storage is its
// own type, and all FP32 storage, or any mix, computes in FP32.
FTrainDataType computeType(const SparseAttnBwdProblem& problem);

inline bool sparseAttnBwdCsaLowMemoryShape(std::uint64_t tokens, std::uint64_t heads, std::uint64_t head_dim,
                                           std::uint64_t value_dim, std::uint64_t kv_tokens,
                                           std::uint64_t topk) noexcept {
    return (tokens == 4096 || tokens == 4097 || tokens == 8193) && heads == 64 && head_dim == 512 && value_dim == 512 &&
           topk == 640 && kv_tokens >= topk && kv_tokens <= (1ULL << 21);
}

inline bool sparseAttnBwdGlmFlashTpShape(std::uint64_t tokens, std::uint64_t heads, std::uint64_t head_dim,
                                         std::uint64_t value_dim, std::uint64_t kv_tokens, std::uint64_t topk,
                                         bool has_lengths) noexcept {
    return has_lengths && head_dim == 512 && value_dim == 512 && topk == 2051 &&
           (heads == 8 || heads == 16 || heads == 32) && (tokens == 4096 || tokens == 8192) && kv_tokens == tokens;
}

inline bool sparseAttnBwdGlmFlashH8Shape(std::uint64_t tokens, std::uint64_t heads, std::uint64_t head_dim,
                                         std::uint64_t value_dim, std::uint64_t kv_tokens, std::uint64_t topk,
                                         bool has_lengths, bool low_memory) noexcept {
    const bool long_shape = tokens == 8192 && kv_tokens == 8192;
    const bool short_shape =
        low_memory && (tokens == 4096 || tokens == 4097) && (kv_tokens == 4096 || kv_tokens == tokens);
    return has_lengths && heads == 8 && head_dim == 512 && value_dim == 512 && topk == 2051 &&
           (long_shape || short_shape);
}

// The wide NoPE schedule uses a 12-bit one-based slot and a 20-bit key tag.
// Switch before the dense int32 inverse grows beyond two GiB.
inline bool sparseAttnBwdLongOrderedShape(std::uint64_t tokens, std::uint64_t heads, std::uint64_t head_dim,
                                          std::uint64_t value_dim, std::uint64_t kv_tokens,
                                          std::uint64_t topk) noexcept {
    return heads == 64 && head_dim == 512 && value_dim == 512 && (topk == 2048 || topk == 2051) &&
           tokens <= INT32_MAX && kv_tokens > 0 && kv_tokens < (1u << 20) - 1 &&
           tokens * kv_tokens > (2ULL << 30) / sizeof(int);
}

// The gfx938 low-workspace plan can reuse the native inverse owner.
inline bool sparseAttnBwdCachedGlmFlashTp(const SparseAttnBwdProblem& problem, const Device& device) noexcept {
    if (!problem.usesCachedBackward()) return false;
    const auto t = problem.getTokens(), h = problem.getHeads(), s = problem.getKvTokens();
    const auto d = problem.getHeadDim(), v = problem.getValueDim(), k = problem.getSelectionWidth();
    const bool lengths = problem.getTopkLengthMemory() != nullptr;
    if (sparseAttnBwdGlmFlashTpShape(t, h, d, v, s, k, lengths) && device.arch == "gfx936") return true;
    return problem.usesLowMemoryWorkspace() && (h == 16 || h == 32) && d == 512 && v == 512 && s == t && k == 2051 &&
           lengths && (t == 4096 || t == 4097 || t == 8192 || t == 8193) && device.arch == "gfx938";
}

}  // namespace dsa
}  // namespace ftrain

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainDSASparseAttnBwdPlanStruct final {
    // Converts args into the Problem of one sparse attention backward call, then takes the Primitives
    // that support it, each configured for that Problem: the generic implementation first, then the
    // implementations the finds select for it, falling back to every one that supports it, and never a
    // null one. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, with
    // FTRAIN_STATUS_UNSUPPORTED when the generic implementation does not support them, and with
    // FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current device.
    explicit FTrainDSASparseAttnBwdPlanStruct(const FTrainDSASparseAttnBwdArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

    // The name of the implementation behind the Primitive at index, which is below the number of
    // Primitives.
    const char* getPrimitiveName(uint32_t index) const noexcept { return primitives[index]->getName(); }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

#endif
