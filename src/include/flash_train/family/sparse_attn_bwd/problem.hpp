// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_FAMILY_SPARSE_ATTN_BWD_PROBLEM_HPP_
#define FTRAIN_FAMILY_SPARSE_ATTN_BWD_PROBLEM_HPP_

#include <cstdint>
#include <initializer_list>
#include <string_view>
#include <vector>

#include "flash_train/common.h"
#include "flash_train/tensor.hpp"
#include "flash_train/operation/sparse_attn_bwd.hpp"

namespace ftrain {

namespace sparse_attn_bwd {
bool supportsArchitecture(const char* name) noexcept;
bool isDeviceArch(FTrainDeviceId device, std::initializer_list<std::string_view> targets) noexcept;
}  // namespace sparse_attn_bwd

inline bool sparseAttnBwdCsaLowMemoryShape(std::uint64_t tokens, std::uint64_t heads,
                                          std::uint64_t head_dim, std::uint64_t value_dim,
                                          std::uint64_t kv_tokens, std::uint64_t topk) noexcept {
    return (tokens == 4096 || tokens == 4097 || tokens == 8193) && heads == 64 && head_dim == 512 && value_dim == 512 &&
           topk == 640 && kv_tokens >= topk && kv_tokens <= (1ULL << 21);
}

inline bool sparseAttnBwdGlmFlashTpShape(std::uint64_t tokens, std::uint64_t heads,
                                        std::uint64_t head_dim, std::uint64_t value_dim,
                                        std::uint64_t kv_tokens, std::uint64_t topk, bool has_lengths) noexcept {
    return has_lengths && head_dim == 512 && value_dim == 512 && topk == 2051 &&
           (heads == 8 || heads == 16 || heads == 32) &&
           (tokens == 4096 || tokens == 8192) && kv_tokens == tokens;
}

inline bool sparseAttnBwdGlmFlashH8Shape(std::uint64_t tokens, std::uint64_t heads,
                                        std::uint64_t head_dim, std::uint64_t value_dim,
                                        std::uint64_t kv_tokens, std::uint64_t topk, bool has_lengths,
                                        bool low_memory) noexcept {
    const bool long_shape = tokens == 8192 && kv_tokens == 8192;
    const bool short_shape = low_memory && (tokens == 4096 || tokens == 4097) &&
        (kv_tokens == 4096 || kv_tokens == tokens);
    return has_lengths && heads == 8 && head_dim == 512 && value_dim == 512 && topk == 2051 &&
           (long_shape || short_shape);
}

// The wide NoPE schedule uses a 12-bit one-based slot and a 20-bit key tag.
// Switch before the dense int32 inverse grows beyond two GiB.
inline bool sparseAttnBwdLongOrderedShape(std::uint64_t tokens, std::uint64_t heads,
                                         std::uint64_t head_dim, std::uint64_t value_dim,
                                         std::uint64_t kv_tokens, std::uint64_t topk) noexcept {
    return heads == 64 && head_dim == 512 && value_dim == 512 &&
           (topk == 2048 || topk == 2051) && tokens <= INT32_MAX &&
           kv_tokens > 0 && kv_tokens < (1u << 20) - 1 &&
           tokens * kv_tokens > (2ULL << 30) / sizeof(int);
}

// One SparseAttnBwd call's parameters as a support checklist: the sparse
// attention backward, returning dq, dkv, and the attention-sink gradient.
//
// The constructor enforces ranks, cross-port shapes, scalar ABI and memory
// placement. Getters expose problem properties; each Primitive decides
// which values its implementation supports.
class SparseAttnBwdProblem final {
  public:
    SparseAttnBwdProblem(Tensor q, Tensor kv, Tensor out, Tensor dout, Tensor lse, Tensor attn_sink,
                         Tensor topk_indices, Tensor topk_length, Tensor dq, Tensor dkv, Tensor dsink,
                         Tensor softmax_scale, SparseAttnBwdAttributes attributes);

    // --- shape ---

    const std::vector<std::int64_t>& getQDims() const noexcept { return q_.getStorageView().getDims(); }
    const std::vector<std::int64_t>& getKvDims() const noexcept { return kv_.getStorageView().getDims(); }
    const std::vector<std::int64_t>& getOutDims() const noexcept { return out_.getStorageView().getDims(); }
    const std::vector<std::int64_t>& getDoutDims() const noexcept { return dout_.getStorageView().getDims(); }
    const std::vector<std::int64_t>& getLseDims() const noexcept { return lse_.getStorageView().getDims(); }
    const std::vector<std::int64_t>& getAttnSinkDims() const noexcept { return attn_sink_.getStorageView().getDims(); }
    const std::vector<std::int64_t>& getTopkIndicesDims() const noexcept {
        return topk_indices_.getStorageView().getDims();
    }
    const std::vector<std::int64_t>& getTopkLengthDims() const noexcept {
        return topk_length_.getStorageView().getDims();
    }
    const std::vector<std::int64_t>& getDqDims() const noexcept { return dq_.getStorageView().getDims(); }
    const std::vector<std::int64_t>& getDkvDims() const noexcept { return dkv_.getStorageView().getDims(); }
    const std::vector<std::int64_t>& getDsinkDims() const noexcept { return dsink_.getStorageView().getDims(); }
    const std::vector<std::int64_t>& getSoftmaxScaleDims() const noexcept {
        return softmax_scale_.getStorageView().getDims();
    }

    std::uint64_t getTokens() const noexcept { return dim(q_, 0); }
    std::uint64_t getKvTokens() const noexcept { return dim(kv_, 0); }
    std::uint64_t getHeads() const noexcept { return dim(q_, 1); }
    std::uint64_t getHeadDim() const noexcept { return dim(q_, 2); }
    std::uint64_t getValueDim() const noexcept { return dim(out_, 2); }
    std::uint64_t getSelectionWidth() const noexcept { return dim(topk_indices_, 1); }

    FTrainNumericType getComputeType() const noexcept { return attributes_.getComputeType(); }

    FTrainNumericType getQNumericType() const noexcept { return q_.getStorageView().getNumericType(); }
    FTrainNumericType getKvNumericType() const noexcept { return kv_.getStorageView().getNumericType(); }
    FTrainNumericType getOutNumericType() const noexcept { return out_.getStorageView().getNumericType(); }
    FTrainNumericType getDoutNumericType() const noexcept { return dout_.getStorageView().getNumericType(); }
    FTrainNumericType getLseNumericType() const noexcept { return lse_.getStorageView().getNumericType(); }
    FTrainNumericType getAttnSinkNumericType() const noexcept { return attn_sink_.getStorageView().getNumericType(); }
    FTrainNumericType getTopkIndicesNumericType() const noexcept {
        return topk_indices_.getStorageView().getNumericType();
    }
    FTrainNumericType getTopkLengthNumericType() const noexcept {
        return topk_length_.getStorageView().getNumericType();
    }
    FTrainNumericType getDqNumericType() const noexcept { return dq_.getStorageView().getNumericType(); }
    FTrainNumericType getDkvNumericType() const noexcept { return dkv_.getStorageView().getNumericType(); }
    FTrainNumericType getDsinkNumericType() const noexcept { return dsink_.getStorageView().getNumericType(); }

    FTrainIndexType getQIndexType() const noexcept { return q_.getStorageView().getIndexType(); }
    FTrainIndexType getKvIndexType() const noexcept { return kv_.getStorageView().getIndexType(); }
    FTrainIndexType getOutIndexType() const noexcept { return out_.getStorageView().getIndexType(); }
    FTrainIndexType getDoutIndexType() const noexcept { return dout_.getStorageView().getIndexType(); }
    FTrainIndexType getLseIndexType() const noexcept { return lse_.getStorageView().getIndexType(); }
    FTrainIndexType getAttnSinkIndexType() const noexcept { return attn_sink_.getStorageView().getIndexType(); }
    FTrainIndexType getTopkIndicesIndexType() const noexcept { return topk_indices_.getStorageView().getIndexType(); }
    FTrainIndexType getTopkLengthIndexType() const noexcept { return topk_length_.getStorageView().getIndexType(); }
    FTrainIndexType getDqIndexType() const noexcept { return dq_.getStorageView().getIndexType(); }
    FTrainIndexType getDkvIndexType() const noexcept { return dkv_.getStorageView().getIndexType(); }
    FTrainIndexType getDsinkIndexType() const noexcept { return dsink_.getStorageView().getIndexType(); }

    // getTopkLengthAddress may be null: the compact (length-free) mode.
    void* getQAddress() const noexcept { return q_.getStorageView().getMemory(); }
    void* getKvAddress() const noexcept { return kv_.getStorageView().getMemory(); }
    void* getOutAddress() const noexcept { return out_.getStorageView().getMemory(); }
    void* getDoutAddress() const noexcept { return dout_.getStorageView().getMemory(); }
    void* getLseAddress() const noexcept { return lse_.getStorageView().getMemory(); }
    void* getAttnSinkAddress() const noexcept { return attn_sink_.getStorageView().getMemory(); }
    void* getTopkIndicesAddress() const noexcept { return topk_indices_.getStorageView().getMemory(); }
    void* getTopkLengthAddress() const noexcept { return topk_length_.getStorageView().getMemory(); }
    void* getDqAddress() const noexcept { return dq_.getStorageView().getMemory(); }
    void* getDkvAddress() const noexcept { return dkv_.getStorageView().getMemory(); }
    void* getDsinkAddress() const noexcept { return dsink_.getStorageView().getMemory(); }

    // Host scalar ports, following Gemm alpha/beta.
    FTrainNumericType getSoftmaxScaleNumericType() const noexcept {
        return softmax_scale_.getStorageView().getNumericType();
    }
    FTrainIndexType getSoftmaxScaleIndexType() const noexcept { return softmax_scale_.getStorageView().getIndexType(); }
    void* getSoftmaxScaleAddress() const noexcept { return softmax_scale_.getStorageView().getMemory(); }

    bool usesOrderedBackward() const noexcept { return ordered_backward_; }
    bool prefersGlmOrderedBackward() const noexcept;
    bool usesCachedBackward() const noexcept { return cached_backward_; }
    bool usesLowMemoryWorkspace() const noexcept { return low_memory_workspace_; }

    // Cache contract: encode every attribute and port's dtype, shape, layout,
    // presence and alignment used by isApplicable. Never encode raw addresses;
    // configure() binds fresh pointers after both cache hits and misses.
    std::vector<std::uint64_t> getProblemKey() const;

  private:
    static std::uint64_t dim(const Tensor& port, std::uint64_t axis) noexcept {
        return static_cast<std::uint64_t>(port.getStorageView().getDims()[axis]);
    }

    Tensor q_;
    Tensor kv_;
    Tensor out_;
    Tensor dout_;
    Tensor lse_;
    Tensor attn_sink_;
    Tensor topk_indices_;
    Tensor topk_length_;
    Tensor dq_;
    Tensor dkv_;
    Tensor dsink_;
    Tensor softmax_scale_;
    SparseAttnBwdAttributes attributes_;
    bool low_memory_workspace_ = false;
    bool ordered_backward_ = false;
    bool cached_backward_      = true;
};

// The gfx938 low-workspace plan can reuse the native inverse owner.
inline bool sparseAttnBwdCachedGlmFlashTp(const SparseAttnBwdProblem& problem, FTrainDeviceId device) noexcept {
    if (!problem.usesCachedBackward()) return false;
    const auto t = problem.getTokens(), h = problem.getHeads(), s = problem.getKvTokens();
    const auto d = problem.getHeadDim(), v = problem.getValueDim(), k = problem.getSelectionWidth();
    const bool lengths = problem.getTopkLengthAddress() != nullptr;
    if (sparseAttnBwdGlmFlashTpShape(t, h, d, v, s, k, lengths) &&
        sparse_attn_bwd::isDeviceArch(device, {"gfx936"}))
        return true;
    return problem.usesLowMemoryWorkspace() && (h == 16 || h == 32) && d == 512 && v == 512 &&
           s == t && k == 2051 && lengths && (t == 4096 || t == 4097 || t == 8192 || t == 8193) &&
           sparse_attn_bwd::isDeviceArch(device, {"gfx938"});
}

}  // namespace ftrain

#endif
