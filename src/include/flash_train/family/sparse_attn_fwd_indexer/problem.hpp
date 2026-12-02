// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_FAMILY_SPARSE_ATTN_FWD_INDEXER_PROBLEM_HPP_
#define FTRAIN_FAMILY_SPARSE_ATTN_FWD_INDEXER_PROBLEM_HPP_

#include <cstdint>
#include <initializer_list>
#include <string_view>
#include <vector>

#include "flash_train/common.h"
#include "flash_train/tensor.hpp"
#include "flash_train/operation/sparse_attn_fwd_indexer.hpp"

namespace ftrain {

namespace sparse_attn_fwd_indexer {
bool supportsArchitecture(const char* name) noexcept;
bool isDeviceArch(FTrainDeviceId device, std::initializer_list<std::string_view> targets) noexcept;
}  // namespace sparse_attn_fwd_indexer

// One SparseAttnFwdIndexer call's parameters as a support checklist: the
// forward of SparseAttnFwd plus the indexer region's statistics -- the
// maximum selected score and the log-sum-exp over the first indexer_topk
// selections merged with the attention sink.
//
// The constructor enforces ranks, cross-port shapes, scalar ABI and memory
// placement. Getters expose problem properties; each Primitive decides
// which values its implementation supports.
class SparseAttnFwdIndexerProblem final {
  public:
    SparseAttnFwdIndexerProblem(Tensor q, Tensor kv, Tensor attn_sink, Tensor topk_indices, Tensor topk_length,
                                Tensor out, Tensor max_logits, Tensor lse, Tensor lse_indexer, Tensor softmax_scale,
                                Tensor indexer_topk, SparseAttnFwdIndexerAttributes attributes);

    // --- shape ---

    const std::vector<std::int64_t>& getQDims() const noexcept { return q_.getStorageView().getDims(); }
    const std::vector<std::int64_t>& getKvDims() const noexcept { return kv_.getStorageView().getDims(); }
    const std::vector<std::int64_t>& getAttnSinkDims() const noexcept { return attn_sink_.getStorageView().getDims(); }
    const std::vector<std::int64_t>& getTopkIndicesDims() const noexcept {
        return topk_indices_.getStorageView().getDims();
    }
    const std::vector<std::int64_t>& getTopkLengthDims() const noexcept {
        return topk_length_.getStorageView().getDims();
    }
    const std::vector<std::int64_t>& getOutDims() const noexcept { return out_.getStorageView().getDims(); }
    const std::vector<std::int64_t>& getMaxLogitsDims() const noexcept {
        return max_logits_.getStorageView().getDims();
    }
    const std::vector<std::int64_t>& getLseDims() const noexcept { return lse_.getStorageView().getDims(); }
    const std::vector<std::int64_t>& getLseIndexerDims() const noexcept {
        return lse_indexer_.getStorageView().getDims();
    }
    const std::vector<std::int64_t>& getSoftmaxScaleDims() const noexcept {
        return softmax_scale_.getStorageView().getDims();
    }
    const std::vector<std::int64_t>& getIndexerTopkDims() const noexcept {
        return indexer_topk_.getStorageView().getDims();
    }

    std::uint64_t getTokens() const noexcept { return dim(q_, 0); }
    std::uint64_t getKvTokens() const noexcept { return dim(kv_, 0); }
    std::uint64_t getHeads() const noexcept { return dim(q_, 1); }
    std::uint64_t getHeadDim() const noexcept { return dim(q_, 2); }
    std::uint64_t getValueDim() const noexcept { return dim(out_, 2); }
    std::uint64_t getSelectionWidth() const noexcept { return dim(topk_indices_, 1); }

    bool hasNonEmptyInputs() const noexcept { return getTokens() != 0 && getKvTokens() != 0; }
    bool hasSingleKvHead() const noexcept { return kv_.getStorageView().getDims().size() == 2 || dim(kv_, 1) == 1; }

    bool hasValidSelection() const noexcept {
        return getSelectionWidth() != 0 && getIndexerTopk() > 0 &&
               static_cast<std::uint64_t>(getIndexerTopk()) <= getSelectionWidth();
    }

    FTrainNumericType getComputeType() const noexcept { return attributes_.getComputeType(); }
    std::int64_t getIndexerTopk() const noexcept { return indexer_topk_value_; }

    FTrainNumericType getQNumericType() const noexcept { return q_.getStorageView().getNumericType(); }
    FTrainNumericType getKvNumericType() const noexcept { return kv_.getStorageView().getNumericType(); }
    FTrainNumericType getAttnSinkNumericType() const noexcept { return attn_sink_.getStorageView().getNumericType(); }
    FTrainNumericType getTopkIndicesNumericType() const noexcept {
        return topk_indices_.getStorageView().getNumericType();
    }
    FTrainNumericType getTopkLengthNumericType() const noexcept {
        return topk_length_.getStorageView().getNumericType();
    }
    FTrainNumericType getOutNumericType() const noexcept { return out_.getStorageView().getNumericType(); }
    FTrainNumericType getMaxLogitsNumericType() const noexcept { return max_logits_.getStorageView().getNumericType(); }
    FTrainNumericType getLseNumericType() const noexcept { return lse_.getStorageView().getNumericType(); }
    FTrainNumericType getLseIndexerNumericType() const noexcept {
        return lse_indexer_.getStorageView().getNumericType();
    }

    FTrainIndexType getQIndexType() const noexcept { return q_.getStorageView().getIndexType(); }
    FTrainIndexType getKvIndexType() const noexcept { return kv_.getStorageView().getIndexType(); }
    FTrainIndexType getAttnSinkIndexType() const noexcept { return attn_sink_.getStorageView().getIndexType(); }
    FTrainIndexType getTopkIndicesIndexType() const noexcept { return topk_indices_.getStorageView().getIndexType(); }
    FTrainIndexType getTopkLengthIndexType() const noexcept { return topk_length_.getStorageView().getIndexType(); }
    FTrainIndexType getOutIndexType() const noexcept { return out_.getStorageView().getIndexType(); }
    FTrainIndexType getMaxLogitsIndexType() const noexcept { return max_logits_.getStorageView().getIndexType(); }
    FTrainIndexType getLseIndexType() const noexcept { return lse_.getStorageView().getIndexType(); }
    FTrainIndexType getLseIndexerIndexType() const noexcept { return lse_indexer_.getStorageView().getIndexType(); }

    // getTopkLengthAddress may be null: the compact (length-free) mode.
    void* getQAddress() const noexcept { return q_.getStorageView().getMemory(); }
    void* getKvAddress() const noexcept { return kv_.getStorageView().getMemory(); }
    void* getAttnSinkAddress() const noexcept { return attn_sink_.getStorageView().getMemory(); }
    void* getTopkIndicesAddress() const noexcept { return topk_indices_.getStorageView().getMemory(); }
    void* getTopkLengthAddress() const noexcept { return topk_length_.getStorageView().getMemory(); }
    void* getOutAddress() const noexcept { return out_.getStorageView().getMemory(); }
    void* getMaxLogitsAddress() const noexcept { return max_logits_.getStorageView().getMemory(); }
    void* getLseAddress() const noexcept { return lse_.getStorageView().getMemory(); }
    void* getLseIndexerAddress() const noexcept { return lse_indexer_.getStorageView().getMemory(); }

    // Host scalar ports, following Gemm alpha/beta.
    FTrainNumericType getSoftmaxScaleNumericType() const noexcept {
        return softmax_scale_.getStorageView().getNumericType();
    }
    FTrainIndexType getSoftmaxScaleIndexType() const noexcept { return softmax_scale_.getStorageView().getIndexType(); }
    void* getSoftmaxScaleAddress() const noexcept { return softmax_scale_.getStorageView().getMemory(); }
    FTrainNumericType getIndexerTopkNumericType() const noexcept {
        return indexer_topk_.getStorageView().getNumericType();
    }
    FTrainIndexType getIndexerTopkIndexType() const noexcept { return indexer_topk_.getStorageView().getIndexType(); }
    void* getIndexerTopkAddress() const noexcept { return indexer_topk_.getStorageView().getMemory(); }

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
    Tensor attn_sink_;
    Tensor topk_indices_;
    Tensor topk_length_;
    Tensor out_;
    Tensor max_logits_;
    Tensor lse_;
    Tensor lse_indexer_;
    Tensor softmax_scale_;
    Tensor indexer_topk_;
    std::int64_t indexer_topk_value_{};
    SparseAttnFwdIndexerAttributes attributes_;
};

}  // namespace ftrain

#endif
