// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_FAMILY_THD_ATTENTION_INDICES_PROBLEM_HPP_
#define FTRAIN_FAMILY_THD_ATTENTION_INDICES_PROBLEM_HPP_

#include <cstdint>
#include <vector>

#include "flash_train/tensor.hpp"
#include "flash_train/operation/thd_attention_indices.hpp"

namespace ftrain {

class ThdAttentionIndicesProblem final {
  public:
    ThdAttentionIndicesProblem(Tensor cu_seqlens, Tensor cu_unpadded, Tensor cu_compressed, Tensor compressed_topk,
                               Tensor seq_to_rank_row, Tensor indices, Tensor topk_length, Tensor physical_rows,
                               Tensor padding_mask, Tensor window_indices, Tensor global_start, Tensor window_halo,
                               Tensor window_size, Tensor ratio, Tensor compressed_width, Tensor sequence_major_rows,
                               Tensor compressed_rows, Tensor compressed_base, Tensor for_indexer_loss,
                               Tensor compressed_is_sequence_major, Tensor compressed_topk_is_physical,
                               Tensor mask_padding_rows, ThdAttentionIndicesAttributes attributes);

    const void* getCuSeqlens() const noexcept { return cu_seqlens_.getStorageView().getMemory(); }
    const void* getCuUnpadded() const noexcept { return cu_unpadded_.getStorageView().getMemory(); }
    const void* getCuCompressed() const noexcept;
    const int32_t* getCompressedTopk() const noexcept {
        return static_cast<const int32_t*>(compressed_topk_.getStorageView().getMemory());
    }
    const int32_t* getSeqToRankRow() const noexcept {
        return static_cast<const int32_t*>(seq_to_rank_row_.getStorageView().getMemory());
    }
    int32_t* getIndices() const noexcept { return static_cast<int32_t*>(indices_.getStorageView().getMemory()); }
    int32_t* getTopkLength() const noexcept { return static_cast<int32_t*>(topk_length_.getStorageView().getMemory()); }
    int32_t* getPhysicalRows() const noexcept {
        return static_cast<int32_t*>(physical_rows_.getStorageView().getMemory());
    }
    bool* getPaddingMask() const noexcept { return static_cast<bool*>(padding_mask_.getStorageView().getMemory()); }
    int32_t* getWindowIndices() const noexcept {
        return static_cast<int32_t*>(window_indices_.getStorageView().getMemory());
    }
    int getNumSequences() const noexcept {
        return static_cast<int>(cu_seqlens_.getStorageView().getDims().front()) - 1;
    }
    int getLocalRows() const noexcept { return static_cast<int>(indices_.getStorageView().getDims()[0]); }
    int getTotalWidth() const noexcept { return static_cast<int>(indices_.getStorageView().getDims()[1]); }
    bool getInt64Prefix() const noexcept {
        return cu_seqlens_.getStorageView().getNumericType() == FTRAIN_NUMERIC_TYPE_INT64;
    }
    std::int64_t getGlobalStart() const noexcept;
    int getWindowHalo() const noexcept;
    int getWindowSize() const noexcept;
    int getRatio() const noexcept;
    int getCompressedWidth() const noexcept;
    int getSequenceMajorRows() const noexcept;
    int getCompressedRows() const noexcept;
    int getCompressedBase() const noexcept;
    bool getForIndexerLoss() const noexcept;
    bool getCompressedIsSequenceMajor() const noexcept;
    bool getCompressedTopkIsPhysical() const noexcept;
    bool getMaskPaddingRows() const noexcept;

    // The prefix dtype selects the primitive. Shape, mode, and optional
    // buffers are bound in configure() and may vary on a cache hit.
    std::vector<std::uint64_t> getProblemKey() const;

  private:
    Tensor cu_seqlens_;
    Tensor cu_unpadded_;
    Tensor cu_compressed_;
    Tensor compressed_topk_;
    Tensor seq_to_rank_row_;
    Tensor indices_;
    Tensor topk_length_;
    Tensor physical_rows_;
    Tensor padding_mask_;
    Tensor window_indices_;
    Tensor global_start_;
    Tensor window_halo_;
    Tensor window_size_;
    Tensor ratio_;
    Tensor compressed_width_;
    Tensor sequence_major_rows_;
    Tensor compressed_rows_;
    Tensor compressed_base_;
    Tensor for_indexer_loss_;
    Tensor compressed_is_sequence_major_;
    Tensor compressed_topk_is_physical_;
    Tensor mask_padding_rows_;
};

}  // namespace ftrain

#endif
