// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_THD_ATTENTION_INDICES_HPP_
#define FTRAIN_DSA_THD_ATTENTION_INDICES_HPP_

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

// One THD attention indices call's parameters as a support checklist: walking the getters is the whole
// list of properties an implementation needs to decide whether it supports the call. Each local row
// lists the indices it attends to: its causal window of window_size tokens, whose indices count from
// the window_halo rows before the rank's own, then, with compressed_topk, the compressed keys the row
// holds of its selection, or without one every compressed key of its sequence up to the row, and
// topk_length holds their count; with physical_rows instead, the call is in indexer-loss mode: the
// selected keys come first, each with its physical row written, and the window follows them. A row
// outside every sequence holds index 0 alone in the ordinary modes and -1 everywhere in indexer-loss
// mode; a padding row, which cu_unpadded marks in padding_mask, keeps its list like any other. The
// scalars are the C API's values, which develop read as host tensors; the C API derives indexer-loss
// mode from physical_rows and the sequence-major row count from the compressed layout, and selects keys
// in sequence order, masks no padding row and writes no window indices. The tensors are args' own: args
// must outlive the Problem. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are
// inconsistent, such as a Tensor whose memory is null, and with FTRAIN_STATUS_OVERFLOW when a tensor's
// byte size does not fit in uint64_t.
class ThdAttentionIndicesProblem final {
  public:
    explicit ThdAttentionIndicesProblem(const FTrainDSAThdAttentionIndicesArgs& args, const Device& device,
                                        const Restrictions& restrictions);

    const void* getCuSeqlens() const noexcept { return cu_seqlens_.memory; }
    const void* getCuUnpadded() const noexcept { return cu_unpadded_ == nullptr ? nullptr : cu_unpadded_->memory; }
    const int32_t* getCompressedTopk() const noexcept {
        return static_cast<const int32_t*>(compressed_topk_ == nullptr ? nullptr : compressed_topk_->memory);
    }
    const int32_t* getSeqToRankRow() const noexcept {
        return static_cast<const int32_t*>(seq_to_rank_row_ == nullptr ? nullptr : seq_to_rank_row_->memory);
    }
    int32_t* getIndices() const noexcept { return static_cast<int32_t*>(indices_.memory); }
    int32_t* getTopkLength() const noexcept {
        return static_cast<int32_t*>(topk_length_ == nullptr ? nullptr : topk_length_->memory);
    }
    int32_t* getPhysicalRows() const noexcept {
        return static_cast<int32_t*>(physical_rows_ == nullptr ? nullptr : physical_rows_->memory);
    }
    bool* getPaddingMask() const noexcept {
        return static_cast<bool*>(padding_mask_ == nullptr ? nullptr : padding_mask_->memory);
    }
    // The C API writes no window indices.
    int32_t* getWindowIndices() const noexcept { return nullptr; }
    int getNumSequences() const noexcept { return static_cast<int>(cu_seqlens_.dims[0]) - 1; }
    int getLocalRows() const noexcept { return static_cast<int>(indices_.dims[0]); }
    int getTotalWidth() const noexcept { return static_cast<int>(indices_.dims[1]); }
    bool getInt64Prefix() const noexcept { return cu_seqlens_.data_type == FTRAIN_DATA_TYPE_INT64; }
    const void* getCuCompressed() const noexcept {
        return cu_compressed_ == nullptr ? getCuSeqlens() : cu_compressed_->memory;
    }
    std::int64_t getGlobalStart() const noexcept { return global_start_; }
    int getWindowHalo() const noexcept { return static_cast<int>(window_halo_); }
    int getWindowSize() const noexcept { return static_cast<int>(window_size_); }
    int getRatio() const noexcept { return static_cast<int>(ratio_); }
    int getCompressedWidth() const noexcept { return static_cast<int>(compressed_width_); }
    // The sequence-major row count: the compressed rows while they are addressed sequence-major, else the rank map's
    // rows, else none.
    int getSequenceMajorRows() const noexcept {
        return static_cast<int>(compressed_is_sequence_major_ ? static_cast<std::int64_t>(compressed_rows_)
                                : seq_to_rank_row_ == nullptr ? 0
                                                              : static_cast<std::int64_t>(seq_to_rank_row_->dims[0]));
    }
    int getCompressedRows() const noexcept { return static_cast<int>(compressed_rows_); }
    int getCompressedBase() const noexcept { return static_cast<int>(compressed_base_); }
    // Indexer-loss mode is the call's: physical_rows is there for it alone.
    bool getForIndexerLoss() const noexcept { return physical_rows_ != nullptr; }
    bool getCompressedIsSequenceMajor() const noexcept { return compressed_is_sequence_major_; }
    // The C API selects compressed keys in sequence order.
    bool getCompressedTopkIsPhysical() const noexcept { return false; }
    // A padding row keeps its window under the C API: only its mask entry says it is padding.
    bool getMaskPaddingRows() const noexcept { return false; }

    // The device the call runs on and what the support rules read of it.
    const Device& getDevice() const noexcept { return device_; }

    // The process's Restrictions, which the selection and the implementations read.
    const Restrictions& getRestrictions() const noexcept { return restrictions_; }

  private:
    const FTrainTensor& cu_seqlens_;
    const FTrainTensor* cu_unpadded_;
    const FTrainTensor* cu_compressed_;
    const FTrainTensor* compressed_topk_;
    const FTrainTensor* seq_to_rank_row_;
    const FTrainTensor& indices_;
    const FTrainTensor* topk_length_;
    const FTrainTensor* physical_rows_;
    const FTrainTensor* padding_mask_;
    int64_t global_start_{};
    int64_t window_halo_{};
    int64_t window_size_{};
    int64_t ratio_{};
    int64_t compressed_width_{};
    int64_t compressed_rows_{};
    int64_t compressed_base_{};
    bool compressed_is_sequence_major_{};
    Device device_;
    Restrictions restrictions_;
};

}  // namespace dsa
}  // namespace ftrain

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainDSAThdAttentionIndicesPlanStruct final {
    // Converts args into the Problem of one THD attention indices call, then takes the Primitives that
    // support it, each configured for that Problem: the generic implementation first, then the
    // implementations the finds select for it, falling back to every one that supports it, and never a
    // null one. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, with
    // FTRAIN_STATUS_UNSUPPORTED when the generic implementation does not support them, and with
    // FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current device.
    explicit FTrainDSAThdAttentionIndicesPlanStruct(const FTrainDSAThdAttentionIndicesArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

    // The name of the implementation behind the Primitive at index, which is below the number of
    // Primitives.
    const char* getPrimitiveName(uint32_t index) const noexcept { return primitives[index]->getName(); }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

#endif
