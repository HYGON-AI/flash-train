// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_OPERATION_THD_ATTENTION_INDICES_HPP_
#define FTRAIN_OPERATION_THD_ATTENTION_INDICES_HPP_

#include <utility>
#include <vector>

#include "flash_train/common.h"
#include "flash_train/operation/base.hpp"

namespace ftrain {

class ThdAttentionIndicesAttributes final {
  public:
    ThdAttentionIndicesAttributes() noexcept = default;
};

template<>
class OperationTraits<OperationKind::kThdAttentionIndices> {
  public:
    using Id   = FTrainThdAttentionIndicesOpId;
    using Type = ThdAttentionIndicesAttributes;

    static constexpr PatternOperationId createPatternOperationId(Id id) noexcept {
        return PatternOperationId{id.opaque};
    }

    static PatternOperationNode createPatternOperationNode(
        FTrainTensorId cu_seqlens, FTrainTensorId cu_unpadded, FTrainTensorId cu_compressed,
        FTrainTensorId compressed_topk, FTrainTensorId seq_to_rank_row, FTrainTensorId indices,
        FTrainTensorId topk_length, FTrainTensorId physical_rows, FTrainTensorId padding_mask,
        FTrainTensorId window_indices, FTrainTensorId global_start, FTrainTensorId window_halo,
        FTrainTensorId window_size, FTrainTensorId ratio, FTrainTensorId compressed_width,
        FTrainTensorId sequence_major_rows, FTrainTensorId compressed_rows, FTrainTensorId compressed_base,
        FTrainTensorId for_indexer_loss, FTrainTensorId compressed_is_sequence_major,
        FTrainTensorId compressed_topk_is_physical, FTrainTensorId mask_padding_rows) {
        std::vector<PatternOperandId> inputs = {
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(cu_seqlens),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(cu_unpadded),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(cu_compressed),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(compressed_topk),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(seq_to_rank_row),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(global_start),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(window_halo),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(window_size),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(ratio),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(compressed_width),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(sequence_major_rows),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(compressed_rows),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(compressed_base),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(for_indexer_loss),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(compressed_is_sequence_major),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(compressed_topk_is_physical),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(mask_padding_rows)};
        std::vector<PatternOperandId> outputs = {
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(indices),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(topk_length),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(physical_rows),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(padding_mask),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(window_indices)};
        return PatternOperationNode{OperationKind::kThdAttentionIndices, std::move(inputs), std::move(outputs)};
    }
};

}  // namespace ftrain

#endif
