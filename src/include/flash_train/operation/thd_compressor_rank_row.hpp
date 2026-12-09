// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_OPERATION_THD_COMPRESSOR_RANK_ROW_HPP_
#define FTRAIN_OPERATION_THD_COMPRESSOR_RANK_ROW_HPP_

#include <utility>
#include <vector>

#include "flash_train/common.h"
#include "flash_train/operation/base.hpp"

namespace ftrain {

class ThdCompressorRankRowAttributes final {
  public:
    ThdCompressorRankRowAttributes() noexcept = default;
};

template<>
class OperationTraits<OperationKind::kThdCompressorRankRow> {
  public:
    using Id   = FTrainThdCompressorRankRowOpId;
    using Type = ThdCompressorRankRowAttributes;

    static constexpr PatternOperationId createPatternOperationId(Id id) noexcept {
        return PatternOperationId{id.opaque};
    }

    static PatternOperationNode createPatternOperationNode(FTrainTensorId cu_seqlens, FTrainTensorId cu_seqlens_comp,
                                                           FTrainTensorId rank_rows, FTrainTensorId local_rows,
                                                           FTrainTensorId cp_size, FTrainTensorId ratio,
                                                           FTrainTensorId compressor_halo, FTrainTensorId capacity) {
        std::vector<PatternOperandId> inputs = {
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(cu_seqlens),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(cu_seqlens_comp),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(local_rows),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(cp_size),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(ratio),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(compressor_halo),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(capacity)};
        std::vector<PatternOperandId> outputs = {
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(rank_rows)};
        return PatternOperationNode{OperationKind::kThdCompressorRankRow, std::move(inputs), std::move(outputs)};
    }
};

}  // namespace ftrain

#endif
