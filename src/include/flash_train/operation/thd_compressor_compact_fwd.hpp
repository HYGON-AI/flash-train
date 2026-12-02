// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_OPERATION_THD_COMPRESSOR_COMPACT_FWD_HPP_
#define FTRAIN_OPERATION_THD_COMPRESSOR_COMPACT_FWD_HPP_

#include <utility>
#include <vector>

#include "flash_train/common.h"
#include "flash_train/operation/base.hpp"

namespace ftrain {

class ThdCompressorCompactFwdAttributes final {
  public:
    ThdCompressorCompactFwdAttributes() noexcept = default;
};

template<>
class OperationTraits<OperationKind::kThdCompressorCompactFwd> {
  public:
    using Id   = FTrainThdCompressorCompactFwdOpId;
    using Type = ThdCompressorCompactFwdAttributes;

    static constexpr PatternOperationId createPatternOperationId(Id id) noexcept {
        return PatternOperationId{id.opaque};
    }

    static PatternOperationNode createPatternOperationNode(FTrainTensorId hidden, FTrainTensorId halo,
                                                           FTrainTensorId cu_seqlens, FTrainTensorId compact,
                                                           FTrainTensorId group_ids, FTrainTensorId positions,
                                                           FTrainTensorId local_cu, FTrainTensorId local_cu_comp,
                                                           FTrainTensorId global_cu_comp, FTrainTensorId global_start,
                                                           FTrainTensorId ratio, FTrainTensorId compressor_halo) {
        std::vector<PatternOperandId> inputs = {
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(hidden),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(halo),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(cu_seqlens),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(global_start),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(ratio),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(compressor_halo)};
        std::vector<PatternOperandId> outputs = {
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(compact),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(group_ids),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(positions),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(local_cu),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(local_cu_comp),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(global_cu_comp)};
        return PatternOperationNode{OperationKind::kThdCompressorCompactFwd, std::move(inputs), std::move(outputs)};
    }
};

}  // namespace ftrain

#endif
