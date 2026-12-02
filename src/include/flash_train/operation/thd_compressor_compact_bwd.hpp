// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_OPERATION_THD_COMPRESSOR_COMPACT_BWD_HPP_
#define FTRAIN_OPERATION_THD_COMPRESSOR_COMPACT_BWD_HPP_

#include <utility>
#include <vector>

#include "flash_train/common.h"
#include "flash_train/operation/base.hpp"

namespace ftrain {

class ThdCompressorCompactBwdAttributes final {
  public:
    ThdCompressorCompactBwdAttributes() noexcept = default;
};

template<>
class OperationTraits<OperationKind::kThdCompressorCompactBwd> {
  public:
    using Id   = FTrainThdCompressorCompactBwdOpId;
    using Type = ThdCompressorCompactBwdAttributes;

    static constexpr PatternOperationId createPatternOperationId(Id id) noexcept {
        return PatternOperationId{id.opaque};
    }

    static PatternOperationNode createPatternOperationNode(FTrainTensorId grad_compact, FTrainTensorId cu_seqlens,
                                                           FTrainTensorId grad_hidden, FTrainTensorId grad_halo,
                                                           FTrainTensorId global_start, FTrainTensorId ratio,
                                                           FTrainTensorId compressor_halo) {
        std::vector<PatternOperandId> inputs = {
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(grad_compact),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(cu_seqlens),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(global_start),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(ratio),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(compressor_halo)};
        std::vector<PatternOperandId> outputs = {
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(grad_hidden),
            OperandTraits<OperandKind::kTensor>::createPatternOperandId(grad_halo)};
        return PatternOperationNode{OperationKind::kThdCompressorCompactBwd, std::move(inputs), std::move(outputs)};
    }
};

}  // namespace ftrain

#endif
