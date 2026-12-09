// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <memory>

#include <gtest/gtest.h>

#include "flash_train/engine.hpp"
#include "flash_train/family/thd_compressor_rank_row/family.hpp"
#include "flash_train/family/thd_compressor_rank_row/finder.hpp"
#include "flash_train/handle.hpp"
#include "flash_train/pattern.hpp"

namespace ftrain {
namespace {

PatternBuilder makeThdCompressorRankRowPattern() {
    PatternBuilder pattern;
    const FTrainTensorId capacity        = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId compressor_halo = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId ratio           = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId cp_size         = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId local_rows      = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId rank_rows       = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId cu_seqlens_comp = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId cu_seqlens      = pattern.addOperand<OperandKind::kTensor>();
    static_cast<void>(pattern.addOperation<OperationKind::kThdCompressorRankRow>(
        cu_seqlens, cu_seqlens_comp, rank_rows, local_rows, cp_size, ratio, compressor_halo, capacity));
    return pattern;
}

TEST(ThdCompressorRankRowFamilyTest, RegistersItsOwnPatternAndPrecisions) {
    const OpsEngine<ThdCompressorRankRowFamily, ThdCompressorRankRowRegistrationOrderFinder> engine;
    const Pattern& supported = engine.getPattern();
    ASSERT_EQ(supported.getNumOps(), 1U);
    ASSERT_EQ(supported.getNumOperands(), 8U);
    for (std::size_t operand_index = 0; operand_index < supported.getNumOperands(); ++operand_index) {
        EXPECT_EQ(supported.getOperandNode(PatternOperandId{operand_index}).getKind(), OperandKind::kTensor);
    }
    EXPECT_EQ(supported.getOpNode(PatternOperationId{0}).getKind(), OperationKind::kThdCompressorRankRow);

    const PatternBuilder user_pattern = makeThdCompressorRankRowPattern();
    const PatternKey key              = user_pattern.buildPattern().getKey();
    EXPECT_EQ(supported.getKey(), key);

    const std::shared_ptr<const OpsEngineBase> registered = getGlobalHandle().findOpsEngine(key);
    ASSERT_NE(registered, nullptr);
    EXPECT_EQ(registered->getPattern().getKey(), key);

    const auto records = ThdCompressorRankRowFamily::makeRecords();
    ASSERT_EQ(records.size(), 1U);
    EXPECT_STREQ(records[0]->getName(), "Int32ThdCompressorRankRow");
}

}  // namespace
}  // namespace ftrain
