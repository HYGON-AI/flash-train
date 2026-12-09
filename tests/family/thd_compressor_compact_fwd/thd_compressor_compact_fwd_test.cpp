// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <memory>

#include <gtest/gtest.h>

#include "flash_train/engine.hpp"
#include "flash_train/family/thd_compressor_compact_fwd/family.hpp"
#include "flash_train/family/thd_compressor_compact_fwd/finder.hpp"
#include "flash_train/handle.hpp"
#include "flash_train/pattern.hpp"

namespace ftrain {
namespace {

PatternBuilder makeThdCompressorCompactFwdPattern() {
    PatternBuilder pattern;
    const FTrainTensorId compressor_halo = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId ratio           = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId global_start    = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId global_cu_comp  = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId local_cu_comp   = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId local_cu        = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId positions       = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId group_ids       = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId compact         = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId cu_seqlens      = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId halo            = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId hidden          = pattern.addOperand<OperandKind::kTensor>();
    static_cast<void>(pattern.addOperation<OperationKind::kThdCompressorCompactFwd>(
        hidden, halo, cu_seqlens, compact, group_ids, positions, local_cu, local_cu_comp, global_cu_comp, global_start,
        ratio, compressor_halo));
    return pattern;
}

TEST(ThdCompressorCompactFwdFamilyTest, RegistersItsOwnPatternAndPrecisions) {
    const OpsEngine<ThdCompressorCompactFwdFamily, ThdCompressorCompactFwdRegistrationOrderFinder> engine;
    const Pattern& supported = engine.getPattern();
    ASSERT_EQ(supported.getNumOps(), 1U);
    ASSERT_EQ(supported.getNumOperands(), 12U);
    for (std::size_t operand_index = 0; operand_index < supported.getNumOperands(); ++operand_index) {
        EXPECT_EQ(supported.getOperandNode(PatternOperandId{operand_index}).getKind(), OperandKind::kTensor);
    }
    EXPECT_EQ(supported.getOpNode(PatternOperationId{0}).getKind(), OperationKind::kThdCompressorCompactFwd);

    const PatternBuilder user_pattern = makeThdCompressorCompactFwdPattern();
    const PatternKey key              = user_pattern.buildPattern().getKey();
    EXPECT_EQ(supported.getKey(), key);

    const std::shared_ptr<const OpsEngineBase> registered = getGlobalHandle().findOpsEngine(key);
    ASSERT_NE(registered, nullptr);
    EXPECT_EQ(registered->getPattern().getKey(), key);

    const auto records = ThdCompressorCompactFwdFamily::makeRecords();
    ASSERT_EQ(records.size(), 3U);
    EXPECT_STREQ(records[0]->getName(), "Bf16ThdCompressorCompactFwd");
    EXPECT_STREQ(records[1]->getName(), "Fp16ThdCompressorCompactFwd");
    EXPECT_STREQ(records[2]->getName(), "Fp32ThdCompressorCompactFwd");
}

}  // namespace
}  // namespace ftrain
