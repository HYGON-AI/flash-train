// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <memory>

#include <gtest/gtest.h>

#include "flash_train/engine.hpp"
#include "flash_train/family/thd_attention_indices/family.hpp"
#include "flash_train/family/thd_attention_indices/finder.hpp"
#include "flash_train/handle.hpp"
#include "flash_train/pattern.hpp"

namespace ftrain {
namespace {

PatternBuilder makeThdAttentionIndicesPattern() {
    PatternBuilder pattern;
    const FTrainTensorId mask_padding_rows            = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId compressed_topk_is_physical  = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId compressed_is_sequence_major = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId for_indexer_loss             = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId compressed_base              = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId compressed_rows              = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId sequence_major_rows          = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId compressed_width             = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId ratio                        = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId window_size                  = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId window_halo                  = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId global_start                 = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId window_indices               = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId padding_mask                 = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId physical_rows                = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId topk_length                  = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId indices                      = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId seq_to_rank_row              = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId compressed_topk              = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId cu_compressed                = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId cu_unpadded                  = pattern.addOperand<OperandKind::kTensor>();
    const FTrainTensorId cu_seqlens                   = pattern.addOperand<OperandKind::kTensor>();
    static_cast<void>(pattern.addOperation<OperationKind::kThdAttentionIndices>(
        cu_seqlens, cu_unpadded, cu_compressed, compressed_topk, seq_to_rank_row, indices, topk_length, physical_rows,
        padding_mask, window_indices, global_start, window_halo, window_size, ratio, compressed_width,
        sequence_major_rows, compressed_rows, compressed_base, for_indexer_loss, compressed_is_sequence_major,
        compressed_topk_is_physical, mask_padding_rows));
    return pattern;
}

TEST(ThdAttentionIndicesFamilyTest, RegistersItsOwnPatternAndPrecisions) {
    const OpsEngine<ThdAttentionIndicesFamily, ThdAttentionIndicesRegistrationOrderFinder> engine;
    const Pattern& supported = engine.getPattern();
    ASSERT_EQ(supported.getNumOps(), 1U);
    ASSERT_EQ(supported.getNumOperands(), 22U);
    for (std::size_t operand_index = 0; operand_index < supported.getNumOperands(); ++operand_index) {
        EXPECT_EQ(supported.getOperandNode(PatternOperandId{operand_index}).getKind(), OperandKind::kTensor);
    }
    EXPECT_EQ(supported.getOpNode(PatternOperationId{0}).getKind(), OperationKind::kThdAttentionIndices);

    const PatternBuilder user_pattern = makeThdAttentionIndicesPattern();
    const PatternKey key              = user_pattern.buildPattern().getKey();
    EXPECT_EQ(supported.getKey(), key);

    const std::shared_ptr<const OpsEngineBase> registered = getGlobalHandle().findOpsEngine(key);
    ASSERT_NE(registered, nullptr);
    EXPECT_EQ(registered->getPattern().getKey(), key);

    const auto records = ThdAttentionIndicesFamily::makeRecords();
    ASSERT_EQ(records.size(), 2U);
    EXPECT_STREQ(records[0]->getName(), "Int32ThdAttentionIndices");
    EXPECT_STREQ(records[1]->getName(), "Int64ThdAttentionIndices");
}

}  // namespace
}  // namespace ftrain
