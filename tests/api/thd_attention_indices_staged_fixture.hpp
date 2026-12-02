// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef FTRAIN_TESTS_THD_ATTENTION_INDICES_STAGED_FIXTURE_HPP_
#define FTRAIN_TESTS_THD_ATTENTION_INDICES_STAGED_FIXTURE_HPP_

#include <cstdint>

#include <flash_train/common.h>

#include "../support/staged_api.hpp"

namespace ftrain_test {

class ThdAttentionIndicesStagedTest : public StagedApiTest {
  protected:
    void SetUp() override {
        StagedApiTest::SetUp();
        ASSERT_EQ(ftrainPatternCreate(&pattern_), FTRAIN_STATUS_SUCCESS);

        // Register the operands in the reverse of the operation's argument order.
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &mask_padding_rows_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &compressed_topk_is_physical_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &compressed_is_sequence_major_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &for_indexer_loss_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &compressed_base_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &compressed_rows_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &sequence_major_rows_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &compressed_width_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &ratio_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &window_size_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &window_halo_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &global_start_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &window_indices_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &padding_mask_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &physical_rows_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &topk_length_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &indices_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &seq_to_rank_row_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &compressed_topk_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &cu_compressed_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &cu_unpadded_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &cu_seqlens_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddThdAttentionIndices(
                      pattern_, &thd_attention_indices_id_, cu_seqlens_id_, cu_unpadded_id_, cu_compressed_id_,
                      compressed_topk_id_, seq_to_rank_row_id_, indices_id_, topk_length_id_, physical_rows_id_,
                      padding_mask_id_, window_indices_id_, global_start_id_, window_halo_id_, window_size_id_,
                      ratio_id_, compressed_width_id_, sequence_major_rows_id_, compressed_rows_id_,
                      compressed_base_id_, for_indexer_loss_id_, compressed_is_sequence_major_id_,
                      compressed_topk_is_physical_id_, mask_padding_rows_id_),
                  FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainOpsCreate(&ops_, pattern_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternDestroy(pattern_), FTRAIN_STATUS_SUCCESS);
        pattern_ = nullptr;
    }

    bool setArgs(FTrainArgs args, FTrainStorageView cu_seqlens, FTrainStorageView cu_unpadded,
                 FTrainStorageView cu_compressed, FTrainStorageView compressed_topk, FTrainStorageView seq_to_rank_row,
                 FTrainStorageView indices, FTrainStorageView topk_length, FTrainStorageView physical_rows,
                 FTrainStorageView padding_mask, FTrainStorageView window_indices, FTrainStorageView global_start,
                 FTrainStorageView window_halo, FTrainStorageView window_size, FTrainStorageView ratio,
                 FTrainStorageView compressed_width, FTrainStorageView sequence_major_rows,
                 FTrainStorageView compressed_rows, FTrainStorageView compressed_base,
                 FTrainStorageView for_indexer_loss, FTrainStorageView compressed_is_sequence_major,
                 FTrainStorageView compressed_topk_is_physical, FTrainStorageView mask_padding_rows) {
        const FTrainStatus cu_seqlens_status       = ftrainArgsSetTensor(args, cu_seqlens_id_, cu_seqlens);
        const FTrainStatus cu_unpadded_status      = ftrainArgsSetTensor(args, cu_unpadded_id_, cu_unpadded);
        const FTrainStatus cu_compressed_status    = ftrainArgsSetTensor(args, cu_compressed_id_, cu_compressed);
        const FTrainStatus compressed_topk_status  = ftrainArgsSetTensor(args, compressed_topk_id_, compressed_topk);
        const FTrainStatus seq_to_rank_row_status  = ftrainArgsSetTensor(args, seq_to_rank_row_id_, seq_to_rank_row);
        const FTrainStatus indices_status          = ftrainArgsSetTensor(args, indices_id_, indices);
        const FTrainStatus topk_length_status      = ftrainArgsSetTensor(args, topk_length_id_, topk_length);
        const FTrainStatus physical_rows_status    = ftrainArgsSetTensor(args, physical_rows_id_, physical_rows);
        const FTrainStatus padding_mask_status     = ftrainArgsSetTensor(args, padding_mask_id_, padding_mask);
        const FTrainStatus window_indices_status   = ftrainArgsSetTensor(args, window_indices_id_, window_indices);
        const FTrainStatus global_start_status     = ftrainArgsSetTensor(args, global_start_id_, global_start);
        const FTrainStatus window_halo_status      = ftrainArgsSetTensor(args, window_halo_id_, window_halo);
        const FTrainStatus window_size_status      = ftrainArgsSetTensor(args, window_size_id_, window_size);
        const FTrainStatus ratio_status            = ftrainArgsSetTensor(args, ratio_id_, ratio);
        const FTrainStatus compressed_width_status = ftrainArgsSetTensor(args, compressed_width_id_, compressed_width);
        const FTrainStatus sequence_major_rows_status =
            ftrainArgsSetTensor(args, sequence_major_rows_id_, sequence_major_rows);
        const FTrainStatus compressed_rows_status  = ftrainArgsSetTensor(args, compressed_rows_id_, compressed_rows);
        const FTrainStatus compressed_base_status  = ftrainArgsSetTensor(args, compressed_base_id_, compressed_base);
        const FTrainStatus for_indexer_loss_status = ftrainArgsSetTensor(args, for_indexer_loss_id_, for_indexer_loss);
        const FTrainStatus compressed_is_sequence_major_status =
            ftrainArgsSetTensor(args, compressed_is_sequence_major_id_, compressed_is_sequence_major);
        const FTrainStatus compressed_topk_is_physical_status =
            ftrainArgsSetTensor(args, compressed_topk_is_physical_id_, compressed_topk_is_physical);
        const FTrainStatus mask_padding_rows_status =
            ftrainArgsSetTensor(args, mask_padding_rows_id_, mask_padding_rows);
        const FTrainStatus op_status = ftrainArgsSetThdAttentionIndices(args, thd_attention_indices_id_);
        EXPECT_EQ(cu_seqlens_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(cu_unpadded_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(cu_compressed_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(compressed_topk_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(seq_to_rank_row_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(indices_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(topk_length_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(physical_rows_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(padding_mask_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(window_indices_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(global_start_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(window_halo_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(window_size_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(ratio_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(compressed_width_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(sequence_major_rows_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(compressed_rows_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(compressed_base_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(for_indexer_loss_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(compressed_is_sequence_major_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(compressed_topk_is_physical_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(mask_padding_rows_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(op_status, FTRAIN_STATUS_SUCCESS);
        return cu_seqlens_status == FTRAIN_STATUS_SUCCESS && cu_unpadded_status == FTRAIN_STATUS_SUCCESS &&
               cu_compressed_status == FTRAIN_STATUS_SUCCESS && compressed_topk_status == FTRAIN_STATUS_SUCCESS &&
               seq_to_rank_row_status == FTRAIN_STATUS_SUCCESS && indices_status == FTRAIN_STATUS_SUCCESS &&
               topk_length_status == FTRAIN_STATUS_SUCCESS && physical_rows_status == FTRAIN_STATUS_SUCCESS &&
               padding_mask_status == FTRAIN_STATUS_SUCCESS && window_indices_status == FTRAIN_STATUS_SUCCESS &&
               global_start_status == FTRAIN_STATUS_SUCCESS && window_halo_status == FTRAIN_STATUS_SUCCESS &&
               window_size_status == FTRAIN_STATUS_SUCCESS && ratio_status == FTRAIN_STATUS_SUCCESS &&
               compressed_width_status == FTRAIN_STATUS_SUCCESS &&
               sequence_major_rows_status == FTRAIN_STATUS_SUCCESS && compressed_rows_status == FTRAIN_STATUS_SUCCESS &&
               compressed_base_status == FTRAIN_STATUS_SUCCESS && for_indexer_loss_status == FTRAIN_STATUS_SUCCESS &&
               compressed_is_sequence_major_status == FTRAIN_STATUS_SUCCESS &&
               compressed_topk_is_physical_status == FTRAIN_STATUS_SUCCESS &&
               mask_padding_rows_status == FTRAIN_STATUS_SUCCESS && op_status == FTRAIN_STATUS_SUCCESS;
    }

    static FTrainStorageView hostScalar(const std::int64_t& value) {
        return makeView(const_cast<std::int64_t*>(&value), nullptr, 0, FTRAIN_NUMERIC_TYPE_INT64,
                        FTRAIN_INDEX_TYPE_CONTINUOUS, true);
    }

    static FTrainStorageView hostScalar(const std::uint8_t& value) {
        return makeView(const_cast<std::uint8_t*>(&value), nullptr, 0, FTRAIN_NUMERIC_TYPE_UINT8,
                        FTRAIN_INDEX_TYPE_CONTINUOUS, true);
    }

    FTrainTensorId cu_seqlens_id_{};
    FTrainTensorId cu_unpadded_id_{};
    FTrainTensorId cu_compressed_id_{};
    FTrainTensorId compressed_topk_id_{};
    FTrainTensorId seq_to_rank_row_id_{};
    FTrainTensorId indices_id_{};
    FTrainTensorId topk_length_id_{};
    FTrainTensorId physical_rows_id_{};
    FTrainTensorId padding_mask_id_{};
    FTrainTensorId window_indices_id_{};
    FTrainTensorId global_start_id_{};
    FTrainTensorId window_halo_id_{};
    FTrainTensorId window_size_id_{};
    FTrainTensorId ratio_id_{};
    FTrainTensorId compressed_width_id_{};
    FTrainTensorId sequence_major_rows_id_{};
    FTrainTensorId compressed_rows_id_{};
    FTrainTensorId compressed_base_id_{};
    FTrainTensorId for_indexer_loss_id_{};
    FTrainTensorId compressed_is_sequence_major_id_{};
    FTrainTensorId compressed_topk_is_physical_id_{};
    FTrainTensorId mask_padding_rows_id_{};
    FTrainThdAttentionIndicesOpId thd_attention_indices_id_{};
};

}  // namespace ftrain_test

#endif  // FTRAIN_TESTS_THD_ATTENTION_INDICES_STAGED_FIXTURE_HPP_
