// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef FTRAIN_TESTS_THD_COMPRESSOR_RANK_ROW_STAGED_FIXTURE_HPP_
#define FTRAIN_TESTS_THD_COMPRESSOR_RANK_ROW_STAGED_FIXTURE_HPP_

#include <cstdint>

#include <flash_train/common.h>

#include "../support/staged_api.hpp"

namespace ftrain_test {

class ThdCompressorRankRowStagedTest : public StagedApiTest {
  protected:
    void SetUp() override {
        StagedApiTest::SetUp();
        ASSERT_EQ(ftrainPatternCreate(&pattern_), FTRAIN_STATUS_SUCCESS);

        // Register the operands in the reverse of the operation's argument order.
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &capacity_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &compressor_halo_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &ratio_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &cp_size_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &local_rows_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &rank_rows_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &cu_seqlens_comp_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &cu_seqlens_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddThdCompressorRankRow(pattern_, &thd_compressor_rank_row_id_, cu_seqlens_id_,
                                                       cu_seqlens_comp_id_, rank_rows_id_, local_rows_id_, cp_size_id_,
                                                       ratio_id_, compressor_halo_id_, capacity_id_),
                  FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainOpsCreate(&ops_, pattern_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternDestroy(pattern_), FTRAIN_STATUS_SUCCESS);
        pattern_ = nullptr;
    }

    bool setArgs(FTrainArgs args, FTrainStorageView cu_seqlens, FTrainStorageView cu_seqlens_comp,
                 FTrainStorageView rank_rows, FTrainStorageView local_rows, FTrainStorageView cp_size,
                 FTrainStorageView ratio, FTrainStorageView compressor_halo, FTrainStorageView capacity) {
        const FTrainStatus cu_seqlens_status      = ftrainArgsSetTensor(args, cu_seqlens_id_, cu_seqlens);
        const FTrainStatus cu_seqlens_comp_status = ftrainArgsSetTensor(args, cu_seqlens_comp_id_, cu_seqlens_comp);
        const FTrainStatus rank_rows_status       = ftrainArgsSetTensor(args, rank_rows_id_, rank_rows);
        const FTrainStatus local_rows_status      = ftrainArgsSetTensor(args, local_rows_id_, local_rows);
        const FTrainStatus cp_size_status         = ftrainArgsSetTensor(args, cp_size_id_, cp_size);
        const FTrainStatus ratio_status           = ftrainArgsSetTensor(args, ratio_id_, ratio);
        const FTrainStatus compressor_halo_status = ftrainArgsSetTensor(args, compressor_halo_id_, compressor_halo);
        const FTrainStatus capacity_status        = ftrainArgsSetTensor(args, capacity_id_, capacity);
        const FTrainStatus op_status = ftrainArgsSetThdCompressorRankRow(args, thd_compressor_rank_row_id_);
        EXPECT_EQ(cu_seqlens_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(cu_seqlens_comp_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(rank_rows_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(local_rows_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(cp_size_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(ratio_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(compressor_halo_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(capacity_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(op_status, FTRAIN_STATUS_SUCCESS);
        return cu_seqlens_status == FTRAIN_STATUS_SUCCESS && cu_seqlens_comp_status == FTRAIN_STATUS_SUCCESS &&
               rank_rows_status == FTRAIN_STATUS_SUCCESS && local_rows_status == FTRAIN_STATUS_SUCCESS &&
               cp_size_status == FTRAIN_STATUS_SUCCESS && ratio_status == FTRAIN_STATUS_SUCCESS &&
               compressor_halo_status == FTRAIN_STATUS_SUCCESS && capacity_status == FTRAIN_STATUS_SUCCESS &&
               op_status == FTRAIN_STATUS_SUCCESS;
    }

    static FTrainStorageView hostScalar(const std::int64_t& value) {
        return makeView(const_cast<std::int64_t*>(&value), nullptr, 0, FTRAIN_NUMERIC_TYPE_INT64,
                        FTRAIN_INDEX_TYPE_CONTINUOUS, true);
    }

    FTrainTensorId cu_seqlens_id_{};
    FTrainTensorId cu_seqlens_comp_id_{};
    FTrainTensorId rank_rows_id_{};
    FTrainTensorId local_rows_id_{};
    FTrainTensorId cp_size_id_{};
    FTrainTensorId ratio_id_{};
    FTrainTensorId compressor_halo_id_{};
    FTrainTensorId capacity_id_{};
    FTrainThdCompressorRankRowOpId thd_compressor_rank_row_id_{};
};

}  // namespace ftrain_test

#endif  // FTRAIN_TESTS_THD_COMPRESSOR_RANK_ROW_STAGED_FIXTURE_HPP_
