// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef FTRAIN_TESTS_THD_COMPRESSOR_COMPACT_FWD_STAGED_FIXTURE_HPP_
#define FTRAIN_TESTS_THD_COMPRESSOR_COMPACT_FWD_STAGED_FIXTURE_HPP_

#include <cstdint>

#include <flash_train/common.h>

#include "../support/staged_api.hpp"

namespace ftrain_test {

class ThdCompressorCompactFwdStagedTest : public StagedApiTest {
  protected:
    void SetUp() override {
        StagedApiTest::SetUp();
        ASSERT_EQ(ftrainPatternCreate(&pattern_), FTRAIN_STATUS_SUCCESS);

        // Register the operands in the reverse of the operation's argument order.
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &compressor_halo_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &ratio_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &global_start_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &global_cu_comp_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &local_cu_comp_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &local_cu_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &positions_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &group_ids_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &compact_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &cu_seqlens_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &halo_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &hidden_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddThdCompressorCompactFwd(
                      pattern_, &thd_compressor_compact_fwd_id_, hidden_id_, halo_id_, cu_seqlens_id_, compact_id_,
                      group_ids_id_, positions_id_, local_cu_id_, local_cu_comp_id_, global_cu_comp_id_,
                      global_start_id_, ratio_id_, compressor_halo_id_),
                  FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainOpsCreate(&ops_, pattern_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternDestroy(pattern_), FTRAIN_STATUS_SUCCESS);
        pattern_ = nullptr;
    }

    bool setArgs(FTrainArgs args, FTrainStorageView hidden, FTrainStorageView halo, FTrainStorageView cu_seqlens,
                 FTrainStorageView compact, FTrainStorageView group_ids, FTrainStorageView positions,
                 FTrainStorageView local_cu, FTrainStorageView local_cu_comp, FTrainStorageView global_cu_comp,
                 FTrainStorageView global_start, FTrainStorageView ratio, FTrainStorageView compressor_halo) {
        const FTrainStatus hidden_status          = ftrainArgsSetTensor(args, hidden_id_, hidden);
        const FTrainStatus halo_status            = ftrainArgsSetTensor(args, halo_id_, halo);
        const FTrainStatus cu_seqlens_status      = ftrainArgsSetTensor(args, cu_seqlens_id_, cu_seqlens);
        const FTrainStatus compact_status         = ftrainArgsSetTensor(args, compact_id_, compact);
        const FTrainStatus group_ids_status       = ftrainArgsSetTensor(args, group_ids_id_, group_ids);
        const FTrainStatus positions_status       = ftrainArgsSetTensor(args, positions_id_, positions);
        const FTrainStatus local_cu_status        = ftrainArgsSetTensor(args, local_cu_id_, local_cu);
        const FTrainStatus local_cu_comp_status   = ftrainArgsSetTensor(args, local_cu_comp_id_, local_cu_comp);
        const FTrainStatus global_cu_comp_status  = ftrainArgsSetTensor(args, global_cu_comp_id_, global_cu_comp);
        const FTrainStatus global_start_status    = ftrainArgsSetTensor(args, global_start_id_, global_start);
        const FTrainStatus ratio_status           = ftrainArgsSetTensor(args, ratio_id_, ratio);
        const FTrainStatus compressor_halo_status = ftrainArgsSetTensor(args, compressor_halo_id_, compressor_halo);
        const FTrainStatus op_status = ftrainArgsSetThdCompressorCompactFwd(args, thd_compressor_compact_fwd_id_);
        EXPECT_EQ(hidden_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(halo_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(cu_seqlens_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(compact_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(group_ids_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(positions_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(local_cu_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(local_cu_comp_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(global_cu_comp_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(global_start_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(ratio_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(compressor_halo_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(op_status, FTRAIN_STATUS_SUCCESS);
        return hidden_status == FTRAIN_STATUS_SUCCESS && halo_status == FTRAIN_STATUS_SUCCESS &&
               cu_seqlens_status == FTRAIN_STATUS_SUCCESS && compact_status == FTRAIN_STATUS_SUCCESS &&
               group_ids_status == FTRAIN_STATUS_SUCCESS && positions_status == FTRAIN_STATUS_SUCCESS &&
               local_cu_status == FTRAIN_STATUS_SUCCESS && local_cu_comp_status == FTRAIN_STATUS_SUCCESS &&
               global_cu_comp_status == FTRAIN_STATUS_SUCCESS && global_start_status == FTRAIN_STATUS_SUCCESS &&
               ratio_status == FTRAIN_STATUS_SUCCESS && compressor_halo_status == FTRAIN_STATUS_SUCCESS &&
               op_status == FTRAIN_STATUS_SUCCESS;
    }

    static FTrainStorageView hostScalar(const std::int64_t& value) {
        return makeView(const_cast<std::int64_t*>(&value), nullptr, 0, FTRAIN_NUMERIC_TYPE_INT64,
                        FTRAIN_INDEX_TYPE_CONTINUOUS, true);
    }

    FTrainTensorId hidden_id_{};
    FTrainTensorId halo_id_{};
    FTrainTensorId cu_seqlens_id_{};
    FTrainTensorId compact_id_{};
    FTrainTensorId group_ids_id_{};
    FTrainTensorId positions_id_{};
    FTrainTensorId local_cu_id_{};
    FTrainTensorId local_cu_comp_id_{};
    FTrainTensorId global_cu_comp_id_{};
    FTrainTensorId global_start_id_{};
    FTrainTensorId ratio_id_{};
    FTrainTensorId compressor_halo_id_{};
    FTrainThdCompressorCompactFwdOpId thd_compressor_compact_fwd_id_{};
};

}  // namespace ftrain_test

#endif  // FTRAIN_TESTS_THD_COMPRESSOR_COMPACT_FWD_STAGED_FIXTURE_HPP_
