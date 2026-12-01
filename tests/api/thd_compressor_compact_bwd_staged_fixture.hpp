// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef FTRAIN_TESTS_THD_COMPRESSOR_COMPACT_BWD_STAGED_FIXTURE_HPP_
#define FTRAIN_TESTS_THD_COMPRESSOR_COMPACT_BWD_STAGED_FIXTURE_HPP_

#include <cstdint>

#include <flash_train/common.h>

#include "../support/staged_api.hpp"

namespace ftrain_test {

class ThdCompressorCompactBwdStagedTest : public StagedApiTest {
  protected:
    void SetUp() override {
        StagedApiTest::SetUp();
        ASSERT_EQ(ftrainPatternCreate(&pattern_), FTRAIN_STATUS_SUCCESS);

        // Register the operands in the reverse of the operation's argument order.
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &compressor_halo_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &ratio_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &global_start_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &grad_halo_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &grad_hidden_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &cu_seqlens_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddTensor(pattern_, &grad_compact_id_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternAddThdCompressorCompactBwd(pattern_, &thd_compressor_compact_bwd_id_, grad_compact_id_,
                                                          cu_seqlens_id_, grad_hidden_id_, grad_halo_id_,
                                                          global_start_id_, ratio_id_, compressor_halo_id_),
                  FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainOpsCreate(&ops_, pattern_), FTRAIN_STATUS_SUCCESS);
        ASSERT_EQ(ftrainPatternDestroy(pattern_), FTRAIN_STATUS_SUCCESS);
        pattern_ = nullptr;
    }

    bool setArgs(FTrainArgs args, FTrainStorageView grad_compact, FTrainStorageView cu_seqlens,
                 FTrainStorageView grad_hidden, FTrainStorageView grad_halo, FTrainStorageView global_start,
                 FTrainStorageView ratio, FTrainStorageView compressor_halo) {
        const FTrainStatus grad_compact_status    = ftrainArgsSetTensor(args, grad_compact_id_, grad_compact);
        const FTrainStatus cu_seqlens_status      = ftrainArgsSetTensor(args, cu_seqlens_id_, cu_seqlens);
        const FTrainStatus grad_hidden_status     = ftrainArgsSetTensor(args, grad_hidden_id_, grad_hidden);
        const FTrainStatus grad_halo_status       = ftrainArgsSetTensor(args, grad_halo_id_, grad_halo);
        const FTrainStatus global_start_status    = ftrainArgsSetTensor(args, global_start_id_, global_start);
        const FTrainStatus ratio_status           = ftrainArgsSetTensor(args, ratio_id_, ratio);
        const FTrainStatus compressor_halo_status = ftrainArgsSetTensor(args, compressor_halo_id_, compressor_halo);
        const FTrainStatus op_status = ftrainArgsSetThdCompressorCompactBwd(args, thd_compressor_compact_bwd_id_);
        EXPECT_EQ(grad_compact_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(cu_seqlens_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(grad_hidden_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(grad_halo_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(global_start_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(ratio_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(compressor_halo_status, FTRAIN_STATUS_SUCCESS);
        EXPECT_EQ(op_status, FTRAIN_STATUS_SUCCESS);
        return grad_compact_status == FTRAIN_STATUS_SUCCESS && cu_seqlens_status == FTRAIN_STATUS_SUCCESS &&
               grad_hidden_status == FTRAIN_STATUS_SUCCESS && grad_halo_status == FTRAIN_STATUS_SUCCESS &&
               global_start_status == FTRAIN_STATUS_SUCCESS && ratio_status == FTRAIN_STATUS_SUCCESS &&
               compressor_halo_status == FTRAIN_STATUS_SUCCESS && op_status == FTRAIN_STATUS_SUCCESS;
    }

    static FTrainStorageView hostScalar(const std::int64_t& value) {
        return makeView(const_cast<std::int64_t*>(&value), nullptr, 0, FTRAIN_NUMERIC_TYPE_INT64,
                        FTRAIN_INDEX_TYPE_CONTINUOUS, true);
    }

    FTrainTensorId grad_compact_id_{};
    FTrainTensorId cu_seqlens_id_{};
    FTrainTensorId grad_hidden_id_{};
    FTrainTensorId grad_halo_id_{};
    FTrainTensorId global_start_id_{};
    FTrainTensorId ratio_id_{};
    FTrainTensorId compressor_halo_id_{};
    FTrainThdCompressorCompactBwdOpId thd_compressor_compact_bwd_id_{};
};

}  // namespace ftrain_test

#endif  // FTRAIN_TESTS_THD_COMPRESSOR_COMPACT_BWD_STAGED_FIXTURE_HPP_
