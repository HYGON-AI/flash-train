// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <flash_train/flash_train.h>

#include "thd_compressor_compact_fwd_staged_fixture.hpp"

namespace {

using ftrain_test::ThdCompressorCompactFwdStagedTest;

TEST_F(ThdCompressorCompactFwdStagedTest, StagedAndConvenienceCallsValidatePorts) {
    const std::int64_t hidden_dims[]  = {3, 1};
    const std::int64_t halo_dims[]    = {1, 1};
    const std::int64_t compact_dims[] = {6, 1};
    const std::int64_t prefix_dims[]  = {2};
    const std::int64_t group_dims[]   = {3};
    constexpr std::array<float, 3> hidden_data{3, 4, 5};
    auto* hidden = allocate<float>(hidden_data.size());
    constexpr std::array<float, 1> halo_data{2};
    auto* halo = allocate<float>(halo_data.size());
    constexpr std::array<int, 2> prefix_data{0, 7};
    auto* prefix      = allocate<int>(prefix_data.size());
    auto* compact     = allocate<float>(6);
    auto* groups      = allocate<int>(3);
    auto* positions   = allocate<int>(3);
    auto* local       = allocate<int>(2);
    auto* local_comp  = allocate<int>(2);
    auto* global_comp = allocate<int>(2);
    ASSERT_NE(hidden, nullptr);
    ASSERT_NE(halo, nullptr);
    ASSERT_NE(prefix, nullptr);
    ASSERT_NE(compact, nullptr);
    ASSERT_NE(groups, nullptr);
    ASSERT_NE(positions, nullptr);
    ASSERT_NE(local, nullptr);
    ASSERT_NE(local_comp, nullptr);
    ASSERT_NE(global_comp, nullptr);
    ASSERT_EQ(hipMemcpy(hidden, hidden_data.data(), sizeof(hidden_data), hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(halo, halo_data.data(), sizeof(halo_data), hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(prefix, prefix_data.data(), sizeof(prefix_data), hipMemcpyHostToDevice), hipSuccess);
    const std::int64_t start = 3, ratio = 2, halo_rows = 1;
    const FTrainStorageView hidden_view          = makeView(hidden, hidden_dims, 2);
    const FTrainStorageView halo_view            = makeView(halo, halo_dims, 2);
    const FTrainStorageView cu_seqlens_view      = makeView(prefix, prefix_dims, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView compact_view         = makeView(compact, compact_dims, 2);
    const FTrainStorageView group_ids_view       = makeView(groups, group_dims, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView positions_view       = makeView(positions, group_dims, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView local_cu_view        = makeView(local, prefix_dims, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView local_cu_comp_view   = makeView(local_comp, prefix_dims, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView global_cu_comp_view  = makeView(global_comp, prefix_dims, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView global_start_view    = hostScalar(start);
    const FTrainStorageView ratio_view           = hostScalar(ratio);
    const FTrainStorageView compressor_halo_view = hostScalar(halo_rows);
    FTrainArgs args                              = createArgs();
    ASSERT_NE(args, nullptr);
    ASSERT_TRUE(setArgs(args, hidden_view, halo_view, cu_seqlens_view, compact_view, group_ids_view, positions_view,
                        local_cu_view, local_cu_comp_view, global_cu_comp_view, global_start_view, ratio_view,
                        compressor_halo_view));
    FTrainPlan plan = nullptr;
    ASSERT_EQ(ftrainPlanCreate(&plan, args), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
    ASSERT_NE(plan, nullptr);
    trackPlan(plan);
    ASSERT_EQ(ftrainArgsDestroy(args), FTRAIN_STATUS_SUCCESS);
    forgetArgs(args);
    std::uint64_t count = 0, workspace = 1;
    const char* selected = nullptr;
    ASSERT_EQ(ftrainPlanGetNumPrimitives(plan, &count), FTRAIN_STATUS_SUCCESS);
    ASSERT_EQ(count, 1u);
    ASSERT_EQ(ftrainPlanGetPrimitiveName(plan, 0, &selected), FTRAIN_STATUS_SUCCESS);
    EXPECT_STREQ(selected, "Fp32ThdCompressorCompactFwd");
    ASSERT_EQ(ftrainPlanGetPrimitiveRequiredWorkspaceBytes(plan, 0, &workspace), FTRAIN_STATUS_SUCCESS);
    EXPECT_EQ(workspace, 0u);
    const std::array<float, 6> expected{2.f, 3.f, 4.f, 5.f, 0.f, 0.f};
    std::array<float, 6> actual{};
    ASSERT_EQ(ftrainPlanExecutePrimitive(plan, 0, nullptr, 0, stream_), FTRAIN_STATUS_SUCCESS);
    ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
    ASSERT_EQ(hipMemcpy(actual.data(), compact, sizeof(actual), hipMemcpyDeviceToHost), hipSuccess);
    EXPECT_EQ(actual, expected);
    ASSERT_EQ(hipMemsetAsync(compact, 0x7f, sizeof(actual), stream_), hipSuccess);
    ASSERT_EQ(ftrainThdCompressorCompactFwd(hidden_view, halo_view, cu_seqlens_view, compact_view, group_ids_view,
                                            positions_view, local_cu_view, local_cu_comp_view, global_cu_comp_view,
                                            global_start_view, ratio_view, compressor_halo_view, stream_),
              FTRAIN_STATUS_SUCCESS)
        << ftrainGetLastMessage();
    ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
    ASSERT_EQ(hipMemcpy(actual.data(), compact, sizeof(actual), hipMemcpyDeviceToHost), hipSuccess);
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(ftrainThdCompressorCompactFwd(hidden_view, halo_view, cu_seqlens_view, compact_view, group_ids_view,
                                            group_ids_view, local_cu_view, local_cu_comp_view, global_cu_comp_view,
                                            global_start_view, ratio_view, compressor_halo_view, stream_),
              FTRAIN_STATUS_INVALID_ARGUMENT);
    auto unsupported_prefix         = cu_seqlens_view;
    unsupported_prefix.numeric_type = FTRAIN_NUMERIC_TYPE_UINT64;
    EXPECT_EQ(ftrainThdCompressorCompactFwd(hidden_view, halo_view, unsupported_prefix, compact_view, group_ids_view,
                                            positions_view, local_cu_view, local_cu_comp_view, global_cu_comp_view,
                                            global_start_view, ratio_view, compressor_halo_view, stream_),
              FTRAIN_STATUS_UNSUPPORTED);
    const std::int64_t overflow_dims[] = {std::numeric_limits<std::int64_t>::max() / 4 + 1};
    auto oversized_prefix              = cu_seqlens_view;
    oversized_prefix.dims              = overflow_dims;
    EXPECT_EQ(ftrainThdCompressorCompactFwd(hidden_view, halo_view, oversized_prefix, compact_view, group_ids_view,
                                            positions_view, local_cu_view, local_cu_comp_view, global_cu_comp_view,
                                            global_start_view, ratio_view, compressor_halo_view, stream_),
              FTRAIN_STATUS_OVERFLOW);
}

}  // namespace
