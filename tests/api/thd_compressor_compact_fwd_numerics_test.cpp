// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <flash_train/flash_train.h>

#include "../support/numerics.hpp"
#include "thd_compressor_compact_fwd_staged_fixture.hpp"

namespace {

using ftrain_test::DeviceBuffer;
using ftrain_test::expectNear;
using ftrain_test::ThdCompressorCompactFwdStagedTest;

struct Shape {
    std::int64_t rows, width, ratio, start, halo;
};

class ThdCompressorCompactFwdNumericsTest : public ThdCompressorCompactFwdStagedTest,
                                            public testing::WithParamInterface<Shape> {};

TEST_P(ThdCompressorCompactFwdNumericsTest, MatchesHostGatherAndPrefixes) {
    const auto [rows, width, ratio, start, halo] = GetParam();
    const std::int64_t capacity                  = (rows + halo) / ratio + 2;
    const std::int64_t h_shape[]{rows, width}, b_shape[]{halo, width}, c_shape[]{capacity * ratio, width};
    const std::int64_t group_shape[]{capacity}, prefix_shape[]{2};
    const std::vector<int> prefix{0, static_cast<int>(start + rows)};
    std::vector<float> source((rows + halo) * width);
    std::iota(source.begin(), source.end(), -19.0f);
    DeviceBuffer<float> hidden(rows * width), boundary(halo * width), compact(capacity * ratio * width);
    DeviceBuffer<int> cu(2), groups(capacity), positions(capacity), local(2), local_comp(2), global_comp(2);
    ASSERT_NE(hidden.get(), nullptr);
    ASSERT_NE(boundary.get(), nullptr);
    ASSERT_NE(compact.get(), nullptr);
    ASSERT_NE(cu.get(), nullptr);
    ASSERT_NE(groups.get(), nullptr);
    ASSERT_NE(positions.get(), nullptr);
    ASSERT_NE(local.get(), nullptr);
    ASSERT_NE(local_comp.get(), nullptr);
    ASSERT_NE(global_comp.get(), nullptr);
    hidden.upload(source.data() + halo * width, stream_);
    boundary.upload(source.data(), stream_);
    cu.upload(prefix, stream_);
    std::vector<float> expected(compact.count(), 0.0f);
    std::vector<int> expected_groups(capacity, -1), expected_positions(capacity, 0);
    int count = 0;
    for (std::int64_t first = 0; first + ratio <= prefix.back(); first += ratio) {
        if (first < start - halo) continue;
        const auto offset = (first - start + halo) * width;
        std::copy_n(source.begin() + offset, ratio * width, expected.begin() + count * ratio * width);
        expected_groups[count]    = first / ratio;
        expected_positions[count] = first;
        ++count;
    }

    const FTrainStorageView hidden_view        = makeView(hidden.get(), h_shape, 2);
    const FTrainStorageView halo_view          = makeView(boundary.get(), b_shape, 2);
    const FTrainStorageView cu_seqlens_view    = makeView(cu.get(), prefix_shape, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView compact_view       = makeView(compact.get(), c_shape, 2);
    const FTrainStorageView group_ids_view     = makeView(groups.get(), group_shape, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView positions_view     = makeView(positions.get(), group_shape, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView local_cu_view      = makeView(local.get(), prefix_shape, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView local_cu_comp_view = makeView(local_comp.get(), prefix_shape, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView global_cu_comp_view =
        makeView(global_comp.get(), prefix_shape, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView global_start_view    = hostScalar(start);
    const FTrainStorageView ratio_view           = hostScalar(ratio);
    const FTrainStorageView compressor_halo_view = hostScalar(halo);

    FTrainArgs args = createArgs();
    ASSERT_NE(args, nullptr);
    ASSERT_TRUE(setArgs(args, hidden_view, halo_view, cu_seqlens_view, compact_view, group_ids_view, positions_view,
                        local_cu_view, local_cu_comp_view, global_cu_comp_view, global_start_view, ratio_view,
                        compressor_halo_view));
    FTrainPlan plan = nullptr;
    ASSERT_EQ(ftrainPlanCreate(&plan, args), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
    ASSERT_NE(plan, nullptr);
    trackPlan(plan);
    ASSERT_EQ(ftrainPlanExecutePrimitive(plan, 0, nullptr, 0, stream_), FTRAIN_STATUS_SUCCESS);
    const auto actual             = compact.download(stream_);
    const auto actual_groups      = groups.download(stream_);
    const auto actual_positions   = positions.download(stream_);
    const auto actual_local       = local.download(stream_);
    const auto actual_local_comp  = local_comp.download(stream_);
    const auto actual_global_comp = global_comp.download(stream_);
    ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
    // Row gather and zero fill copy values exactly. Prefix metadata uses integer arithmetic.
    expectNear(actual, expected, 0.0, 0.0, "compact rows");
    EXPECT_EQ(actual_groups, expected_groups);
    EXPECT_EQ(actual_positions, expected_positions);
    EXPECT_EQ(actual_local, (std::vector<int>{0, static_cast<int>(count * ratio)}));
    EXPECT_EQ(actual_local_comp, (std::vector<int>{0, count}));
    EXPECT_EQ(actual_global_comp, (std::vector<int>{0, static_cast<int>(prefix.back() / ratio)}));

    // Reset the written buffers before exercising the convenience API on the same inputs.
    ASSERT_EQ(hipMemsetAsync(compact.get(), 0x7f, compact.count() * sizeof(float), stream_), hipSuccess);
    ASSERT_EQ(hipMemsetAsync(groups.get(), 0x7f, groups.count() * sizeof(int), stream_), hipSuccess);
    ASSERT_EQ(hipMemsetAsync(positions.get(), 0x7f, positions.count() * sizeof(int), stream_), hipSuccess);
    ASSERT_EQ(hipMemsetAsync(local.get(), 0x7f, local.count() * sizeof(int), stream_), hipSuccess);
    ASSERT_EQ(hipMemsetAsync(local_comp.get(), 0x7f, local_comp.count() * sizeof(int), stream_), hipSuccess);
    ASSERT_EQ(hipMemsetAsync(global_comp.get(), 0x7f, global_comp.count() * sizeof(int), stream_), hipSuccess);
    ASSERT_EQ(ftrainThdCompressorCompactFwd(hidden_view, halo_view, cu_seqlens_view, compact_view, group_ids_view,
                                            positions_view, local_cu_view, local_cu_comp_view, global_cu_comp_view,
                                            global_start_view, ratio_view, compressor_halo_view, stream_),
              FTRAIN_STATUS_SUCCESS)
        << ftrainGetLastMessage();
    const std::vector<float> convenience_compact   = compact.download(stream_);
    const std::vector<int> convenience_groups      = groups.download(stream_);
    const std::vector<int> convenience_positions   = positions.download(stream_);
    const std::vector<int> convenience_local       = local.download(stream_);
    const std::vector<int> convenience_local_comp  = local_comp.download(stream_);
    const std::vector<int> convenience_global_comp = global_comp.download(stream_);
    ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
    EXPECT_EQ(convenience_compact, actual);
    EXPECT_EQ(convenience_groups, actual_groups);
    EXPECT_EQ(convenience_positions, actual_positions);
    EXPECT_EQ(convenience_local, actual_local);
    EXPECT_EQ(convenience_local_comp, actual_local_comp);
    EXPECT_EQ(convenience_global_comp, actual_global_comp);
}

INSTANTIATE_TEST_SUITE_P(ShapeGrid, ThdCompressorCompactFwdNumericsTest,
                         testing::Values(Shape{3, 5, 2, 3, 1}, Shape{7, 9, 4, 9, 2}, Shape{8, 16, 1, 0, 1}));

}  // namespace
