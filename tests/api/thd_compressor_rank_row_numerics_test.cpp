// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <flash_train/flash_train.h>

#include "../support/numerics.hpp"
#include "thd_compressor_rank_row_staged_fixture.hpp"

namespace {

using ftrain_test::DeviceBuffer;
using ftrain_test::ThdCompressorRankRowStagedTest;

struct Shape {
    std::int64_t rows, ratio;
    std::vector<int> prefix;
};

class ThdCompressorRankRowNumericsTest : public ThdCompressorRankRowStagedTest,
                                         public testing::WithParamInterface<Shape> {};

TEST_P(ThdCompressorRankRowNumericsTest, MatchesHostGroupOwnership) {
    const auto& [rows, ratio, prefix] = GetParam();
    const std::int64_t cp_size = 2, capacity = rows / ratio + 2;
    std::vector<int> compressed{0};
    for (std::size_t seq = 0; seq + 1 < prefix.size(); ++seq) {
        compressed.push_back(compressed.back() + (prefix[seq + 1] - prefix[seq]) / ratio);
    }
    std::vector<int> expected(compressed.back() + 3, -1);
    for (int owner = 0; owner < cp_size; ++owner) {
        const auto start = owner * rows;
        auto slot        = owner * capacity;
        for (std::size_t seq = 0; seq + 1 < prefix.size(); ++seq) {
            if (prefix[seq + 1] <= start || prefix[seq] >= start + rows) continue;
            for (auto group = compressed[seq]; group < compressed[seq + 1]; ++group) {
                const auto first = prefix[seq] + (group - compressed[seq]) * ratio;
                const auto last  = first + ratio - 1;
                if (first < start - ratio || last >= start + rows) continue;
                // Halo-only groups occupy a rank slot, but belong to the preceding rank.
                if (last >= start) expected[group] = slot;
                ++slot;
            }
        }
    }
    DeviceBuffer<int> cu(prefix.size()), cu_comp(compressed.size()), mapping(expected.size());
    ASSERT_NE(cu.get(), nullptr);
    ASSERT_NE(cu_comp.get(), nullptr);
    ASSERT_NE(mapping.get(), nullptr);
    cu.upload(prefix, stream_);
    cu_comp.upload(compressed, stream_);
    const std::int64_t prefix_shape[]{static_cast<std::int64_t>(prefix.size())};
    const std::int64_t map_shape[]{static_cast<std::int64_t>(expected.size())};
    const FTrainStorageView cu_seqlens_view      = makeView(cu.get(), prefix_shape, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView cu_seqlens_comp_view = makeView(cu_comp.get(), prefix_shape, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView rank_rows_view       = makeView(mapping.get(), map_shape, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView local_rows_view      = hostScalar(rows);
    const FTrainStorageView cp_size_view         = hostScalar(cp_size);
    const FTrainStorageView ratio_view           = hostScalar(ratio);
    const FTrainStorageView compressor_halo_view = hostScalar(ratio);
    const FTrainStorageView capacity_view        = hostScalar(capacity);

    FTrainArgs args = createArgs();
    ASSERT_NE(args, nullptr);
    ASSERT_TRUE(setArgs(args, cu_seqlens_view, cu_seqlens_comp_view, rank_rows_view, local_rows_view, cp_size_view,
                        ratio_view, compressor_halo_view, capacity_view));
    FTrainPlan plan = nullptr;
    ASSERT_EQ(ftrainPlanCreate(&plan, args), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
    ASSERT_NE(plan, nullptr);
    trackPlan(plan);
    ASSERT_EQ(ftrainPlanExecutePrimitive(plan, 0, nullptr, 0, stream_), FTRAIN_STATUS_SUCCESS);
    const auto actual = mapping.download(stream_);
    ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
    // Row IDs and padding sentinels are exact.
    EXPECT_EQ(actual, expected);

    // Reset the written buffers before exercising the convenience API on the same inputs.
    ASSERT_EQ(hipMemsetAsync(mapping.get(), 0x7f, mapping.count() * sizeof(int), stream_), hipSuccess);
    ASSERT_EQ(ftrainThdCompressorRankRow(cu_seqlens_view, cu_seqlens_comp_view, rank_rows_view, local_rows_view,
                                         cp_size_view, ratio_view, compressor_halo_view, capacity_view, stream_),
              FTRAIN_STATUS_SUCCESS)
        << ftrainGetLastMessage();
    const std::vector<int> convenience_mapping = mapping.download(stream_);
    ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
    EXPECT_EQ(convenience_mapping, actual);
}

const Shape kShapeGrid[] = {
    {8, 2, {0, 16}},
    {7, 2, {0, 0, 3, 10, 14}},
    {11, 4, {0, 3, 3, 16, 22}},
};

INSTANTIATE_TEST_SUITE_P(ShapeGrid, ThdCompressorRankRowNumericsTest, testing::ValuesIn(kShapeGrid));

}  // namespace
