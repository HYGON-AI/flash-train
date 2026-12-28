// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The THD compressor rank-row against host group ownership over a grid of shapes, every Primitive of the Plan.

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <flash_train/plan/dsa.h>

#include "../support/plan_check.hpp"

namespace {

using namespace ftrain_test;

FTRAIN_TEST_PLAN_API(DSAThdCompressorRankRow);

struct Shape final {
    std::int64_t rows;
    std::int64_t ratio;
    std::vector<std::int32_t> prefix;
};

class ThdCompressorRankRowTest : public testing::TestWithParam<Shape> {};

TEST_P(ThdCompressorRankRowTest, MatchesHostGroupOwnership) {
    const auto& params          = GetParam();
    const auto& rows            = params.rows;
    const auto& ratio           = params.ratio;
    const auto& prefix          = params.prefix;
    const std::int64_t cp_size  = 2;
    const std::int64_t capacity = rows / ratio + 2;

    // The compressed prefix of each sequence.
    std::vector<std::int32_t> compressed{0};
    for (std::size_t seq = 0; seq + 1 < prefix.size(); ++seq) {
        compressed.push_back(static_cast<std::int32_t>(compressed.back() + (prefix[seq + 1] - prefix[seq]) /
                                                                               static_cast<std::int32_t>(ratio)));
    }
    std::vector<std::int32_t> expected(static_cast<std::size_t>(compressed.back() + 3), -1);
    for (std::int64_t owner = 0; owner < cp_size; ++owner) {
        const std::int64_t start = owner * rows;
        std::int64_t slot        = owner * capacity;
        for (std::size_t seq = 0; seq + 1 < prefix.size(); ++seq) {
            if (prefix[seq + 1] <= start || prefix[seq] >= start + rows) { continue; }
            for (std::int64_t group = compressed[seq]; group < compressed[seq + 1]; ++group) {
                const std::int64_t first = prefix[seq] + (group - compressed[seq]) * static_cast<std::int32_t>(ratio);
                const std::int64_t last  = first + ratio - 1;
                if (first < start - ratio || last >= start + rows) { continue; }
                // Halo-only groups occupy a rank slot, but belong to the preceding rank.
                if (last >= start) { expected[static_cast<std::size_t>(group)] = static_cast<std::int32_t>(slot); }
                ++slot;
            }
        }
    }

    DeviceTensor cu_device({static_cast<std::uint32_t>(prefix.size())}, FTRAIN_DATA_TYPE_INT32);
    DeviceTensor cu_comp_device({static_cast<std::uint32_t>(compressed.size())}, FTRAIN_DATA_TYPE_INT32);
    DeviceTensor rank_rows_device({static_cast<std::uint32_t>(expected.size())}, FTRAIN_DATA_TYPE_INT32);
    cu_device.setHost(prefix);
    cu_comp_device.setHost(compressed);

    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&cu_device, &cu_comp_device};
    c.outputs = {&rank_rows_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.cu_seqlens      = cu_device.view();
        args.cu_seqlens_comp = cu_comp_device.view();
        args.rank_rows       = rank_rows_device.view();
        args.local_rows      = rows;
        args.cp_size         = cp_size;
        args.ratio           = ratio;
        args.compressor_halo = ratio;
        args.capacity        = capacity;
        return args;
    };
    // Row IDs and padding sentinels are exact.
    c.expected.push_back({&rank_rows_device, toBytes(expected), "rank_rows", Tolerance{}, {}});
    checkPlan<PlanApi>(c);
}

const Shape kShapeGrid[] = {
    Shape{8,  2, {0, 16}          },
    Shape{7,  2, {0, 0, 3, 10, 14}},
    Shape{11, 4, {0, 3, 3, 16, 22}},
};

INSTANTIATE_TEST_SUITE_P(ShapeGrid, ThdCompressorRankRowTest, testing::ValuesIn(kShapeGrid));

}  // namespace
