// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The THD attention indices against host causal windows over a grid of shapes, every Primitive of the Plan.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include <flash_train/plan/dsa.h>

#include "../support/plan_check.hpp"

namespace {

using namespace ftrain_test;

FTRAIN_TEST_PLAN_API(DSAThdAttentionIndices);

struct Shape final {
    std::int64_t start;
    std::int64_t rows;
    std::int64_t halo;
    std::int64_t window;
    std::int64_t width;
    bool int64_prefix;
};

class ThdAttentionIndicesTest : public testing::TestWithParam<Shape> {};

TEST_P(ThdAttentionIndicesTest, MatchesHostCausalWindows) {
    const auto params       = GetParam();
    const auto start        = params.start;
    const auto rows         = params.rows;
    const auto halo         = params.halo;
    const auto window       = params.window;
    const auto width        = params.width;
    const auto int64_prefix = params.int64_prefix;
    const std::vector<std::int32_t> prefix{0, 2, 9, 15};

    DeviceTensor cu_device({static_cast<std::uint32_t>(prefix.size())}, FTRAIN_DATA_TYPE_INT32);
    DeviceTensor cu64_device({static_cast<std::uint32_t>(prefix.size())}, FTRAIN_DATA_TYPE_INT64);
    DeviceTensor indices_device({static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(width)},
                                FTRAIN_DATA_TYPE_INT32);
    DeviceTensor topk_length_device({static_cast<std::uint32_t>(rows)}, FTRAIN_DATA_TYPE_INT32);
    const std::vector<std::int64_t> prefix64(prefix.begin(), prefix.end());
    cu_device.setHost(prefix);
    cu64_device.setHost(prefix64);
    // A pointer member of the Args must outlive checkPlan's use of the returned Args.
    const FTrainTensor cu_view          = cu_device.view();
    const FTrainTensor cu64_view        = cu64_device.view();
    const FTrainTensor topk_length_view = topk_length_device.view();

    std::vector<std::int32_t> expected_indices(static_cast<std::size_t>(rows * width), -1);
    std::vector<std::int32_t> expected_lengths(static_cast<std::size_t>(rows), 0);
    for (std::int64_t row = 0; row < rows; ++row) {
        const std::int64_t query = start + row;
        if (query >= prefix.back()) {
            // Rows past the final sequence keep one dummy index when padding masking is disabled.
            expected_indices[static_cast<std::size_t>(row * width)] = 0;
            expected_lengths[static_cast<std::size_t>(row)]         = 1;
            continue;
        }
        const auto seq =
            std::upper_bound(prefix.begin(), prefix.end(), static_cast<std::int32_t>(query)) - prefix.begin() - 1;
        const std::int64_t first = std::max(
            {static_cast<std::int64_t>(prefix[static_cast<std::size_t>(seq)]), start - halo, query - window + 1});
        expected_lengths[static_cast<std::size_t>(row)] = static_cast<std::int32_t>(query - first + 1);
        std::iota(expected_indices.begin() + static_cast<std::ptrdiff_t>(row * width),
                  expected_indices.begin() +
                      static_cast<std::ptrdiff_t>(row * width + expected_lengths[static_cast<std::size_t>(row)]),
                  static_cast<std::int32_t>(first - (start - halo)));
    }

    // The ordinary causal-window mode: no compressed region, no padding mask, sequence-major rows.
    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = int64_prefix ? std::vector<DeviceTensor*>{&cu64_device} : std::vector<DeviceTensor*>{&cu_device};
    c.outputs = {&indices_device, &topk_length_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.cu_seqlens                   = int64_prefix ? cu64_view : cu_view;
        args.indices                      = indices_device.view();
        args.topk_length                  = &topk_length_view;
        args.global_start                 = start;
        args.window_halo                  = halo;
        args.window_size                  = window;
        args.compressed_is_sequence_major = true;
        return args;
    };
    c.expected.push_back({&indices_device, toBytes(expected_indices), "indices", Tolerance{}, {}});
    c.expected.push_back({&topk_length_device, toBytes(expected_lengths), "topk_length", Tolerance{}, {}});
    checkPlan<PlanApi>(c);
}

INSTANTIATE_TEST_SUITE_P(ShapeGrid, ThdAttentionIndicesTest,
                         testing::Values(Shape{0, 3, 0, 2, 3, false}, Shape{5, 7, 2, 3, 5, true},
                                         Shape{12, 5, 3, 4, 7, false}));

}  // namespace
