// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// Compactify against a host reference over a grid of shapes, every Primitive of the Plan.

#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <flash_train/plan/dsa.h>

#include "../support/plan_check.hpp"

namespace {

using namespace ftrain_test;

FTRAIN_TEST_PLAN_API(DSACompactify);

struct ShapeParam final {
    std::int64_t rows;
    std::int64_t columns;
    std::int64_t invalid_stride;
};

// Valid indices move to the row's front in order, the rest become -1, and topk_length counts the valid ones.
// Exact integer equality throughout: compactification copies indices, it computes no floats.
void hostCompactify(const ShapeParam& shape, const std::vector<std::int32_t>& indices,
                    std::vector<std::int32_t>& output, std::vector<std::int32_t>& topk_length) {
    for (std::size_t i = 0; i < output.size(); ++i) { output[i] = -1; }
    for (std::int64_t row = 0; row < shape.rows; ++row) {
        std::int32_t length = 0;
        for (std::int64_t col = 0; col < shape.columns; ++col) {
            if (indices[row * shape.columns + col] >= 0) {
                output[row * shape.columns + length++] = indices[row * shape.columns + col];
            }
        }
        topk_length[row] = length;
    }
}

std::string gridName(const testing::TestParamInfo<ShapeParam>& info) {
    const ShapeParam& shape = info.param;
    return std::to_string(shape.rows) + "x" + std::to_string(shape.columns) + "x" +
           std::to_string(shape.invalid_stride);
}

class CompactifyTest : public testing::TestWithParam<ShapeParam> {};

TEST_P(CompactifyTest, MatchesHostReference) {
    const ShapeParam shape = GetParam();
    std::vector<std::int32_t> indices(static_cast<std::size_t>(shape.rows * shape.columns));
    for (std::size_t i = 0; i < indices.size(); ++i) {
        indices[i] = (static_cast<std::int64_t>(i) % shape.columns) % shape.invalid_stride == 0
                         ? -1
                         : static_cast<std::int32_t>(i % shape.columns);
    }
    std::vector<std::int32_t> expected_output(static_cast<std::size_t>(shape.rows * shape.columns));
    std::vector<std::int32_t> expected_topk_length(static_cast<std::size_t>(shape.rows));
    hostCompactify(shape, indices, expected_output, expected_topk_length);

    DeviceTensor indices_device({static_cast<std::uint32_t>(shape.rows), static_cast<std::uint32_t>(shape.columns)},
                                FTRAIN_DATA_TYPE_INT32);
    DeviceTensor output_device({static_cast<std::uint32_t>(shape.rows), static_cast<std::uint32_t>(shape.columns)},
                               FTRAIN_DATA_TYPE_INT32);
    DeviceTensor topk_length_device({static_cast<std::uint32_t>(shape.rows)}, FTRAIN_DATA_TYPE_INT32);
    indices_device.setHost(indices);

    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&indices_device};
    c.outputs = {&output_device, &topk_length_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.indices     = indices_device.view();
        args.output      = output_device.view();
        args.topk_length = topk_length_device.view();
        return args;
    };
    c.expected.push_back({&output_device, toBytes(expected_output), "output", {}, {}});
    c.expected.push_back({&topk_length_device, toBytes(expected_topk_length), "topk_length", {}, {}});
    checkPlan<PlanApi>(c);
}

INSTANTIATE_TEST_SUITE_P(ShapeGrid, CompactifyTest,
                         testing::Values(ShapeParam{8, 16, 4}, ShapeParam{33, 64, 3}, ShapeParam{128, 128, 4},
                                         ShapeParam{3, 257, 3}, ShapeParam{3, 4097, 5}),
                         gridName);

}  // namespace
