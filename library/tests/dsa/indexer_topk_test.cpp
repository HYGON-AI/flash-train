// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The indexer top-k against a host reference over a grid of shapes, every Primitive of the Plan.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <flash_train/plan/dsa.h>

#include "../support/plan_check.hpp"

namespace {

using namespace ftrain_test;

FTRAIN_TEST_PLAN_API(DSAIndexerTopK);

struct ShapeParam final {
    std::int64_t rows;
    std::int64_t columns;
    std::int64_t top_k;
    bool ordered   = true;
    bool values    = true;
    bool nonfinite = false;
    bool masked    = false;
};

// Indices and the copied values are exact: top-k compares and copies, it computes no floats. An exhausted
// row leaves -inf values and -1 indices.
void hostIndexerTopK(const ShapeParam& shape, const std::vector<float>& input_values,
                     const std::vector<std::int32_t>& seq_lens, std::vector<std::int32_t>& out_indices,
                     std::vector<float>& out_values) {
    for (std::int64_t row = 0; row < shape.rows; ++row) {
        std::vector<std::pair<float, std::int32_t>> items;
        for (std::int64_t col = 0; col < seq_lens[row]; ++col) {
            items.emplace_back(input_values[row * shape.columns + col], static_cast<std::int32_t>(col));
        }
        std::stable_sort(items.begin(), items.end(), [](const auto& x, const auto& y) {
            return std::isnan(x.first) ? !std::isnan(y.first) : x.first > y.first;
        });
        for (std::int64_t j = 0; j < shape.top_k; ++j) {
            const bool valid                   = j < static_cast<std::int64_t>(items.size());
            out_values[row * shape.top_k + j]  = valid ? items[j].first : -std::numeric_limits<float>::infinity();
            out_indices[row * shape.top_k + j] = valid ? items[j].second : -1;
        }
    }
}

// order_values=false leaves the indices' order unspecified, which plan_check's byte-for-byte judgment cannot
// express: this runs the Primitives itself and asks for each row's index set.
void checkUnorderedIndices(const ShapeParam& shape, DeviceTensor& input_device, DeviceTensor& lens_device,
                           DeviceTensor& indices_device, const std::vector<std::int32_t>& expected_indices) {
    PlanApi::Args args{};
    args.input_values = input_device.view();
    args.seq_lens     = lens_device.view();
    args.out_indices  = indices_device.view();
    args.top_k        = shape.top_k;
    args.next_n       = 1;
    args.order_values = shape.ordered;

    PlanApi::Plan plan = nullptr;
    ASSERT_EQ(PlanApi::create(&plan, &args), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
    if (plan == nullptr) { return; }
    std::uint32_t count = 0;
    ASSERT_EQ(PlanApi::count(plan, &count), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
    ASSERT_GT(count, 0u);
    std::vector<const char*> names(count, nullptr);
    std::vector<std::uint64_t> bytes(count, 0);
    for (std::uint32_t index = 0; index < count; ++index) {
        ASSERT_EQ(PlanApi::name(plan, index, &names[index]), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
        ASSERT_EQ(PlanApi::workspace(plan, index, &bytes[index]), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
    }
    Workspace workspace(*std::max_element(bytes.begin(), bytes.end()));
    for (std::uint32_t index = 0; index < count; ++index) {
        SCOPED_TRACE(names[index]);
        indices_device.blank();
        input_device.upload();
        lens_device.upload();
        workspace.blank();
        ASSERT_EQ(PlanApi::execute(plan, index, workspace.get(), workspace.bytes(), nullptr), FTRAIN_STATUS_SUCCESS)
            << ftrainGetLastMessage();
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        const std::size_t past = workspace.broken();
        EXPECT_EQ(past, Workspace::npos) << names[index] << " wrote past its workspace, the guard at +" << past;
        const std::vector<std::int32_t> actual = fromBytes<std::int32_t>(indices_device.download());
        const std::size_t top_k                = static_cast<std::size_t>(shape.top_k);
        for (std::int64_t row = 0; row < shape.rows; ++row) {
            const std::size_t begin = static_cast<std::size_t>(row) * top_k;
            std::vector<std::int32_t> actual_row(actual.begin() + static_cast<std::ptrdiff_t>(begin),
                                                 actual.begin() + static_cast<std::ptrdiff_t>(begin + top_k));
            std::vector<std::int32_t> expected_row(
                expected_indices.begin() + static_cast<std::ptrdiff_t>(begin),
                expected_indices.begin() + static_cast<std::ptrdiff_t>(begin + top_k));
            std::sort(actual_row.begin(), actual_row.end());
            std::sort(expected_row.begin(), expected_row.end());
            EXPECT_EQ(actual_row, expected_row);
        }
    }
    EXPECT_EQ(PlanApi::destroy(plan), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
}

std::string gridName(const testing::TestParamInfo<ShapeParam>& info) {
    const ShapeParam& shape = info.param;
    return std::to_string(shape.rows) + "x" + std::to_string(shape.columns) + "x" + std::to_string(shape.top_k) +
           "_ordered" + std::to_string(shape.ordered) + "_values" + std::to_string(shape.values) + "_nonfinite" +
           std::to_string(shape.nonfinite) + "_masked" + std::to_string(shape.masked);
}

class IndexerTopKTest : public testing::TestWithParam<ShapeParam> {};

TEST_P(IndexerTopKTest, MatchesHostReference) {
    const ShapeParam shape = GetParam();
    std::vector<float> input_values(static_cast<std::size_t>(shape.rows * shape.columns));
    for (std::size_t i = 0; i < input_values.size(); ++i) { input_values[i] = static_cast<float>(i % shape.columns); }
    if (shape.nonfinite) {
        for (std::int64_t row = 0; row < shape.rows; ++row) {
            input_values[row * shape.columns] = std::numeric_limits<float>::infinity();
            // Include both NaN signs, which must have the same rank.
            input_values[row * shape.columns + 1] =
                row % 2 != 0 ? -std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::quiet_NaN();
            input_values[row * shape.columns + 2] = -std::numeric_limits<float>::infinity();
        }
    }
    std::vector<std::int32_t> seq_lens(static_cast<std::size_t>(shape.rows), static_cast<std::int32_t>(shape.columns));
    if (shape.masked) { seq_lens.back() -= 3; }
    std::vector<std::int32_t> expected_indices(static_cast<std::size_t>(shape.rows * shape.top_k));
    std::vector<float> expected_values(static_cast<std::size_t>(shape.rows * shape.top_k));
    hostIndexerTopK(shape, input_values, seq_lens, expected_indices, expected_values);

    DeviceTensor input_device({static_cast<std::uint32_t>(shape.rows), static_cast<std::uint32_t>(shape.columns)},
                              FTRAIN_DATA_TYPE_FP32);
    DeviceTensor lens_device({static_cast<std::uint32_t>(shape.rows)}, FTRAIN_DATA_TYPE_INT32);
    DeviceTensor indices_device({static_cast<std::uint32_t>(shape.rows), static_cast<std::uint32_t>(shape.top_k)},
                                FTRAIN_DATA_TYPE_INT32);
    DeviceTensor values_device({static_cast<std::uint32_t>(shape.rows), static_cast<std::uint32_t>(shape.top_k)},
                               FTRAIN_DATA_TYPE_FP32);
    input_device.setHost(input_values);
    lens_device.setHost(seq_lens);

    if (!shape.ordered) {
        checkUnorderedIndices(shape, input_device, lens_device, indices_device, expected_indices);
        return;
    }

    // The values go out only to a call that asks for them: a pointer member of the Args must outlive
    // checkPlan's use of the returned Args.
    const FTrainTensor values_view = values_device.view();
    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&input_device, &lens_device};
    c.outputs = {&indices_device, &values_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.input_values = input_device.view();
        args.seq_lens     = lens_device.view();
        args.out_indices  = indices_device.view();
        args.out_values   = shape.values ? &values_view : nullptr;
        args.top_k        = shape.top_k;
        args.next_n       = 1;
        args.order_values = shape.ordered;
        return args;
    };
    // Integers and copied values compare exactly, the NaNs and infinities of a reference bit for bit.
    c.expected.push_back({&indices_device, toBytes(expected_indices), "out_indices", {}, {}});
    if (shape.values) {
        c.expected.push_back({&values_device, encode(expected_values, FTRAIN_DATA_TYPE_FP32), "out_values", {}, {}});
    }
    checkPlan<PlanApi>(c);
}

INSTANTIATE_TEST_SUITE_P(
    ShapeGrid, IndexerTopKTest,
    testing::Values(ShapeParam{8, 16, 4}, ShapeParam{33, 64, 8}, ShapeParam{128, 128, 16}, ShapeParam{3, 4, 2},
                    ShapeParam{3, 8, 4}, ShapeParam{3, 1024, 512}, ShapeParam{3, 4096, 2048},
                    ShapeParam{3, 4096, 2048, false, true}, ShapeParam{3, 1024, 1024, false, false},
                    ShapeParam{3, 17, 8, true, true, true}, ShapeParam{3, 17, 17, true, true, true, true},
                    ShapeParam{3, 1023, 1023, true, true, true, true}, ShapeParam{3, 1024, 8, true, true, true},
                    ShapeParam{3, 1024, 8, false, true, true}, ShapeParam{3, 1024, 1024, true, true, true, true},
                    ShapeParam{3, 1024, 1024, false, false, true, true}, ShapeParam{3, 4096, 2048, true, true, true},
                    ShapeParam{3, 4096, 2048, false, true, true}, ShapeParam{3, 4096, 4096, true, true, true, true},
                    ShapeParam{3, 4096, 4096, false, false, true, true}, ShapeParam{3, 63, 32, true, true, true, true},
                    ShapeParam{3, 65, 64, true, true, true, true}, ShapeParam{3, 511, 129, true, true, true, true},
                    ShapeParam{3, 513, 129, true, true, true, true}, ShapeParam{3, 8192, 2048, true, true, true, true}),
    gridName);

}  // namespace
