// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The projection RMS forward against a host reference over a grid of shapes, every Primitive of the Plan.

#include <cmath>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include <flash_train/plan/mhc.h>

#include "../support/plan_check.hpp"

namespace {

using namespace ftrain_test;

FTRAIN_TEST_PLAN_API(MHCProjRmsFwd);

// The budgets: the relative error covers FP32 reductions, the absolute one the near-zero outputs; the
// 16-bit storages add their rounding.
constexpr Tolerance kFp32{2e-4, 2e-5};
constexpr Tolerance kFp16{2e-2, 2e-3};
constexpr Tolerance kBf16{5e-2, 5e-3};

struct ShapeParam final {
    std::int64_t rows;
    std::int64_t outputs;
    std::int64_t reduction;
};

void hostProjRmsFwd(const ShapeParam& shape, const std::vector<float>& x, const std::vector<float>& weight,
                    std::vector<float>& proj, std::vector<float>& r, float eps) {
    for (std::int64_t row = 0; row < shape.rows; ++row) {
        float squared = 0.0F;
        for (std::int64_t d = 0; d < shape.reduction; ++d) {
            squared += x[row * shape.reduction + d] * x[row * shape.reduction + d];
        }
        r[row] = 1.0F / (std::sqrt(squared / shape.reduction) + eps);
        for (std::int64_t j = 0; j < shape.outputs; ++j) {
            float sum = 0.0F;
            for (std::int64_t d = 0; d < shape.reduction; ++d) {
                sum += x[row * shape.reduction + d] * weight[j * shape.reduction + d];
            }
            proj[row * shape.outputs + j] = sum;
        }
    }
}

class ProjRmsFwdTest : public testing::TestWithParam<std::tuple<ShapeParam, FTrainDataType, FTrainDataType>> {};

TEST_P(ProjRmsFwdTest, MatchesHostReference) {
    const auto params          = GetParam();
    const auto shape           = std::get<0>(params);
    const auto dtype           = std::get<1>(params);
    const auto secondary_dtype = std::get<2>(params);
    const Tolerance budget = dtype == FTRAIN_DATA_TYPE_FP32 ? kFp32 : dtype == FTRAIN_DATA_TYPE_FP16 ? kFp16 : kBf16;
    constexpr float eps    = 1e-6F;
    // Deterministic bounded inputs, the device call's and the host reference's alike.
    std::vector<float> x(static_cast<std::size_t>(shape.rows * shape.reduction));
    for (std::size_t i = 0; i < x.size(); ++i) { x[i] = elementValue(i + 7919); }
    std::vector<float> weight(static_cast<std::size_t>(shape.outputs * shape.reduction));
    for (std::size_t i = 0; i < weight.size(); ++i) { weight[i] = elementValue(i + 15838); }
    roundToStorage(x, dtype);
    roundToStorage(weight, secondary_dtype);
    std::vector<float> expected_proj(static_cast<std::size_t>(shape.rows * shape.outputs));
    std::vector<float> expected_r(static_cast<std::size_t>(shape.rows));
    hostProjRmsFwd(shape, x, weight, expected_proj, expected_r, eps);
    roundToStorage(expected_proj, dtype);
    roundToStorage(expected_r, dtype);

    DeviceTensor x_device({static_cast<std::uint32_t>(shape.rows), static_cast<std::uint32_t>(shape.reduction)}, dtype);
    DeviceTensor weight_device({static_cast<std::uint32_t>(shape.outputs), static_cast<std::uint32_t>(shape.reduction)},
                               secondary_dtype);
    DeviceTensor proj_device({static_cast<std::uint32_t>(shape.rows), static_cast<std::uint32_t>(shape.outputs)},
                             dtype);
    DeviceTensor r_device({static_cast<std::uint32_t>(shape.rows), 1}, dtype);
    x_device.setHost(x);
    weight_device.setHost(weight);

    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&x_device, &weight_device};
    c.outputs = {&proj_device, &r_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.x      = x_device.view();
        args.weight = weight_device.view();
        args.proj   = proj_device.view();
        args.r      = r_device.view();
        args.eps    = eps;
        return args;
    };
    c.expected.push_back({&proj_device, encode(expected_proj, dtype), "proj", budget, {}});
    c.expected.push_back({&r_device, encode(expected_r, dtype), "r", budget, {}});
    checkPlan<PlanApi>(c);
}

INSTANTIATE_TEST_SUITE_P(
    ShapeGrid, ProjRmsFwdTest,
    testing::Combine(testing::Values(ShapeParam{16, 8, 32}, ShapeParam{33, 16, 64}, ShapeParam{128, 24, 128},
                                     ShapeParam{35, 20, 4097}),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16)),
    [](const testing::TestParamInfo<ProjRmsFwdTest::ParamType>& info) {
        const auto& params    = info.param;
        const auto& shape     = std::get<0>(params);
        const auto& dtype     = std::get<1>(params);
        const auto& secondary = std::get<2>(params);
        return std::to_string(shape.rows) + "x" + std::to_string(shape.outputs) + "x" +
               std::to_string(shape.reduction) + "_type" + std::to_string(dtype) + "_secondary" +
               std::to_string(secondary);
    });

}  // namespace
