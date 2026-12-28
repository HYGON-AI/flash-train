// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The projection RMS backward against a host reference over a grid of shapes, every Primitive of the Plan.

#include <algorithm>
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

FTRAIN_TEST_PLAN_API(MHCProjRmsBwd);

// The budgets: the relative error covers FP32 reductions, the absolute one the near-zero gradients.
constexpr Tolerance kFp32{2e-4, 2e-5};
constexpr Tolerance kFp16{2e-2, 2e-3};
constexpr Tolerance kBf16{5e-2, 5e-3};

struct ShapeParam final {
    std::int64_t rows;
    std::int64_t outputs;
    std::int64_t reduction;
};

void hostProjRmsBwd(const ShapeParam& shape, const std::vector<float>& grad_proj, const std::vector<float>& grad_r,
                    const std::vector<float>& x, const std::vector<float>& weight, const std::vector<float>& r,
                    std::vector<float>& grad_x, std::vector<float>& grad_weight) {
    std::fill(grad_weight.begin(), grad_weight.end(), 0.0F);
    for (std::int64_t row = 0; row < shape.rows; ++row) {
        for (std::int64_t d = 0; d < shape.reduction; ++d) {
            float norm2 = 0.0F;
            for (std::int64_t k = 0; k < shape.reduction; ++k) {
                norm2 += x[row * shape.reduction + k] * x[row * shape.reduction + k];
            }
            const float rms = std::sqrt(norm2 / shape.reduction);
            float gx        = -grad_r[row] * r[row] * r[row] * x[row * shape.reduction + d] / (shape.reduction * rms);
            for (std::int64_t j = 0; j < shape.outputs; ++j) {
                gx += grad_proj[row * shape.outputs + j] * weight[j * shape.reduction + d];
                grad_weight[j * shape.reduction + d] +=
                    grad_proj[row * shape.outputs + j] * x[row * shape.reduction + d];
            }
            grad_x[row * shape.reduction + d] = gx;
        }
    }
}

class ProjRmsBwdTest : public testing::TestWithParam<std::tuple<ShapeParam, FTrainDataType, FTrainDataType>> {};

TEST_P(ProjRmsBwdTest, MatchesHostReference) {
    const auto params          = GetParam();
    const auto shape           = std::get<0>(params);
    const auto dtype           = std::get<1>(params);
    const auto secondary_dtype = std::get<2>(params);
    const Tolerance budget = dtype == FTRAIN_DATA_TYPE_FP32 ? kFp32 : dtype == FTRAIN_DATA_TYPE_FP16 ? kFp16 : kBf16;
    const Tolerance secondary_budget = secondary_dtype == FTRAIN_DATA_TYPE_FP32   ? kFp32
                                       : secondary_dtype == FTRAIN_DATA_TYPE_FP16 ? kFp16
                                                                                  : kBf16;
    constexpr float eps              = 1e-6F;
    // Deterministic bounded inputs, the device call's and the host reference's alike.
    std::vector<float> grad_proj(static_cast<std::size_t>(shape.rows * shape.outputs));
    for (std::size_t i = 0; i < grad_proj.size(); ++i) { grad_proj[i] = elementValue(i + 7919); }
    std::vector<float> grad_r(static_cast<std::size_t>(shape.rows));
    for (std::size_t i = 0; i < grad_r.size(); ++i) { grad_r[i] = elementValue(i + 15838); }
    std::vector<float> x(static_cast<std::size_t>(shape.rows * shape.reduction));
    for (std::size_t i = 0; i < x.size(); ++i) { x[i] = elementValue(i + 23757); }
    std::vector<float> weight(static_cast<std::size_t>(shape.outputs * shape.reduction));
    for (std::size_t i = 0; i < weight.size(); ++i) { weight[i] = elementValue(i + 31676); }
    // The call consumes the forward's r: recomputed from x, then rounded like the storages hold it.
    std::vector<float> r(static_cast<std::size_t>(shape.rows));
    roundToStorage(grad_proj, dtype);
    roundToStorage(grad_r, dtype);
    roundToStorage(x, dtype);
    roundToStorage(weight, secondary_dtype);
    for (std::int64_t row = 0; row < shape.rows; ++row) {
        float sum = 0.0F;
        for (std::int64_t d = 0; d < shape.reduction; ++d) {
            sum += x[row * shape.reduction + d] * x[row * shape.reduction + d];
        }
        r[row] = 1.0F / (std::sqrt(sum / shape.reduction) + eps);
    }
    roundToStorage(r, dtype);
    std::vector<float> expected_grad_x(static_cast<std::size_t>(shape.rows * shape.reduction));
    std::vector<float> expected_grad_weight(static_cast<std::size_t>(shape.outputs * shape.reduction));
    hostProjRmsBwd(shape, grad_proj, grad_r, x, weight, r, expected_grad_x, expected_grad_weight);
    roundToStorage(expected_grad_x, dtype);
    roundToStorage(expected_grad_weight, secondary_dtype);

    DeviceTensor grad_proj_device({static_cast<std::uint32_t>(shape.rows), static_cast<std::uint32_t>(shape.outputs)},
                                  dtype);
    DeviceTensor grad_r_device({static_cast<std::uint32_t>(shape.rows), 1}, dtype);
    DeviceTensor x_device({static_cast<std::uint32_t>(shape.rows), static_cast<std::uint32_t>(shape.reduction)}, dtype);
    DeviceTensor weight_device({static_cast<std::uint32_t>(shape.outputs), static_cast<std::uint32_t>(shape.reduction)},
                               secondary_dtype);
    DeviceTensor r_device({static_cast<std::uint32_t>(shape.rows), 1}, dtype);
    DeviceTensor grad_x_device({static_cast<std::uint32_t>(shape.rows), static_cast<std::uint32_t>(shape.reduction)},
                               dtype);
    DeviceTensor grad_weight_device(
        {static_cast<std::uint32_t>(shape.outputs), static_cast<std::uint32_t>(shape.reduction)}, secondary_dtype);
    grad_proj_device.setHost(grad_proj);
    grad_r_device.setHost(grad_r);
    x_device.setHost(x);
    weight_device.setHost(weight);
    r_device.setHost(r);

    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&grad_proj_device, &grad_r_device, &x_device, &weight_device, &r_device};
    c.outputs = {&grad_x_device, &grad_weight_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.grad_proj   = grad_proj_device.view();
        args.grad_r      = grad_r_device.view();
        args.x           = x_device.view();
        args.weight      = weight_device.view();
        args.r           = r_device.view();
        args.grad_x      = grad_x_device.view();
        args.grad_weight = grad_weight_device.view();
        args.eps         = eps;
        return args;
    };
    c.expected.push_back({&grad_x_device, encode(expected_grad_x, dtype), "grad_x", budget, {}});
    c.expected.push_back(
        {&grad_weight_device, encode(expected_grad_weight, secondary_dtype), "grad_weight", secondary_budget, {}});
    checkPlan<PlanApi>(c);
}

INSTANTIATE_TEST_SUITE_P(
    ShapeGrid, ProjRmsBwdTest,
    testing::Combine(testing::Values(ShapeParam{16, 8, 32}, ShapeParam{33, 16, 64}, ShapeParam{128, 24, 128},
                                     ShapeParam{17, 8, 512}),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16)),
    [](const testing::TestParamInfo<ProjRmsBwdTest::ParamType>& info) {
        const auto& params    = info.param;
        const auto& shape     = std::get<0>(params);
        const auto& dtype     = std::get<1>(params);
        const auto& secondary = std::get<2>(params);
        return std::to_string(shape.rows) + "x" + std::to_string(shape.outputs) + "x" +
               std::to_string(shape.reduction) + "_type" + std::to_string(dtype) + "_secondary" +
               std::to_string(secondary);
    });

}  // namespace
