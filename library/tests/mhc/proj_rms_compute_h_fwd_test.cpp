// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The projection RMS and compute-H forward against a host reference over a grid of shapes, every Primitive
// of the Plan.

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

FTRAIN_TEST_PLAN_API(MHCProjRmsComputeHFwd);

// The budgets: the relative error covers FP32 reductions, the absolute one the near-zero outputs; the
// 16-bit storages add their rounding. Here the judged storages are the H states', not x's.
constexpr Tolerance kFp32{2e-4, 2e-5};
constexpr Tolerance kFp16{2e-2, 2e-3};
constexpr Tolerance kBf16{5e-2, 5e-3};

struct ShapeParam final {
    std::int64_t rows;
    std::int64_t streams;
    std::int64_t reduction;
};

void hostProjRmsComputeHFwd(const ShapeParam& shape, const std::vector<float>& x, const std::vector<float>& weight,
                            const std::vector<float>& alpha_pre, const std::vector<float>& alpha_post,
                            const std::vector<float>& alpha_res, const std::vector<float>& bias,
                            std::vector<float>& h_pre, std::vector<float>& h_post, std::vector<float>& h_res,
                            std::vector<float>& r, std::vector<float>& proj, float eps, float compute_h_eps) {
    const std::int64_t outputs = shape.streams * shape.streams + 2 * shape.streams;
    for (std::int64_t row = 0; row < shape.rows; ++row) {
        float squared = 0.0F;
        for (std::int64_t d = 0; d < shape.reduction; ++d) {
            squared += x[row * shape.reduction + d] * x[row * shape.reduction + d];
        }
        r[row] = std::sqrt(squared / shape.reduction);
        for (std::int64_t j = 0; j < outputs; ++j) {
            float sum = 0.0F;
            for (std::int64_t d = 0; d < shape.reduction; ++d) {
                sum += x[row * shape.reduction + d] * weight[j * shape.reduction + d];
            }
            proj[row * outputs + j] = sum;
        }
        for (std::int64_t i = 0; i < shape.streams; ++i) {
            h_pre[row * shape.streams + i] =
                1.0F / (1.0F + std::exp(-(proj[row * outputs + i] / (r[row] + eps) * alpha_pre[0] + bias[i]))) +
                compute_h_eps;
            h_post[row * shape.streams + i] =
                2.0F / (1.0F + std::exp(-(proj[row * outputs + shape.streams + i] / (r[row] + eps) * alpha_post[0] +
                                          bias[shape.streams + i])));
        }
        for (std::int64_t i = 0; i < shape.streams * shape.streams; ++i) {
            h_res[row * shape.streams * shape.streams + i] =
                proj[row * outputs + 2 * shape.streams + i] / (r[row] + eps) * alpha_res[0] +
                bias[2 * shape.streams + i];
        }
    }
}

class ProjRmsComputeHFwdTest
    : public testing::TestWithParam<std::tuple<ShapeParam, FTrainDataType, FTrainDataType, bool>> {};

TEST_P(ProjRmsComputeHFwdTest, MatchesHostReference) {
    const auto params          = GetParam();
    const auto shape           = std::get<0>(params);
    const auto dtype           = std::get<1>(params);
    const auto secondary_dtype = std::get<2>(params);
    const auto promoted        = std::get<3>(params);
    // The H states live in x's storage, or in the compute type when the promotion flag asks for it.
    const FTrainDataType compute_type = dtype == secondary_dtype ? dtype : FTRAIN_DATA_TYPE_FP32;
    const FTrainDataType state_dtype  = promoted ? compute_type : dtype;
    const Tolerance budget            = state_dtype == FTRAIN_DATA_TYPE_FP32   ? kFp32
                                        : state_dtype == FTRAIN_DATA_TYPE_FP16 ? kFp16
                                                                               : kBf16;
    constexpr float eps               = 1e-6F;
    constexpr float compute_h_eps     = 1e-6F;
    const std::int64_t n              = shape.streams;
    // Deterministic bounded inputs, the device call's and the host reference's alike.
    std::vector<float> x(static_cast<std::size_t>(shape.rows * shape.reduction));
    for (std::size_t i = 0; i < x.size(); ++i) { x[i] = elementValue(i + 7919); }
    const std::int64_t outputs = shape.streams * shape.streams + 2 * shape.streams;
    std::vector<float> weight(static_cast<std::size_t>(outputs * shape.reduction));
    for (std::size_t i = 0; i < weight.size(); ++i) { weight[i] = elementValue(i + 15838); }
    std::vector<float> alpha_pre(1, 1.0F);
    std::vector<float> alpha_post(1, 1.0F);
    std::vector<float> alpha_res(1, 1.0F);
    std::vector<float> bias(static_cast<std::size_t>(outputs));
    for (std::size_t i = 0; i < bias.size(); ++i) { bias[i] = elementValue(i + 47514); }
    roundToStorage(x, dtype);
    roundToStorage(weight, secondary_dtype);
    std::vector<float> expected_h_pre(static_cast<std::size_t>(shape.rows * shape.streams));
    std::vector<float> expected_h_post(static_cast<std::size_t>(shape.rows * shape.streams));
    std::vector<float> expected_h_res(static_cast<std::size_t>(shape.rows * shape.streams * shape.streams));
    std::vector<float> expected_r(static_cast<std::size_t>(shape.rows));
    std::vector<float> expected_proj(static_cast<std::size_t>(shape.rows * outputs));
    hostProjRmsComputeHFwd(shape,
                           x,
                           weight,
                           alpha_pre,
                           alpha_post,
                           alpha_res,
                           bias,
                           expected_h_pre,
                           expected_h_post,
                           expected_h_res,
                           expected_r,
                           expected_proj,
                           eps,
                           compute_h_eps);
    roundToStorage(expected_h_pre, state_dtype);
    roundToStorage(expected_h_post, state_dtype);
    roundToStorage(expected_h_res, state_dtype);
    roundToStorage(expected_r, state_dtype);
    roundToStorage(expected_proj, state_dtype);

    DeviceTensor x_device({static_cast<std::uint32_t>(shape.rows), static_cast<std::uint32_t>(shape.reduction)}, dtype);
    DeviceTensor weight_device({static_cast<std::uint32_t>(outputs), static_cast<std::uint32_t>(shape.reduction)},
                               secondary_dtype);
    DeviceTensor alpha_pre_device({1}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor alpha_post_device({1}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor alpha_res_device({1}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor bias_device({static_cast<std::uint32_t>(outputs)}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor h_pre_device({static_cast<std::uint32_t>(shape.rows), static_cast<std::uint32_t>(shape.streams)},
                              state_dtype);
    DeviceTensor h_post_device({static_cast<std::uint32_t>(shape.rows), static_cast<std::uint32_t>(shape.streams)},
                               state_dtype);
    DeviceTensor h_res_device(
        {static_cast<std::uint32_t>(shape.rows), static_cast<std::uint32_t>(shape.streams * shape.streams)},
        state_dtype);
    DeviceTensor r_device({static_cast<std::uint32_t>(shape.rows), 1}, state_dtype);
    DeviceTensor proj_device({static_cast<std::uint32_t>(shape.rows), static_cast<std::uint32_t>(outputs)},
                             state_dtype);
    x_device.setHost(x);
    weight_device.setHost(weight);
    alpha_pre_device.setHost(alpha_pre);
    alpha_post_device.setHost(alpha_post);
    alpha_res_device.setHost(alpha_res);
    bias_device.setHost(bias);

    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&x_device, &weight_device, &alpha_pre_device, &alpha_post_device, &alpha_res_device, &bias_device};
    c.outputs = {&h_pre_device, &h_post_device, &h_res_device, &r_device, &proj_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.x             = x_device.view();
        args.weight        = weight_device.view();
        args.alpha_pre     = alpha_pre_device.view();
        args.alpha_post    = alpha_post_device.view();
        args.alpha_res     = alpha_res_device.view();
        args.bias          = bias_device.view();
        args.h_pre         = h_pre_device.view();
        args.h_post        = h_post_device.view();
        args.h_res         = h_res_device.view();
        args.r             = r_device.view();
        args.proj          = proj_device.view();
        args.n             = n;
        args.eps           = eps;
        args.compute_h_eps = compute_h_eps;
        return args;
    };
    c.expected.push_back({&h_pre_device, encode(expected_h_pre, state_dtype), "h_pre", budget, {}});
    c.expected.push_back({&h_post_device, encode(expected_h_post, state_dtype), "h_post", budget, {}});
    c.expected.push_back({&h_res_device, encode(expected_h_res, state_dtype), "h_res", budget, {}});
    c.expected.push_back({&r_device, encode(expected_r, state_dtype), "r", budget, {}});
    c.expected.push_back({&proj_device, encode(expected_proj, state_dtype), "proj", budget, {}});
    checkPlan<PlanApi>(c);
}

INSTANTIATE_TEST_SUITE_P(
    ShapeGrid, ProjRmsComputeHFwdTest,
    testing::Combine(testing::Values(ShapeParam{16, 2, 32}, ShapeParam{33, 4, 64}, ShapeParam{128, 4, 128},
                                     ShapeParam{16, 2, 4096}),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16),
                     testing::Bool()),
    [](const testing::TestParamInfo<ProjRmsComputeHFwdTest::ParamType>& info) {
        const auto& params    = info.param;
        const auto& shape     = std::get<0>(params);
        const auto& dtype     = std::get<1>(params);
        const auto& secondary = std::get<2>(params);
        const auto& promoted  = std::get<3>(params);
        return std::to_string(shape.rows) + "x" + std::to_string(shape.streams) + "x" +
               std::to_string(shape.reduction) + "_type" + std::to_string(dtype) + "_secondary" +
               std::to_string(secondary) + "_promoted" + std::to_string(promoted);
    });

}  // namespace
