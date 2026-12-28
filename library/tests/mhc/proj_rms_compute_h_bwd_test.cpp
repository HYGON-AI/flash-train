// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The projection RMS and compute-H backward against a host reference over a grid of shapes, every
// Primitive of the Plan.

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

FTRAIN_TEST_PLAN_API(MHCProjRmsComputeHBwd);

// The budgets: the relative error covers FP32 reductions, the absolute one the near-zero gradients;
// grad_weight takes the budget of its own storage.
constexpr Tolerance kFp32{2e-4, 2e-5};
constexpr Tolerance kFp16{2e-2, 2e-3};
constexpr Tolerance kBf16{5e-2, 5e-3};

struct ShapeParam final {
    std::int64_t rows;
    std::int64_t streams;
    std::int64_t reduction;
};

void hostProjRmsComputeHBwd(const ShapeParam& shape, const std::vector<float>& grad_h_pre,
                            const std::vector<float>& grad_h_post, const std::vector<float>& grad_h_res,
                            const std::vector<float>& grad_r, const std::vector<float>& h_pre,
                            const std::vector<float>& h_post, const std::vector<float>& proj,
                            const std::vector<float>& r, const std::vector<float>& x, const std::vector<float>& weight,
                            const std::vector<float>& alpha_pre, const std::vector<float>& alpha_post,
                            const std::vector<float>& alpha_res, std::vector<float>& grad_x,
                            std::vector<float>& grad_weight, std::vector<float>& grad_alpha,
                            std::vector<float>& grad_bias, float eps, float compute_h_eps) {
    const std::int64_t outputs = shape.streams * shape.streams + 2 * shape.streams;
    std::fill(grad_weight.begin(), grad_weight.end(), 0.0F);
    std::fill(grad_bias.begin(), grad_bias.end(), 0.0F);
    std::fill(grad_alpha.begin(), grad_alpha.end(), 0.0F);
    for (std::int64_t row = 0; row < shape.rows; ++row) {
        std::vector<float> gp(static_cast<std::size_t>(outputs));
        float rms_gradient = grad_r[row];
        for (std::int64_t j = 0; j < outputs; ++j) {
            float g                = 0.0F;
            float alpha            = 0.0F;
            std::size_t alpha_slot = 0;
            if (j < shape.streams) {
                const float sig = h_pre[row * shape.streams + j] - compute_h_eps;
                g               = grad_h_pre[row * shape.streams + j] * sig * (1.0F - sig);
                alpha           = alpha_pre[0];
            } else if (j < 2 * shape.streams) {
                const float sig = h_post[row * shape.streams + j - shape.streams] / 2.0F;
                g               = grad_h_post[row * shape.streams + j - shape.streams] * 2.0F * sig * (1.0F - sig);
                alpha           = alpha_post[0];
                alpha_slot      = 1;
            } else {
                g          = grad_h_res[row * shape.streams * shape.streams + j - 2 * shape.streams];
                alpha      = alpha_res[0];
                alpha_slot = 2;
            }
            const float value       = proj[row * outputs + j];
            grad_alpha[alpha_slot] += g * value / (r[row] + eps);
            grad_bias[j]           += g;
            gp[j]                   = g * alpha / (r[row] + eps);
            rms_gradient           -= g * alpha * value / ((r[row] + eps) * (r[row] + eps));
        }
        for (std::int64_t d = 0; d < shape.reduction; ++d) {
            float gx = rms_gradient * x[row * shape.reduction + d] / (shape.reduction * r[row]);
            for (std::int64_t j = 0; j < outputs; ++j) {
                gx                                   += gp[j] * weight[j * shape.reduction + d];
                grad_weight[j * shape.reduction + d] += gp[j] * x[row * shape.reduction + d];
            }
            grad_x[row * shape.reduction + d] = gx;
        }
    }
}

class ProjRmsComputeHBwdTest
    : public testing::TestWithParam<std::tuple<ShapeParam, FTrainDataType, FTrainDataType, bool>> {};

TEST_P(ProjRmsComputeHBwdTest, MatchesHostReference) {
    const auto params          = GetParam();
    const auto shape           = std::get<0>(params);
    const auto dtype           = std::get<1>(params);
    const auto secondary_dtype = std::get<2>(params);
    const auto promoted        = std::get<3>(params);
    // The H states live in x's storage, or in the compute type when the promotion flag asks for it.
    const FTrainDataType compute_type = dtype == secondary_dtype ? dtype : FTRAIN_DATA_TYPE_FP32;
    const FTrainDataType state_dtype  = promoted ? compute_type : dtype;
    const Tolerance budget = dtype == FTRAIN_DATA_TYPE_FP32 ? kFp32 : dtype == FTRAIN_DATA_TYPE_FP16 ? kFp16 : kBf16;
    const Tolerance secondary_budget = secondary_dtype == FTRAIN_DATA_TYPE_FP32   ? kFp32
                                       : secondary_dtype == FTRAIN_DATA_TYPE_FP16 ? kFp16
                                                                                  : kBf16;
    constexpr float eps              = 1e-6F;
    constexpr float compute_h_eps    = 1e-6F;
    const std::int64_t n             = shape.streams;
    // Deterministic bounded inputs, the device call's and the host reference's alike.
    const std::int64_t outputs = shape.streams * shape.streams + 2 * shape.streams;
    std::vector<float> grad_h_pre(static_cast<std::size_t>(shape.rows * shape.streams));
    for (std::size_t i = 0; i < grad_h_pre.size(); ++i) { grad_h_pre[i] = elementValue(i + 7919); }
    std::vector<float> grad_h_post(static_cast<std::size_t>(shape.rows * shape.streams));
    for (std::size_t i = 0; i < grad_h_post.size(); ++i) { grad_h_post[i] = elementValue(i + 15838); }
    std::vector<float> grad_h_res(static_cast<std::size_t>(shape.rows * shape.streams * shape.streams));
    for (std::size_t i = 0; i < grad_h_res.size(); ++i) { grad_h_res[i] = elementValue(i + 23757); }
    std::vector<float> grad_r(static_cast<std::size_t>(shape.rows));
    for (std::size_t i = 0; i < grad_r.size(); ++i) { grad_r[i] = elementValue(i + 31676); }
    std::vector<float> h_pre(static_cast<std::size_t>(shape.rows * shape.streams));
    for (std::size_t i = 0; i < h_pre.size(); ++i) { h_pre[i] = elementValue(i + 39595); }
    std::vector<float> h_post(static_cast<std::size_t>(shape.rows * shape.streams));
    for (std::size_t i = 0; i < h_post.size(); ++i) { h_post[i] = elementValue(i + 47514); }
    std::vector<float> proj(static_cast<std::size_t>(shape.rows * outputs));
    for (std::size_t i = 0; i < proj.size(); ++i) { proj[i] = elementValue(i + 55433); }
    std::vector<float> r(static_cast<std::size_t>(shape.rows));
    for (std::size_t i = 0; i < r.size(); ++i) { r[i] = elementValue(i + 63352); }
    std::vector<float> x(static_cast<std::size_t>(shape.rows * shape.reduction));
    for (std::size_t i = 0; i < x.size(); ++i) { x[i] = elementValue(i + 71271); }
    std::vector<float> weight(static_cast<std::size_t>(outputs * shape.reduction));
    for (std::size_t i = 0; i < weight.size(); ++i) { weight[i] = elementValue(i + 79190); }
    std::vector<float> alpha_pre(1, 1.0F);
    std::vector<float> alpha_post(1, 1.0F);
    std::vector<float> alpha_res(1, 1.0F);
    roundToStorage(grad_h_pre, state_dtype);
    roundToStorage(grad_h_post, state_dtype);
    roundToStorage(grad_h_res, state_dtype);
    roundToStorage(grad_r, state_dtype);
    roundToStorage(x, dtype);
    roundToStorage(weight, secondary_dtype);
    // The call consumes the forward's states: recomputed from x and weight, then rounded as their storage
    // holds them.
    for (std::int64_t row = 0; row < shape.rows; ++row) {
        float sum = 0.0F;
        for (std::int64_t d = 0; d < shape.reduction; ++d) {
            sum += x[row * shape.reduction + d] * x[row * shape.reduction + d];
        }
        r[row] = std::sqrt(sum / shape.reduction);
        for (std::int64_t j = 0; j < outputs; ++j) {
            float dot = 0.0F;
            for (std::int64_t d = 0; d < shape.reduction; ++d) {
                dot += x[row * shape.reduction + d] * weight[j * shape.reduction + d];
            }
            proj[row * outputs + j] = dot;
        }
        for (std::int64_t j = 0; j < shape.streams; ++j) {
            h_pre[row * shape.streams + j] =
                1.0F / (1.0F + std::exp(-proj[row * outputs + j] / (r[row] + eps) * alpha_pre[0])) + compute_h_eps;
            h_post[row * shape.streams + j] =
                2.0F / (1.0F + std::exp(-proj[row * outputs + shape.streams + j] / (r[row] + eps) * alpha_post[0]));
        }
    }
    roundToStorage(h_pre, state_dtype);
    roundToStorage(h_post, state_dtype);
    roundToStorage(proj, state_dtype);
    roundToStorage(r, state_dtype);
    std::vector<float> expected_grad_x(static_cast<std::size_t>(shape.rows * shape.reduction));
    std::vector<float> expected_grad_weight(static_cast<std::size_t>(outputs * shape.reduction));
    std::vector<float> expected_grad_alpha(3);
    std::vector<float> expected_grad_bias(static_cast<std::size_t>(outputs));
    hostProjRmsComputeHBwd(shape,
                           grad_h_pre,
                           grad_h_post,
                           grad_h_res,
                           grad_r,
                           h_pre,
                           h_post,
                           proj,
                           r,
                           x,
                           weight,
                           alpha_pre,
                           alpha_post,
                           alpha_res,
                           expected_grad_x,
                           expected_grad_weight,
                           expected_grad_alpha,
                           expected_grad_bias,
                           eps,
                           compute_h_eps);
    roundToStorage(expected_grad_x, dtype);
    roundToStorage(expected_grad_weight, secondary_dtype);

    DeviceTensor grad_h_pre_device({static_cast<std::uint32_t>(shape.rows), static_cast<std::uint32_t>(shape.streams)},
                                   state_dtype);
    DeviceTensor grad_h_post_device({static_cast<std::uint32_t>(shape.rows), static_cast<std::uint32_t>(shape.streams)},
                                    state_dtype);
    DeviceTensor grad_h_res_device(
        {static_cast<std::uint32_t>(shape.rows), static_cast<std::uint32_t>(shape.streams * shape.streams)},
        state_dtype);
    DeviceTensor grad_r_device({static_cast<std::uint32_t>(shape.rows), 1}, state_dtype);
    DeviceTensor h_pre_device({static_cast<std::uint32_t>(shape.rows), static_cast<std::uint32_t>(shape.streams)},
                              state_dtype);
    DeviceTensor h_post_device({static_cast<std::uint32_t>(shape.rows), static_cast<std::uint32_t>(shape.streams)},
                               state_dtype);
    DeviceTensor proj_device({static_cast<std::uint32_t>(shape.rows), static_cast<std::uint32_t>(outputs)},
                             state_dtype);
    DeviceTensor r_device({static_cast<std::uint32_t>(shape.rows), 1}, state_dtype);
    DeviceTensor x_device({static_cast<std::uint32_t>(shape.rows), static_cast<std::uint32_t>(shape.reduction)}, dtype);
    DeviceTensor weight_device({static_cast<std::uint32_t>(outputs), static_cast<std::uint32_t>(shape.reduction)},
                               secondary_dtype);
    DeviceTensor alpha_pre_device({1}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor alpha_post_device({1}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor alpha_res_device({1}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor grad_x_device({static_cast<std::uint32_t>(shape.rows), static_cast<std::uint32_t>(shape.reduction)},
                               dtype);
    DeviceTensor grad_weight_device({static_cast<std::uint32_t>(outputs), static_cast<std::uint32_t>(shape.reduction)},
                                    secondary_dtype);
    DeviceTensor grad_alpha_device({3}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor grad_bias_device({static_cast<std::uint32_t>(outputs)}, FTRAIN_DATA_TYPE_FP32);
    grad_h_pre_device.setHost(grad_h_pre);
    grad_h_post_device.setHost(grad_h_post);
    grad_h_res_device.setHost(grad_h_res);
    grad_r_device.setHost(grad_r);
    h_pre_device.setHost(h_pre);
    h_post_device.setHost(h_post);
    proj_device.setHost(proj);
    r_device.setHost(r);
    x_device.setHost(x);
    weight_device.setHost(weight);
    alpha_pre_device.setHost(alpha_pre);
    alpha_post_device.setHost(alpha_post);
    alpha_res_device.setHost(alpha_res);

    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&grad_h_pre_device,
                 &grad_h_post_device,
                 &grad_h_res_device,
                 &grad_r_device,
                 &h_pre_device,
                 &h_post_device,
                 &proj_device,
                 &r_device,
                 &x_device,
                 &weight_device,
                 &alpha_pre_device,
                 &alpha_post_device,
                 &alpha_res_device};
    c.outputs = {&grad_x_device, &grad_weight_device, &grad_alpha_device, &grad_bias_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.grad_h_pre    = grad_h_pre_device.view();
        args.grad_h_post   = grad_h_post_device.view();
        args.grad_h_res    = grad_h_res_device.view();
        args.grad_r        = grad_r_device.view();
        args.h_pre         = h_pre_device.view();
        args.h_post        = h_post_device.view();
        args.proj          = proj_device.view();
        args.r             = r_device.view();
        args.x             = x_device.view();
        args.weight        = weight_device.view();
        args.alpha_pre     = alpha_pre_device.view();
        args.alpha_post    = alpha_post_device.view();
        args.alpha_res     = alpha_res_device.view();
        args.grad_x        = grad_x_device.view();
        args.grad_weight   = grad_weight_device.view();
        args.grad_alpha    = grad_alpha_device.view();
        args.grad_bias     = grad_bias_device.view();
        args.n             = n;
        args.eps           = eps;
        args.compute_h_eps = compute_h_eps;
        return args;
    };
    c.expected.push_back({&grad_x_device, encode(expected_grad_x, dtype), "grad_x", budget, {}});
    c.expected.push_back(
        {&grad_weight_device, encode(expected_grad_weight, secondary_dtype), "grad_weight", secondary_budget, {}});
    c.expected.push_back(
        {&grad_alpha_device, encode(expected_grad_alpha, FTRAIN_DATA_TYPE_FP32), "grad_alpha", budget, {}});
    c.expected.push_back(
        {&grad_bias_device, encode(expected_grad_bias, FTRAIN_DATA_TYPE_FP32), "grad_bias", budget, {}});
    checkPlan<PlanApi>(c);
}

INSTANTIATE_TEST_SUITE_P(
    ShapeGrid, ProjRmsComputeHBwdTest,
    testing::Combine(testing::Values(ShapeParam{16, 2, 32}, ShapeParam{33, 4, 64}, ShapeParam{128, 4, 128},
                                     ShapeParam{17, 2, 512}),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16),
                     testing::Bool()),
    [](const testing::TestParamInfo<ProjRmsComputeHBwdTest::ParamType>& info) {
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
