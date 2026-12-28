// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The sparse attention target against a host reference over a grid of shapes, every Primitive of the Plan.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include <flash_train/plan/dsa.h>

#include "../support/plan_check.hpp"

namespace {

using namespace ftrain_test;

FTRAIN_TEST_PLAN_API(DSASparseAttnTarget);

// The budgets: the relative error covers FP32 reductions, the absolute one the near-zero outputs; the
// 16-bit storages add their rounding.
constexpr Tolerance kFp32{2e-4, 2e-5};
constexpr Tolerance kFp16{2e-2, 2e-3};
constexpr Tolerance kBf16{5e-2, 5e-3};

Tolerance budget(FTrainDataType type) {
    if (type == FTRAIN_DATA_TYPE_FP16) { return kFp16; }
    return type == FTRAIN_DATA_TYPE_BF16 ? kBf16 : kFp32;
}

struct ShapeParam final {
    std::int64_t tokens;
    std::int64_t heads;
    std::int64_t head_dim;
    std::int64_t topk       = 0;
    std::int64_t valid_keys = 0;
    std::int64_t selectionWidth() const { return topk ? topk : std::min<std::int64_t>(tokens, 32); }
    std::int64_t validKeys() const { return valid_keys ? valid_keys : selectionWidth(); }
};

void hostSparseAttnTarget(const ShapeParam& shape, const std::vector<float>& q, const std::vector<float>& k,
                          const std::vector<float>& lse, const std::vector<std::int32_t>& topk_indices,
                          std::vector<float>& target, float softmax_scale) {
    const std::int64_t topk = shape.selectionWidth();
    for (std::int64_t row = 0; row < shape.tokens; ++row) {
        float total = 0;
        for (std::int64_t j = 0; j < topk; ++j) {
            const std::int64_t col = topk_indices[row * topk + j];
            if (col < 0) {
                target[row * topk + j] = 0;
                continue;
            }
            float value = 0;
            for (std::int64_t h = 0; h < shape.heads; ++h) {
                float dot = 0;
                for (std::int64_t d = 0; d < shape.head_dim; ++d) {
                    dot += q[(row * shape.heads + h) * shape.head_dim + d] * k[col * shape.head_dim + d];
                }
                value += std::exp(dot * softmax_scale - lse[row * shape.heads + h]);
            }
            target[row * topk + j]  = value;
            total                  += value;
        }
        for (std::int64_t j = 0; j < topk; ++j) { target[row * topk + j] /= total; }
    }
}

class SparseAttnTargetTest : public testing::TestWithParam<std::tuple<ShapeParam, FTrainDataType, FTrainDataType>> {};

TEST_P(SparseAttnTargetTest, MatchesHostReference) {
    const auto params           = GetParam();
    const auto shape            = std::get<0>(params);
    const auto dtype            = std::get<1>(params);
    const auto secondary        = std::get<2>(params);
    const Tolerance main_budget = budget(dtype);
    const std::int64_t topk     = shape.selectionWidth();

    // Deterministic bounded inputs in [-0.1, 0.1).
    std::vector<float> q(static_cast<std::size_t>(shape.tokens * shape.heads * shape.head_dim));
    for (std::size_t i = 0; i < q.size(); ++i) { q[i] = elementValue(i + 7919); }
    std::vector<float> k(static_cast<std::size_t>(shape.tokens * shape.head_dim));
    for (std::size_t i = 0; i < k.size(); ++i) { k[i] = elementValue(i + 15838); }
    std::vector<float> lse(static_cast<std::size_t>(shape.tokens * shape.heads));
    for (std::size_t i = 0; i < lse.size(); ++i) { lse[i] = elementValue(i + 23757); }
    // Valid slots pick keys of the row's own batch entry; the padded tail carries -1.
    std::vector<std::int32_t> topk_indices(static_cast<std::size_t>(shape.tokens * topk));
    for (std::size_t i = 0; i < topk_indices.size(); ++i) {
        const std::int64_t j = static_cast<std::int64_t>(i % static_cast<std::size_t>(topk));
        topk_indices[i]      = j < shape.validKeys() ? static_cast<std::int32_t>(j % shape.tokens) : -1;
    }
    const float softmax_scale = 0.125F;

    // The host reference consumes the same rounded values as the storages.
    for (auto* values : {&q}) { roundToStorage(*values, dtype); }
    for (auto* values : {&k}) { roundToStorage(*values, secondary); }

    std::vector<float> target(static_cast<std::size_t>(shape.tokens * topk));
    hostSparseAttnTarget(shape, q, k, lse, topk_indices, target, softmax_scale);

    DeviceTensor q_device({1,
                           static_cast<std::uint32_t>(shape.tokens),
                           static_cast<std::uint32_t>(shape.heads),
                           static_cast<std::uint32_t>(shape.head_dim)},
                          dtype);
    DeviceTensor k_device({1, static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.head_dim)},
                          secondary);
    DeviceTensor lse_device({1, static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.heads)},
                            FTRAIN_DATA_TYPE_FP32);
    DeviceTensor topk_indices_device({1, static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(topk)},
                                     FTRAIN_DATA_TYPE_INT32);
    DeviceTensor target_device({1, static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(topk)},
                               FTRAIN_DATA_TYPE_FP32);
    q_device.setHost(q);
    k_device.setHost(k);
    lse_device.setHost(lse);
    topk_indices_device.setHost(topk_indices);

    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&q_device, &k_device, &lse_device, &topk_indices_device};
    c.outputs = {&target_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.q                   = q_device.view();
        args.k                   = k_device.view();
        args.lse                 = lse_device.view();
        args.topk_indices        = topk_indices_device.view();
        args.target              = target_device.view();
        args.softmax_scale       = softmax_scale;
        args.topk_indices_global = false;
        return args;
    };
    c.expected.push_back({&target_device, encode(target, FTRAIN_DATA_TYPE_FP32), "target", main_budget, {}});
    checkPlan<PlanApi>(c);
}

std::string shapeName(const ShapeParam& shape, FTrainDataType dtype, FTrainDataType secondary) {
    return std::to_string(shape.tokens) + "x" + std::to_string(shape.heads) + "x" + std::to_string(shape.head_dim) +
           "_k" + std::to_string(shape.selectionWidth()) + "_type" + std::to_string(static_cast<int>(dtype)) +
           "_secondary" + std::to_string(static_cast<int>(secondary));
}

INSTANTIATE_TEST_SUITE_P(
    ShapeGrid, SparseAttnTargetTest,
    testing::Combine(testing::Values(ShapeParam{8, 2, 32}, ShapeParam{33, 2, 64}, ShapeParam{128, 4, 128},
                                     ShapeParam{17, 64, 512}, ShapeParam{17, 64, 576}),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16)),
    [](const testing::TestParamInfo<SparseAttnTargetTest::ParamType>& info) {
        return shapeName(std::get<0>(info.param), std::get<1>(info.param), std::get<2>(info.param));
    });

// Shapes needed by specialized BF16 support domains.
INSTANTIATE_TEST_SUITE_P(OptimizedShapeGrid, SparseAttnTargetTest,
                         testing::Values(std::make_tuple(ShapeParam{1024, 64, 512, 512, 4},
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16),
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16)),
                                         std::make_tuple(ShapeParam{4096, 32, 576, 2048, 4},
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16),
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16))),
                         [](const testing::TestParamInfo<SparseAttnTargetTest::ParamType>& info) {
                             return shapeName(
                                 std::get<0>(info.param), std::get<1>(info.param), std::get<2>(info.param));
                         });

}  // namespace
