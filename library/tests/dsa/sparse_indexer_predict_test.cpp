// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The sparse indexer predict against a host reference over a grid of shapes, every Primitive of the Plan.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include <flash_train/plan/dsa.h>

#include "../support/plan_check.hpp"

namespace {

using namespace ftrain_test;

FTRAIN_TEST_PLAN_API(DSASparseIndexerPredict);

// The budgets: the relative error covers FP32 reductions, the absolute one the near-zero outputs; the
// 16-bit storages add their rounding. The budget follows the q storage, k keeps its own.
constexpr Tolerance kFp32{2e-4, 2e-5};
constexpr Tolerance kFp16{2e-2, 2e-3};
constexpr Tolerance kBf16{5e-2, 5e-3};

Tolerance budgetOf(FTrainDataType type) {
    return type == FTRAIN_DATA_TYPE_FP32 ? kFp32 : type == FTRAIN_DATA_TYPE_FP16 ? kFp16 : kBf16;
}

struct ShapeParam final {
    std::int64_t tokens;
    std::int64_t heads;
    std::int64_t head_dim;
    std::int64_t topk       = 0;
    std::int64_t valid_keys = 0;
    std::int64_t selectionWidth() const { return topk != 0 ? topk : std::min<std::int64_t>(tokens, 32); }
    std::int64_t validKeys() const { return valid_keys != 0 ? valid_keys : selectionWidth(); }
};

// A -1 candidate drops out: it starts -inf and the row softmax turns it into an exact zero.
void hostSparseIndexerPredict(const ShapeParam& shape, const std::vector<float>& q, const std::vector<float>& k,
                              const std::vector<float>& w, const std::vector<std::int32_t>& topk_indices,
                              std::vector<float>& predict, float sm_scale) {
    const std::int64_t topk = shape.selectionWidth();
    for (std::int64_t row = 0; row < shape.tokens; ++row) {
        float maximum = -std::numeric_limits<float>::infinity();
        for (std::int64_t j = 0; j < topk; ++j) {
            const std::int64_t col = topk_indices[row * topk + j];
            if (col < 0) {
                predict[row * topk + j] = -std::numeric_limits<float>::infinity();
                continue;
            }
            float value = 0;
            for (std::int64_t h = 0; h < shape.heads; ++h) {
                float dot = 0;
                for (std::int64_t d = 0; d < shape.head_dim; ++d) {
                    dot += q[(row * shape.heads + h) * shape.head_dim + d] * k[col * shape.head_dim + d];
                }
                value += std::max(dot * sm_scale, 0.0F) * w[row * shape.heads + h];
            }
            predict[row * topk + j] = value;
            maximum                 = std::max(maximum, value);
        }
        float total = 0;
        for (std::int64_t j = 0; j < topk; ++j) { total += std::exp(predict[row * topk + j] - maximum); }
        for (std::int64_t j = 0; j < topk; ++j) {
            predict[row * topk + j] = std::exp(predict[row * topk + j] - maximum) / total;
        }
    }
}

using SparseIndexerPredictParam = std::tuple<ShapeParam, FTrainDataType, FTrainDataType>;

std::string gridName(const testing::TestParamInfo<SparseIndexerPredictParam>& info) {
    const auto& params    = info.param;
    const auto& shape     = std::get<0>(params);
    const auto& dtype     = std::get<1>(params);
    const auto& secondary = std::get<2>(params);
    return std::to_string(shape.tokens) + "x" + std::to_string(shape.heads) + "x" + std::to_string(shape.head_dim) +
           "_k" + std::to_string(shape.selectionWidth()) + "_type" + std::to_string(dtype) + "_secondary" +
           std::to_string(secondary);
}

class SparseIndexerPredictTest : public testing::TestWithParam<SparseIndexerPredictParam> {};

TEST_P(SparseIndexerPredictTest, MatchesHostReference) {
    const auto params       = GetParam();
    const auto shape        = std::get<0>(params);
    const auto dtype        = std::get<1>(params);
    const auto secondary    = std::get<2>(params);
    const Tolerance budget  = budgetOf(dtype);
    const std::int64_t topk = shape.selectionWidth();
    // Deterministic bounded inputs, the device call's and the host reference's alike; q and w round to the q
    // storage, k to its own, before the reference runs.
    std::vector<float> q(static_cast<std::size_t>(shape.tokens * shape.heads * shape.head_dim));
    for (std::size_t i = 0; i < q.size(); ++i) { q[i] = elementValue(i + 7919); }
    std::vector<float> k(static_cast<std::size_t>(shape.tokens * shape.head_dim));
    for (std::size_t i = 0; i < k.size(); ++i) { k[i] = elementValue(i + 15838); }
    std::vector<float> w(static_cast<std::size_t>(shape.tokens * shape.heads));
    for (std::size_t i = 0; i < w.size(); ++i) { w[i] = elementValue(i + 23757); }
    std::vector<std::int32_t> topk_indices(static_cast<std::size_t>(shape.tokens * topk));
    for (std::size_t i = 0; i < topk_indices.size(); ++i) {
        topk_indices[i] = static_cast<std::int64_t>(i) % topk < shape.validKeys()
                              ? static_cast<std::int32_t>((static_cast<std::int64_t>(i) % topk) % shape.tokens)
                              : -1;
    }
    roundToStorage(q, dtype);
    roundToStorage(w, dtype);
    roundToStorage(k, secondary);
    std::vector<float> expected_predict(static_cast<std::size_t>(shape.tokens * topk));
    hostSparseIndexerPredict(shape, q, k, w, topk_indices, expected_predict, 0.25F);

    DeviceTensor q_device({1,
                           static_cast<std::uint32_t>(shape.tokens),
                           static_cast<std::uint32_t>(shape.heads),
                           static_cast<std::uint32_t>(shape.head_dim)},
                          dtype);
    DeviceTensor k_device({1, static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.head_dim)},
                          secondary);
    DeviceTensor w_device({1, static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.heads)},
                          dtype);
    DeviceTensor indices_device({1, static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(topk)},
                                FTRAIN_DATA_TYPE_INT32);
    DeviceTensor predict_device({1, static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(topk)},
                                FTRAIN_DATA_TYPE_FP32);
    q_device.setHost(q);
    k_device.setHost(k);
    w_device.setHost(w);
    indices_device.setHost(topk_indices);

    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&q_device, &k_device, &w_device, &indices_device};
    c.outputs = {&predict_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.q                   = q_device.view();
        args.k                   = k_device.view();
        args.w                   = w_device.view();
        args.topk_indices        = indices_device.view();
        args.predict             = predict_device.view();
        args.sm_scale            = 0.25F;
        args.topk_indices_global = false;
        return args;
    };
    c.expected.push_back({&predict_device, encode(expected_predict, FTRAIN_DATA_TYPE_FP32), "predict", budget, {}});
    checkPlan<PlanApi>(c);
}

INSTANTIATE_TEST_SUITE_P(
    ShapeGrid, SparseIndexerPredictTest,
    testing::Combine(testing::Values(ShapeParam{8, 2, 32}, ShapeParam{33, 2, 64}, ShapeParam{128, 4, 128},
                                     ShapeParam{17, 32, 128}),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16)),
    gridName);

// The shape of the specialized BF16 support domain.
INSTANTIATE_TEST_SUITE_P(OptimizedShapeGrid, SparseIndexerPredictTest,
                         testing::Values(std::make_tuple(ShapeParam{17, 32, 128, 2048, 4}, FTRAIN_DATA_TYPE_BF16,
                                                         FTRAIN_DATA_TYPE_BF16)),
                         gridName);

}  // namespace
