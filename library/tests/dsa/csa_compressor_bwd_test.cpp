// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The CSA compressor backward against a host reference over a grid of shapes, every Primitive of the Plan.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <flash_train/plan/dsa.h>

#include "../support/plan_check.hpp"

namespace {

using namespace ftrain_test;

FTRAIN_TEST_PLAN_API(DSACSACompressorBwd);

// The budgets: BF16 has a 1/128 significand step, so the relative budget covers the final storage
// rounding and the absolute one the near-zero gradients after FP32 accumulation.
constexpr Tolerance kBudget{1e-2, 1e-3};

struct ShapeParam final {
    std::int64_t tokens;
    std::int64_t ratio;
    std::int64_t head_dim;
};

// The gradients of the forward call's softmax-weighted average: grad_ape accumulates over the groups.
void hostCSACompressorBwd(const ShapeParam& shape, const std::vector<float>& kv, const std::vector<float>& score,
                          const std::vector<float>& ape, const std::vector<float>& grad_compressed,
                          std::vector<float>& grad_kv, std::vector<float>& grad_score, std::vector<float>& grad_ape) {
    for (std::int64_t group = 0; group < shape.tokens / shape.ratio; ++group) {
        for (std::int64_t d = 0; d < shape.head_dim; ++d) {
            float maximum = -std::numeric_limits<float>::infinity();
            for (std::int64_t pos = 0; pos < shape.ratio; ++pos) {
                maximum = std::max(
                    maximum, score[(group * shape.ratio + pos) * shape.head_dim + d] + ape[pos * shape.head_dim + d]);
            }
            float sum = 0, average = 0;
            std::vector<float> probabilities(shape.ratio);
            for (std::int64_t pos = 0; pos < shape.ratio; ++pos) {
                probabilities[pos]  = std::exp(score[(group * shape.ratio + pos) * shape.head_dim + d] +
                                              ape[pos * shape.head_dim + d] - maximum);
                sum                += probabilities[pos];
            }
            for (std::int64_t pos = 0; pos < shape.ratio; ++pos) {
                probabilities[pos] /= sum;
                average            += probabilities[pos] * kv[(group * shape.ratio + pos) * shape.head_dim + d];
            }
            for (std::int64_t pos = 0; pos < shape.ratio; ++pos) {
                const std::int64_t i = (group * shape.ratio + pos) * shape.head_dim + d;
                grad_kv[i]           = grad_compressed[group * shape.head_dim + d] * probabilities[pos];
                grad_score[i] = grad_compressed[group * shape.head_dim + d] * probabilities[pos] * (kv[i] - average);
                grad_ape[pos * shape.head_dim + d] += grad_score[i];
            }
        }
    }
}

std::string gridName(const testing::TestParamInfo<ShapeParam>& info) {
    const ShapeParam& shape = info.param;
    return std::to_string(shape.tokens) + "x" + std::to_string(shape.ratio) + "x" + std::to_string(shape.head_dim);
}

class CSACompressorBwdTest : public testing::TestWithParam<ShapeParam> {};

TEST_P(CSACompressorBwdTest, MatchesHostReference) {
    const ShapeParam shape = GetParam();
    // Deterministic bounded inputs in [-0.1, 0.1] with nonzero incoming gradients; kv, score and
    // grad_compressed round to their BF16 storage before the reference runs, ape stays FP32.
    std::vector<float> kv(static_cast<std::size_t>(shape.tokens * shape.head_dim));
    for (std::size_t i = 0; i < kv.size(); ++i) { kv[i] = elementValue(i + 7919); }
    roundToStorage(kv, FTRAIN_DATA_TYPE_BF16);
    std::vector<float> score(static_cast<std::size_t>(shape.tokens * shape.head_dim));
    for (std::size_t i = 0; i < score.size(); ++i) { score[i] = elementValue(i + 15838); }
    roundToStorage(score, FTRAIN_DATA_TYPE_BF16);
    std::vector<float> ape(static_cast<std::size_t>(shape.ratio * shape.head_dim));
    for (std::size_t i = 0; i < ape.size(); ++i) { ape[i] = elementValue(i + 23757); }
    std::vector<float> grad_compressed(static_cast<std::size_t>(shape.tokens / shape.ratio * shape.head_dim));
    for (std::size_t i = 0; i < grad_compressed.size(); ++i) {
        grad_compressed[i] = elementValue(i + 47514) * static_cast<float>(std::max<std::int64_t>(1, shape.ratio / 4));
    }
    roundToStorage(grad_compressed, FTRAIN_DATA_TYPE_BF16);
    std::vector<std::int32_t> cu_seqlens{0, static_cast<std::int32_t>(shape.tokens)};
    std::vector<std::int32_t> cu_seqlens_comp{0, static_cast<std::int32_t>(shape.tokens / shape.ratio)};
    std::vector<float> expected_grad_kv(static_cast<std::size_t>(shape.tokens * shape.head_dim));
    std::vector<float> expected_grad_score(static_cast<std::size_t>(shape.tokens * shape.head_dim));
    std::vector<float> expected_grad_ape(static_cast<std::size_t>(shape.ratio * shape.head_dim));
    hostCSACompressorBwd(
        shape, kv, score, ape, grad_compressed, expected_grad_kv, expected_grad_score, expected_grad_ape);

    DeviceTensor kv_device({static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.head_dim)},
                           FTRAIN_DATA_TYPE_BF16);
    DeviceTensor score_device({static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.head_dim)},
                              FTRAIN_DATA_TYPE_BF16);
    DeviceTensor ape_device({static_cast<std::uint32_t>(shape.ratio), static_cast<std::uint32_t>(shape.head_dim)},
                            FTRAIN_DATA_TYPE_FP32);
    DeviceTensor cu_device({2}, FTRAIN_DATA_TYPE_INT32);
    DeviceTensor cu_comp_device({2}, FTRAIN_DATA_TYPE_INT32);
    DeviceTensor grad_compressed_device(
        {static_cast<std::uint32_t>(shape.tokens / shape.ratio), static_cast<std::uint32_t>(shape.head_dim)},
        FTRAIN_DATA_TYPE_BF16);
    DeviceTensor grad_kv_device({static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.head_dim)},
                                FTRAIN_DATA_TYPE_BF16);
    DeviceTensor grad_score_device(
        {static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.head_dim)}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor grad_ape_device({static_cast<std::uint32_t>(shape.ratio), static_cast<std::uint32_t>(shape.head_dim)},
                                 FTRAIN_DATA_TYPE_FP32);
    kv_device.setHost(kv);
    score_device.setHost(score);
    ape_device.setHost(ape);
    cu_device.setHost(cu_seqlens);
    cu_comp_device.setHost(cu_seqlens_comp);
    grad_compressed_device.setHost(grad_compressed);

    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&kv_device, &score_device, &ape_device, &cu_device, &cu_comp_device, &grad_compressed_device};
    c.outputs = {&grad_kv_device, &grad_score_device, &grad_ape_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.kv              = kv_device.view();
        args.score           = score_device.view();
        args.ape             = ape_device.view();
        args.cu_seqlens      = cu_device.view();
        args.cu_seqlens_comp = cu_comp_device.view();
        args.grad_compressed = grad_compressed_device.view();
        args.grad_kv         = grad_kv_device.view();
        args.grad_score      = grad_score_device.view();
        args.grad_ape        = grad_ape_device.view();
        args.ratio           = shape.ratio;
        args.head_dim        = shape.head_dim;
        args.coff            = 1;
        return args;
    };
    // The references round to their BF16 storages first; grad_ape stays FP32.
    roundToStorage(expected_grad_kv, FTRAIN_DATA_TYPE_BF16);
    roundToStorage(expected_grad_score, FTRAIN_DATA_TYPE_BF16);
    c.expected.push_back({&grad_kv_device, encode(expected_grad_kv, FTRAIN_DATA_TYPE_BF16), "grad_kv", kBudget, {}});
    c.expected.push_back(
        {&grad_score_device, encode(expected_grad_score, FTRAIN_DATA_TYPE_BF16), "grad_score", kBudget, {}});
    c.expected.push_back({&grad_ape_device, encode(expected_grad_ape, FTRAIN_DATA_TYPE_FP32), "grad_ape", kBudget, {}});
    checkPlan<PlanApi>(c);
}

INSTANTIATE_TEST_SUITE_P(ShapeGrid, CSACompressorBwdTest,
                         testing::Values(ShapeParam{8, 4, 32}, ShapeParam{36, 4, 64}, ShapeParam{128, 4, 128},
                                         ShapeParam{256, 128, 128}, ShapeParam{256, 128, 512}),
                         gridName);

}  // namespace
