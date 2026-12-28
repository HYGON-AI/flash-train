// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The CSA compressor forward against a host reference over a grid of shapes, every Primitive of the Plan.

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

FTRAIN_TEST_PLAN_API(DSACSACompressorFwd);

// The budgets: BF16 has a 1/128 significand step, so the relative budget covers the final storage
// rounding and the absolute one the near-zero outputs after FP32 accumulation.
constexpr Tolerance kBudget{1e-2, 1e-3};

struct ShapeParam final {
    std::int64_t tokens;
    std::int64_t ratio;
    std::int64_t head_dim;
};

// The compression is a softmax-weighted average of each ratio-sized group of rows, per column.
void hostCSACompressorFwd(const ShapeParam& shape, const std::vector<float>& kv, const std::vector<float>& score,
                          const std::vector<float>& ape, std::vector<float>& compressed) {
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
            compressed[group * shape.head_dim + d] = average;
        }
    }
}

std::string gridName(const testing::TestParamInfo<ShapeParam>& info) {
    const ShapeParam& shape = info.param;
    return std::to_string(shape.tokens) + "x" + std::to_string(shape.ratio) + "x" + std::to_string(shape.head_dim);
}

class CSACompressorFwdTest : public testing::TestWithParam<ShapeParam> {};

TEST_P(CSACompressorFwdTest, MatchesHostReference) {
    const ShapeParam shape = GetParam();
    // Deterministic bounded inputs, the device call's and the host reference's alike; kv and score round to
    // their BF16 storage before the reference runs, ape stays FP32.
    std::vector<float> kv(static_cast<std::size_t>(shape.tokens * shape.head_dim));
    for (std::size_t i = 0; i < kv.size(); ++i) { kv[i] = elementValue(i + 7919); }
    roundToStorage(kv, FTRAIN_DATA_TYPE_BF16);
    std::vector<float> score(static_cast<std::size_t>(shape.tokens * shape.head_dim));
    for (std::size_t i = 0; i < score.size(); ++i) { score[i] = elementValue(i + 15838); }
    roundToStorage(score, FTRAIN_DATA_TYPE_BF16);
    std::vector<float> ape(static_cast<std::size_t>(shape.ratio * shape.head_dim));
    for (std::size_t i = 0; i < ape.size(); ++i) { ape[i] = elementValue(i + 23757); }
    std::vector<std::int32_t> cu_seqlens{0, static_cast<std::int32_t>(shape.tokens)};
    std::vector<std::int32_t> cu_seqlens_comp{0, static_cast<std::int32_t>(shape.tokens / shape.ratio)};
    std::vector<float> expected_compressed(static_cast<std::size_t>(shape.tokens / shape.ratio * shape.head_dim));
    hostCSACompressorFwd(shape, kv, score, ape, expected_compressed);

    DeviceTensor kv_device({static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.head_dim)},
                           FTRAIN_DATA_TYPE_BF16);
    DeviceTensor score_device({static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.head_dim)},
                              FTRAIN_DATA_TYPE_BF16);
    DeviceTensor ape_device({static_cast<std::uint32_t>(shape.ratio), static_cast<std::uint32_t>(shape.head_dim)},
                            FTRAIN_DATA_TYPE_FP32);
    DeviceTensor cu_device({2}, FTRAIN_DATA_TYPE_INT32);
    DeviceTensor cu_comp_device({2}, FTRAIN_DATA_TYPE_INT32);
    DeviceTensor compressed_device(
        {static_cast<std::uint32_t>(shape.tokens / shape.ratio), static_cast<std::uint32_t>(shape.head_dim)},
        FTRAIN_DATA_TYPE_BF16);
    kv_device.setHost(kv);
    score_device.setHost(score);
    ape_device.setHost(ape);
    cu_device.setHost(cu_seqlens);
    cu_comp_device.setHost(cu_seqlens_comp);

    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&kv_device, &score_device, &ape_device, &cu_device, &cu_comp_device};
    c.outputs = {&compressed_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.kv              = kv_device.view();
        args.score           = score_device.view();
        args.ape             = ape_device.view();
        args.cu_seqlens      = cu_device.view();
        args.cu_seqlens_comp = cu_comp_device.view();
        args.compressed      = compressed_device.view();
        args.ratio           = shape.ratio;
        args.head_dim        = shape.head_dim;
        args.coff            = 1;
        args.total_comp      = shape.tokens / shape.ratio;
        return args;
    };
    // The reference rounds to the compressed output's BF16 storage first.
    roundToStorage(expected_compressed, FTRAIN_DATA_TYPE_BF16);
    c.expected.push_back(
        {&compressed_device, encode(expected_compressed, FTRAIN_DATA_TYPE_BF16), "compressed", kBudget, {}});
    checkPlan<PlanApi>(c);
}

INSTANTIATE_TEST_SUITE_P(ShapeGrid, CSACompressorFwdTest,
                         testing::Values(ShapeParam{8, 4, 32}, ShapeParam{36, 4, 64}, ShapeParam{128, 4, 128},
                                         ShapeParam{256, 128, 128}, ShapeParam{256, 128, 512}),
                         gridName);

}  // namespace
