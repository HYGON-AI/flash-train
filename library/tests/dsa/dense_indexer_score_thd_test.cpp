// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The THD dense indexer score against a host reference over a grid of shapes, every Primitive of the Plan.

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

FTRAIN_TEST_PLAN_API(DSADenseIndexerScoreThd);

// The budget: the inputs are rounded before the host oracle and the FP32 budget covers the reductions
// whatever the storages are.
constexpr Tolerance kBudget{2e-4, 2e-5};

struct ShapeParam final {
    std::int64_t tokens;
    std::int64_t heads;
    std::int64_t head_dim;
};

// One sequence covering every token, its causal offsets zero: the masked columns are -inf in the reference,
// which compareBytes demands bit for bit.
void hostDenseIndexerScoreThd(const ShapeParam& shape, const std::vector<float>& q, const std::vector<float>& k,
                              const std::vector<float>& w, std::vector<float>& out, std::vector<float>& denom,
                              float sm_scale) {
    for (std::int64_t row = 0; row < shape.tokens; ++row) {
        float maximum = -std::numeric_limits<float>::infinity();
        for (std::int64_t col = 0; col < shape.tokens; ++col) {
            float score = 0;
            for (std::int64_t h = 0; h < shape.heads; ++h) {
                float dot = 0;
                for (std::int64_t d = 0; d < shape.head_dim; ++d) {
                    dot += q[(row * shape.heads + h) * shape.head_dim + d] * k[col * shape.head_dim + d];
                }
                score += std::max(dot * sm_scale, 0.0F) * w[row * shape.heads + h];
            }
            out[row * shape.tokens + col] = col <= row ? score : -std::numeric_limits<float>::infinity();
            maximum                       = std::max(maximum, out[row * shape.tokens + col]);
        }
        float sum = 0;
        for (std::int64_t col = 0; col <= row; ++col) { sum += std::exp(out[row * shape.tokens + col] - maximum); }
        denom[row] = maximum + std::log(sum);
    }
}

using DenseIndexerScoreThdParam = std::tuple<ShapeParam, FTrainDataType, FTrainDataType>;

std::string gridName(const testing::TestParamInfo<DenseIndexerScoreThdParam>& info) {
    const auto& params    = info.param;
    const auto& shape     = std::get<0>(params);
    const auto& dtype     = std::get<1>(params);
    const auto& secondary = std::get<2>(params);
    return std::to_string(shape.tokens) + "x" + std::to_string(shape.heads) + "x" + std::to_string(shape.head_dim) +
           "_type" + std::to_string(dtype) + "_secondary" + std::to_string(secondary);
}

class DenseIndexerScoreThdTest : public testing::TestWithParam<DenseIndexerScoreThdParam> {};

TEST_P(DenseIndexerScoreThdTest, MatchesHostReference) {
    const auto params    = GetParam();
    const auto shape     = std::get<0>(params);
    const auto dtype     = std::get<1>(params);
    const auto secondary = std::get<2>(params);
    // Deterministic bounded inputs, the device call's and the host reference's alike; q and w round to the q
    // storage, k to its own, before the reference runs.
    std::vector<float> q(static_cast<std::size_t>(shape.tokens * shape.heads * shape.head_dim));
    for (std::size_t i = 0; i < q.size(); ++i) { q[i] = elementValue(i + 7919); }
    std::vector<float> k(static_cast<std::size_t>(shape.tokens * shape.head_dim));
    for (std::size_t i = 0; i < k.size(); ++i) { k[i] = elementValue(i + 15838); }
    std::vector<float> w(static_cast<std::size_t>(shape.tokens * shape.heads));
    for (std::size_t i = 0; i < w.size(); ++i) { w[i] = elementValue(i + 23757); }
    roundToStorage(q, dtype);
    roundToStorage(w, dtype);
    roundToStorage(k, secondary);
    std::vector<std::int32_t> cu_seqlens_q{0, static_cast<std::int32_t>(shape.tokens)};
    std::vector<std::int32_t> cu_seqlens_kv{0, static_cast<std::int32_t>(shape.tokens)};
    std::vector<std::int32_t> q_causal_offsets{0};
    std::vector<float> expected_out(static_cast<std::size_t>(shape.tokens * shape.tokens));
    std::vector<float> expected_denom(static_cast<std::size_t>(shape.tokens));
    hostDenseIndexerScoreThd(shape, q, k, w, expected_out, expected_denom, 0.25F);

    DeviceTensor q_device({static_cast<std::uint32_t>(shape.tokens),
                           static_cast<std::uint32_t>(shape.heads),
                           static_cast<std::uint32_t>(shape.head_dim)},
                          dtype);
    DeviceTensor k_device({static_cast<std::uint32_t>(shape.tokens), 1, static_cast<std::uint32_t>(shape.head_dim)},
                          secondary);
    DeviceTensor w_device({static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.heads)}, dtype);
    DeviceTensor cu_q_device({2}, FTRAIN_DATA_TYPE_INT32);
    DeviceTensor cu_kv_device({2}, FTRAIN_DATA_TYPE_INT32);
    DeviceTensor offsets_device({1}, FTRAIN_DATA_TYPE_INT32);
    DeviceTensor out_device({static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.tokens)},
                            FTRAIN_DATA_TYPE_FP32);
    DeviceTensor denom_device({static_cast<std::uint32_t>(shape.tokens)}, FTRAIN_DATA_TYPE_FP32);
    q_device.setHost(q);
    k_device.setHost(k);
    w_device.setHost(w);
    cu_q_device.setHost(cu_seqlens_q);
    cu_kv_device.setHost(cu_seqlens_kv);
    offsets_device.setHost(q_causal_offsets);
    const FTrainTensor causal_view = offsets_device.view();

    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&q_device, &k_device, &w_device, &cu_q_device, &cu_kv_device, &offsets_device};
    c.outputs = {&out_device, &denom_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.q                = q_device.view();
        args.k                = k_device.view();
        args.w                = w_device.view();
        args.cu_seqlens_q     = cu_q_device.view();
        args.cu_seqlens_kv    = cu_kv_device.view();
        args.q_causal_offsets = &causal_view;
        args.out              = out_device.view();
        args.denom            = denom_device.view();
        args.ratio            = 1;
        args.sm_scale         = 0.25F;
        args.max_seqlen_kv    = shape.tokens;
        return args;
    };
    c.expected.push_back({&out_device, encode(expected_out, FTRAIN_DATA_TYPE_FP32), "out", kBudget, {}});
    c.expected.push_back({&denom_device, encode(expected_denom, FTRAIN_DATA_TYPE_FP32), "denom", kBudget, {}});
    checkPlan<PlanApi>(c);
}

INSTANTIATE_TEST_SUITE_P(
    ShapeGrid, DenseIndexerScoreThdTest,
    testing::Combine(testing::Values(ShapeParam{8, 2, 32}, ShapeParam{33, 2, 64}, ShapeParam{128, 4, 128},
                                     ShapeParam{17, 32, 128}),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16)),
    gridName);

}  // namespace
