// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The GDN forward Primitives against the fp64 recurrence, over the numerics shapes and budgets of the gfx938 kernels.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <flash_train/plan/gdn.h>

#include "../support/plan_check.hpp"

namespace {

using namespace ftrain_test;

FTRAIN_TEST_PLAN_API(GDNGdnForward);

// The budgets: the worst error of an output over the reference's largest magnitude.
constexpr Tolerance kFp32{0.015, 0.0, true};
constexpr Tolerance kBf16{0.08, 0.0, true};
constexpr Tolerance kState{0.015, 0.0, true};

struct ForwardCase final {
    std::uint32_t tokens;
    std::uint32_t keys;
    std::uint32_t values;
    bool with_state;
    FTrainDataType type;
};

// The inputs, the fp64 recurrence over the values as the storage holds them, and the budget check of
// every output the call produces.
void runForward(const char* title, const ForwardCase& spec) {
    const std::size_t s    = spec.tokens;
    const std::size_t k    = spec.keys;
    const std::size_t v    = spec.values;
    constexpr float kScale = 0.25F;

    std::vector<float> q(s * k), key(s * k), value(s * v), g(s, -0.02F), beta(s, 0.2F), h0(k * v, 0.0F);
    for (std::size_t i = 0; i < q.size(); ++i) {
        q[i]   = (static_cast<int>(i % 7) - 3) * 0.03F;
        key[i] = (static_cast<int>(i % 11) - 5) * 0.02F;
    }
    for (std::size_t i = 0; i < value.size(); ++i) { value[i] = (static_cast<int>(i % 13) - 6) * 0.03F; }
    for (std::size_t i = 0; i < h0.size(); ++i) { h0[i] = (static_cast<int>(i % 17) - 8) * 0.003F; }
    roundToStorage(q, spec.type);
    roundToStorage(key, spec.type);
    roundToStorage(value, spec.type);

    std::vector<double> state(k * v, 0.0);
    std::vector<float> expected(s * v);
    if (spec.with_state) {
        for (std::size_t i = 0; i < state.size(); ++i) { state[i] = h0[i]; }
    }
    for (std::size_t t = 0; t < s; ++t) {
        const double decay = std::exp(static_cast<double>(g[t]));
        for (double& item : state) { item *= decay; }
        std::vector<double> prediction(v, 0.0);
        for (std::size_t i = 0; i < k; ++i) {
            const double ki = key[t * k + i];
            for (std::size_t j = 0; j < v; ++j) { prediction[j] += ki * state[i * v + j]; }
        }
        for (std::size_t i = 0; i < k; ++i) {
            const double ki = key[t * k + i];
            for (std::size_t j = 0; j < v; ++j) {
                state[i * v + j] += static_cast<double>(beta[t]) * ki * (value[t * v + j] - prediction[j]);
            }
        }
        for (std::size_t j = 0; j < v; ++j) {
            double output = 0.0;
            for (std::size_t i = 0; i < k; ++i) { output += q[t * k + i] * state[i * v + j]; }
            expected[t * v + j] = static_cast<float>(static_cast<double>(kScale) * output);
        }
    }
    roundToStorage(expected, spec.type);
    const std::vector<float> final_state(state.begin(), state.end());

    DeviceTensor q_device({1, spec.tokens, 1, spec.keys}, spec.type);
    DeviceTensor k_device({1, spec.tokens, 1, spec.keys}, spec.type);
    DeviceTensor v_device({1, spec.tokens, 1, spec.values}, spec.type);
    DeviceTensor g_device({1, spec.tokens, 1}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor beta_device({1, spec.tokens, 1}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor out_device({1, spec.tokens, 1, spec.values}, spec.type);
    DeviceTensor h0_device({1, 1, spec.keys, spec.values}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor ht_device({1, 1, spec.keys, spec.values}, FTRAIN_DATA_TYPE_FP32);
    q_device.setHost(q);
    k_device.setHost(key);
    v_device.setHost(value);
    g_device.setHost(g);
    beta_device.setHost(beta);
    if (spec.with_state) { h0_device.setHost(h0); }
    const FTrainTensor h0_view = h0_device.view();
    const FTrainTensor ht_view = ht_device.view();

    PlanCase<PlanApi::Args> plan_case;
    plan_case.title   = title;
    plan_case.inputs  = {&q_device, &k_device, &v_device, &g_device, &beta_device};
    plan_case.outputs = {&out_device};
    if (spec.with_state) {
        plan_case.inputs.push_back(&h0_device);
        plan_case.outputs.push_back(&ht_device);
    }
    plan_case.args = [&] {
        PlanApi::Args args{};
        args.q     = q_device.view();
        args.k     = k_device.view();
        args.v     = v_device.view();
        args.g     = g_device.view();
        args.beta  = beta_device.view();
        args.h0    = spec.with_state ? &h0_view : nullptr;
        args.out   = out_device.view();
        args.ht    = spec.with_state ? &ht_view : nullptr;
        args.scale = kScale;
        return args;
    };
    const Tolerance budget = spec.type == FTRAIN_DATA_TYPE_FP32 ? kFp32 : kBf16;
    plan_case.expected.push_back({&out_device, encode(expected, spec.type), "out", budget, {}});
    if (spec.with_state) {
        plan_case.expected.push_back({&ht_device, encode(final_state, FTRAIN_DATA_TYPE_FP32), "ht", kState, {}});
    }
    checkPlan<PlanApi>(plan_case);
}

TEST(GdnForwardNumerics, Fp32WithState) {
    runForward("fp32 with state", ForwardCase{32, 16, 16, true, FTRAIN_DATA_TYPE_FP32});
}

TEST(GdnForwardNumerics, Bf16WithState) {
    runForward("bf16 with state", ForwardCase{32, 16, 16, true, FTRAIN_DATA_TYPE_BF16});
}

TEST(GdnForwardNumerics, Bf16LongSequence) {
    runForward("bf16 long sequence", ForwardCase{512, 64, 64, false, FTRAIN_DATA_TYPE_BF16});
}

TEST(GdnForwardNumerics, Bf16PaddedShape) {
    runForward("bf16 padded shape", ForwardCase{100, 96, 160, false, FTRAIN_DATA_TYPE_BF16});
}

TEST(GdnForwardNumerics, Bf16PaddedState) {
    runForward("bf16 padded state", ForwardCase{65, 16, 16, true, FTRAIN_DATA_TYPE_BF16});
}

// The non-gfx938 suite's long sequence over the small head, kept for its coverage of S beyond the padded tile.
TEST(GdnForwardNumerics, Bf16LongSequenceSmallHead) {
    runForward("bf16 long small-head sequence", ForwardCase{512, 16, 16, false, FTRAIN_DATA_TYPE_BF16});
}

}  // namespace
