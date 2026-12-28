// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The GDN2 forward Primitives against the fp64 recurrence, over the numerics shapes and budgets of the gfx938 kernels.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <flash_train/plan/gdn.h>

#include "../support/plan_check.hpp"

namespace {

using namespace ftrain_test;

FTRAIN_TEST_PLAN_API(GDNGdn2Forward);

// The budget: the worst error of the output over the reference's largest magnitude.
constexpr Tolerance kBf16{0.08, 0.0, true};

constexpr float kScale = 0.125F;

// The inputs, the fp64 recurrence over the values as the storage holds them, and the budget check of out.
void runForward(const char* title, std::uint32_t tokens, std::uint32_t heads, std::uint32_t v_heads, std::uint32_t keys,
                std::uint32_t values) {
    const std::size_t s  = tokens;
    const std::size_t h  = heads;
    const std::size_t hv = v_heads;
    const std::size_t k  = keys;
    const std::size_t v  = values;

    std::vector<float> q(s * h * k), key(s * h * k), value(s * hv * v), gate(s * hv * k, -0.01F),
        erase(s * hv * k, 0.06F), write(s * hv * v, 0.5F);
    for (std::size_t i = 0; i < q.size(); ++i) {
        q[i]   = (static_cast<int>(i % 11) - 5) * 0.01F;
        key[i] = (static_cast<int>(i % 13) - 6) * 0.01F;
    }
    for (std::size_t i = 0; i < value.size(); ++i) { value[i] = (static_cast<int>(i % 17) - 8) * 0.01F; }
    roundToStorage(q, FTRAIN_DATA_TYPE_BF16);
    roundToStorage(key, FTRAIN_DATA_TYPE_BF16);
    roundToStorage(value, FTRAIN_DATA_TYPE_BF16);

    std::vector<float> expected(s * hv * v);
    for (std::size_t head = 0; head < hv; ++head) {
        std::vector<double> state(k * v, 0.0);
        for (std::size_t t = 0; t < s; ++t) {
            const std::size_t qbase = t * k;
            const std::size_t gbase = (t * hv + head) * k;
            const std::size_t vbase = (t * hv + head) * v;
            for (std::size_t i = 0; i < k; ++i) {
                const double decay = std::exp(static_cast<double>(gate[gbase + i]));
                for (std::size_t j = 0; j < v; ++j) { state[i * v + j] *= decay; }
            }
            std::vector<double> prediction(v, 0.0);
            for (std::size_t i = 0; i < k; ++i) {
                const double kb = static_cast<double>(key[qbase + i]) * erase[gbase + i];
                for (std::size_t j = 0; j < v; ++j) { prediction[j] += kb * state[i * v + j]; }
            }
            for (std::size_t i = 0; i < k; ++i) {
                const double ki = key[qbase + i];
                for (std::size_t j = 0; j < v; ++j) {
                    state[i * v + j] += ki * (static_cast<double>(write[vbase + j]) * value[vbase + j] - prediction[j]);
                }
            }
            for (std::size_t j = 0; j < v; ++j) {
                double sum = 0.0;
                for (std::size_t i = 0; i < k; ++i) { sum += q[qbase + i] * state[i * v + j]; }
                expected[vbase + j] = static_cast<float>(static_cast<double>(kScale) * sum);
            }
        }
    }
    roundToStorage(expected, FTRAIN_DATA_TYPE_BF16);

    DeviceTensor q_device({1, tokens, heads, keys}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor k_device({1, tokens, heads, keys}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor v_device({1, tokens, v_heads, values}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor gate_device({1, tokens, v_heads, keys}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor erase_device({1, tokens, v_heads, keys}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor write_device({1, tokens, v_heads, values}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor out_device({1, tokens, v_heads, values}, FTRAIN_DATA_TYPE_BF16);
    q_device.setHost(q);
    k_device.setHost(key);
    v_device.setHost(value);
    gate_device.setHost(gate);
    erase_device.setHost(erase);
    write_device.setHost(write);

    PlanCase<PlanApi::Args> plan_case;
    plan_case.title   = title;
    plan_case.inputs  = {&q_device, &k_device, &v_device, &gate_device, &erase_device, &write_device};
    plan_case.outputs = {&out_device};
    plan_case.args    = [&] {
        PlanApi::Args args{};
        args.q     = q_device.view();
        args.k     = k_device.view();
        args.v     = v_device.view();
        args.g     = gate_device.view();
        args.b     = erase_device.view();
        args.w     = write_device.view();
        args.out   = out_device.view();
        args.scale = kScale;
        return args;
    };
    plan_case.expected.push_back({&out_device, encode(expected, FTRAIN_DATA_TYPE_BF16), "out", kBf16, {}});
    checkPlan<PlanApi>(plan_case);
}

TEST(Gdn2ForwardNumerics, GqaMatchesFp64Recurrence) { runForward("native", 512, 1, 2, 64, 64); }

// The route pads any S up to a multiple of 64 and K/V to {K <= 128, V <= 256}: zero tokens and channels are
// exact no-ops.
TEST(Gdn2ForwardNumerics, PaddedShapeMatchesFp64Recurrence) { runForward("padded", 100, 1, 2, 96, 160); }

}  // namespace
