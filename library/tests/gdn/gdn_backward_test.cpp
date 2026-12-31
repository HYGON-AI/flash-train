// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The GDN backward Primitives against the fp64 recurrence, over the numerics shapes and budgets of the gfx938 kernels.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <flash_train/plan/gdn.h>

#include "../support/plan_check.hpp"

namespace {

using namespace ftrain_test;

FTRAIN_TEST_PLAN_API(GDNGdnBackward);

// The budget: the worst error of a gradient over the reference's largest magnitude.
constexpr Tolerance kGrad{0.02, 0.0, true};

constexpr std::uint32_t kKeys   = 64;
constexpr std::uint32_t kValues = 64;
constexpr float kScale          = 0.125F;

// The inputs, the fp64 recurrence over the values as the storage holds them, and the budget check of
// every gradient the call produces.
void runBackward(const char* title, std::uint32_t tokens, std::uint32_t v_heads, bool with_state) {
    const std::size_t s    = tokens;
    const std::size_t hv   = v_heads;
    const std::size_t kdim = kKeys;
    const std::size_t vdim = kValues;
    const std::size_t kv   = kdim * vdim;

    std::vector<float> q(s * kdim), key(s * kdim), value(s * hv * vdim), grad_out(s * hv * vdim), gate(s * hv, -0.01F),
        beta(s * hv, 0.25F), h0(hv * kv, 0.0F), dht(hv * kv, 0.0F);
    for (std::size_t i = 0; i < q.size(); ++i) {
        q[i]   = (static_cast<int>(i % 11) - 5) * 0.01F;
        key[i] = (static_cast<int>(i % 13) - 6) * 0.01F;
    }
    for (std::size_t i = 0; i < value.size(); ++i) {
        value[i]    = (static_cast<int>(i % 17) - 8) * 0.01F;
        grad_out[i] = (static_cast<int>(i % 19) - 9) * 0.01F;
    }
    // Use asymmetric [K, V] patterns so K-first / V-first layout mismatches cannot cancel out
    // (64 % 7 == 1 and 64 % 9 == 1 previously produced symmetric matrices with i % 7 and i % 9).
    for (std::size_t i = 0; i < h0.size(); ++i) {
        const std::size_t local = i % kv;
        const int row           = static_cast<int>(local / vdim);
        const int col           = static_cast<int>(local % vdim);
        h0[i]                   = (static_cast<int>((row * 3 + col) % 7) - 3) * 0.01F;
        dht[i]                  = (static_cast<int>((row * 5 + col) % 9) - 4) * 0.01F;
    }
    roundToStorage(q, FTRAIN_DATA_TYPE_BF16);
    roundToStorage(key, FTRAIN_DATA_TYPE_BF16);
    roundToStorage(value, FTRAIN_DATA_TYPE_BF16);
    roundToStorage(grad_out, FTRAIN_DATA_TYPE_BF16);

    std::vector<double> ref_q(q.size(), 0.0), ref_k(key.size(), 0.0), ref_v(value.size(), 0.0), ref_g(gate.size(), 0.0),
        ref_beta(beta.size(), 0.0), ref_h0(h0.size(), 0.0);
    for (std::size_t head = 0; head < hv; ++head) {
        std::vector<double> p(s * kv, 0.0), residual(s * vdim, 0.0), state(kv, 0.0), ds(kv, 0.0);
        if (with_state) {
            for (std::size_t i = 0; i < kv; ++i) { state[i] = h0[head * kv + i]; }
            for (std::size_t i = 0; i < kv; ++i) { ds[i] = dht[head * kv + i]; }
        }
        for (std::size_t t = 0; t < s; ++t) {
            double* pt         = &p[t * kv];
            double* e          = &residual[t * vdim];
            const double decay = std::exp(static_cast<double>(gate[t * hv + head]));
            for (std::size_t i = 0; i < kv; ++i) { pt[i] = state[i] * decay; }
            for (std::size_t j = 0; j < vdim; ++j) {
                double prediction = 0.0;
                for (std::size_t i = 0; i < kdim; ++i) { prediction += key[t * kdim + i] * pt[i * vdim + j]; }
                e[j] = value[(t * hv + head) * vdim + j] - prediction;
            }
            for (std::size_t i = 0; i < kdim; ++i) {
                const double ki = key[t * kdim + i];
                for (std::size_t j = 0; j < vdim; ++j) {
                    state[i * vdim + j] = pt[i * vdim + j] + beta[t * hv + head] * ki * e[j];
                }
            }
        }
        for (std::size_t t = s; t-- > 0;) {
            const double* pt        = &p[t * kv];
            const double* e         = &residual[t * vdim];
            const std::size_t vbase = (t * hv + head) * vdim;
            for (std::size_t i = 0; i < kdim; ++i) {
                const double ki = key[t * kdim + i];
                const double bt = beta[t * hv + head];
                double acc      = 0.0;
                for (std::size_t j = 0; j < vdim; ++j) {
                    const double do_value  = grad_out[vbase + j];
                    acc                   += (pt[i * vdim + j] + bt * ki * e[j]) * do_value;
                    ds[i * vdim + j]      += static_cast<double>(kScale) * q[t * kdim + i] * do_value;
                }
                ref_q[t * kdim + i] += static_cast<double>(kScale) * acc;
            }
            std::vector<double> kd(vdim, 0.0), de(vdim, 0.0);
            for (std::size_t i = 0; i < kdim; ++i) {
                const double ki = key[t * kdim + i];
                for (std::size_t j = 0; j < vdim; ++j) { kd[j] += ki * ds[i * vdim + j]; }
            }
            double db = 0.0;
            for (std::size_t j = 0; j < vdim; ++j) {
                de[j]             = beta[t * hv + head] * kd[j];
                db               += kd[j] * e[j];
                ref_v[vbase + j]  = de[j];
            }
            ref_beta[t * hv + head] = db;
            double dgt              = 0.0;
            const double decay      = std::exp(static_cast<double>(gate[t * hv + head]));
            for (std::size_t i = 0; i < kdim; ++i) {
                const double ki = key[t * kdim + i];
                const double bt = beta[t * hv + head];
                double dki      = 0.0;
                for (std::size_t j = 0; j < vdim; ++j) {
                    const std::size_t index  = i * vdim + j;
                    dki                     += bt * ds[index] * e[j] - pt[index] * de[j];
                    const double dp          = ds[index] - ki * de[j];
                    dgt                     += dp * pt[index];
                    ds[index]                = decay * dp;
                }
                ref_k[t * kdim + i] += dki;
            }
            ref_g[t * hv + head] = dgt;
        }
        if (with_state) {
            for (std::size_t i = 0; i < kv; ++i) { ref_h0[head * kv + i] = ds[i]; }
        }
    }

    DeviceTensor q_device({1, tokens, 1, kKeys}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor k_device({1, tokens, 1, kKeys}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor v_device({1, tokens, v_heads, kValues}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor gate_device({1, tokens, v_heads}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor beta_device({1, tokens, v_heads}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor grad_out_device({1, tokens, v_heads, kValues}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor h0_device({1, v_heads, kKeys, kValues}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor dht_device({1, v_heads, kKeys, kValues}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor dq_device({1, tokens, 1, kKeys}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor dk_device({1, tokens, 1, kKeys}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor dv_device({1, tokens, v_heads, kValues}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor dg_device({1, tokens, v_heads}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor dbeta_device({1, tokens, v_heads}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor dh0_device({1, v_heads, kKeys, kValues}, FTRAIN_DATA_TYPE_FP32);
    q_device.setHost(q);
    k_device.setHost(key);
    v_device.setHost(value);
    gate_device.setHost(gate);
    beta_device.setHost(beta);
    grad_out_device.setHost(grad_out);
    if (with_state) {
        h0_device.setHost(h0);
        dht_device.setHost(dht);
    }
    const FTrainTensor h0_view  = h0_device.view();
    const FTrainTensor dht_view = dht_device.view();
    const FTrainTensor dh0_view = dh0_device.view();

    const std::vector<float> ref_g_f(ref_g.begin(), ref_g.end());
    const std::vector<float> ref_beta_f(ref_beta.begin(), ref_beta.end());
    const std::vector<float> ref_h0_f(ref_h0.begin(), ref_h0.end());
    std::vector<float> ref_q_f(ref_q.begin(), ref_q.end());
    std::vector<float> ref_k_f(ref_k.begin(), ref_k.end());
    std::vector<float> ref_v_f(ref_v.begin(), ref_v.end());
    roundToStorage(ref_q_f, FTRAIN_DATA_TYPE_BF16);
    roundToStorage(ref_k_f, FTRAIN_DATA_TYPE_BF16);
    roundToStorage(ref_v_f, FTRAIN_DATA_TYPE_BF16);

    PlanCase<PlanApi::Args> plan_case;
    plan_case.title   = title;
    plan_case.inputs  = {&q_device, &k_device, &v_device, &gate_device, &beta_device, &grad_out_device};
    plan_case.outputs = {&dq_device, &dk_device, &dv_device, &dg_device, &dbeta_device};
    if (with_state) {
        plan_case.inputs.push_back(&h0_device);
        plan_case.inputs.push_back(&dht_device);
        plan_case.outputs.push_back(&dh0_device);
    }
    plan_case.args = [&] {
        PlanApi::Args args{};
        args.q           = q_device.view();
        args.k           = k_device.view();
        args.v           = v_device.view();
        args.g           = gate_device.view();
        args.beta        = beta_device.view();
        args.grad_output = grad_out_device.view();
        args.h0          = with_state ? &h0_view : nullptr;
        args.dht         = with_state ? &dht_view : nullptr;
        args.dq          = dq_device.view();
        args.dk          = dk_device.view();
        args.dv          = dv_device.view();
        args.dg          = dg_device.view();
        args.dbeta       = dbeta_device.view();
        args.dh0         = with_state ? &dh0_view : nullptr;
        args.scale       = kScale;
        return args;
    };
    plan_case.expected.push_back({&dq_device, encode(ref_q_f, FTRAIN_DATA_TYPE_BF16), "dq", kGrad, {}});
    plan_case.expected.push_back({&dk_device, encode(ref_k_f, FTRAIN_DATA_TYPE_BF16), "dk", kGrad, {}});
    plan_case.expected.push_back({&dv_device, encode(ref_v_f, FTRAIN_DATA_TYPE_BF16), "dv", kGrad, {}});
    plan_case.expected.push_back({&dg_device, encode(ref_g_f, FTRAIN_DATA_TYPE_FP32), "dg", kGrad, {}});
    plan_case.expected.push_back({&dbeta_device, encode(ref_beta_f, FTRAIN_DATA_TYPE_FP32), "dbeta", kGrad, {}});
    if (with_state) {
        plan_case.expected.push_back({&dh0_device, encode(ref_h0_f, FTRAIN_DATA_TYPE_FP32), "dh0 K-first", kGrad, {}});
    }
    checkPlan<PlanApi>(plan_case);
}

TEST(GdnBackwardNumerics, StateGradientsKFirst) { runBackward("native state", 512, 1, true); }

TEST(GdnBackwardNumerics, GqaWithoutState) { runBackward("native gqa", 512, 2, false); }

// S not a multiple of the padded tile: zero tokens are exact no-ops.
TEST(GdnBackwardNumerics, PaddedShapeWithState) { runBackward("padded state", 100, 1, true); }

}  // namespace
