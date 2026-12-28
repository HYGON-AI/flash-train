// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The GDN2 backward Primitives against the fp64 recurrence, over the numerics shapes and budgets of the gfx938 kernels.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <flash_train/plan/gdn.h>

#include "../support/plan_check.hpp"

namespace {

using namespace ftrain_test;

FTRAIN_TEST_PLAN_API(GDNGdn2Backward);

// The budget: the worst error of a gradient over the reference's largest magnitude.
constexpr Tolerance kGrad{0.02, 0.0, true};

constexpr float kScale = 0.125F;

// The inputs and the fp64 recurrence over the values as the storage holds them; dq, dk, dv, dg, db and dw
// are judged, db and dw in bf16.
void runBackward(const char* title, std::uint32_t tokens, std::uint32_t keys, std::uint32_t values) {
    const std::size_t s  = tokens;
    const std::size_t k  = keys;
    const std::size_t v  = values;
    const std::size_t kv = k * v;

    std::vector<float> q(s * k), key(s * k), value(s * v), grad_out(s * v), gate(s * k, -0.01F), erase(s * k, 0.0625F),
        write(s * v, 0.5F);
    for (std::size_t i = 0; i < q.size(); ++i) {
        q[i]   = (static_cast<int>(i % 11) - 5) * 0.01F;
        key[i] = (static_cast<int>(i % 13) - 6) * 0.01F;
    }
    for (std::size_t i = 0; i < value.size(); ++i) {
        value[i]    = (static_cast<int>(i % 17) - 8) * 0.01F;
        grad_out[i] = (static_cast<int>(i % 19) - 9) * 0.01F;
    }
    roundToStorage(q, FTRAIN_DATA_TYPE_BF16);
    roundToStorage(key, FTRAIN_DATA_TYPE_BF16);
    roundToStorage(value, FTRAIN_DATA_TYPE_BF16);
    roundToStorage(grad_out, FTRAIN_DATA_TYPE_BF16);

    std::vector<double> dec(s * kv, 0.0), residual(s * v, 0.0), state(kv, 0.0), ds(kv, 0.0);
    for (std::size_t t = 0; t < s; ++t) {
        double* d = &dec[t * kv];
        double* r = &residual[t * v];
        for (std::size_t i = 0; i < k; ++i) {
            const double decay = std::exp(static_cast<double>(gate[t * k + i]));
            for (std::size_t j = 0; j < v; ++j) { d[i * v + j] = decay * state[i * v + j]; }
        }
        for (std::size_t j = 0; j < v; ++j) {
            double prediction = 0.0;
            for (std::size_t i = 0; i < k; ++i) {
                prediction += static_cast<double>(key[t * k + i]) * erase[t * k + i] * d[i * v + j];
            }
            r[j] = static_cast<double>(write[t * v + j]) * value[t * v + j] - prediction;
        }
        for (std::size_t i = 0; i < k; ++i) {
            const double ki = key[t * k + i];
            for (std::size_t j = 0; j < v; ++j) { state[i * v + j] = d[i * v + j] + ki * r[j]; }
        }
    }
    std::vector<double> ref_q(q.size(), 0.0), ref_k(key.size(), 0.0), ref_v(value.size(), 0.0), ref_g(gate.size(), 0.0),
        ref_b(erase.size(), 0.0), ref_w(write.size(), 0.0);
    for (std::size_t t = s; t-- > 0;) {
        const double* d = &dec[t * kv];
        const double* r = &residual[t * v];
        std::vector<double> dr(v, 0.0);
        for (std::size_t i = 0; i < k; ++i) {
            const double qi = q[t * k + i];
            double acc      = 0.0;
            for (std::size_t j = 0; j < v; ++j) {
                const double do_value  = grad_out[t * v + j];
                ds[i * v + j]         += static_cast<double>(kScale) * qi * do_value;
                acc                   += (d[i * v + j] + key[t * k + i] * r[j]) * do_value;
            }
            ref_q[t * k + i] = static_cast<double>(kScale) * acc;
        }
        for (std::size_t i = 0; i < k; ++i) {
            const double ki = key[t * k + i];
            for (std::size_t j = 0; j < v; ++j) {
                const double grad  = ds[i * v + j];
                dr[j]             += ki * grad;
                ref_k[t * k + i]  += grad * r[j];
            }
        }
        for (std::size_t j = 0; j < v; ++j) {
            ref_v[t * v + j] = write[t * v + j] * dr[j];
            ref_w[t * v + j] = value[t * v + j] * dr[j];
        }
        for (std::size_t i = 0; i < k; ++i) {
            const double decay = std::exp(static_cast<double>(gate[t * k + i]));
            const double ki    = key[t * k + i];
            const double bi    = erase[t * k + i];
            const double kb    = ki * bi;
            double dkb = 0.0, dgi = 0.0;
            for (std::size_t j = 0; j < v; ++j) {
                const std::size_t index  = i * v + j;
                const double ddec        = ds[index] - kb * dr[j];
                dkb                     -= d[index] * dr[j];
                dgi                     += ddec * d[index];
                ds[index]                = decay * ddec;
            }
            ref_k[t * k + i] += bi * dkb;
            ref_b[t * k + i]  = ki * dkb;
            ref_g[t * k + i]  = dgi;
        }
    }

    DeviceTensor q_device({1, tokens, 1, keys}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor k_device({1, tokens, 1, keys}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor v_device({1, tokens, 1, values}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor gate_device({1, tokens, 1, keys}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor erase_device({1, tokens, 1, keys}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor write_device({1, tokens, 1, values}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor grad_out_device({1, tokens, 1, values}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor dq_device({1, tokens, 1, keys}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor dk_device({1, tokens, 1, keys}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor dv_device({1, tokens, 1, values}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor dg_device({1, tokens, 1, keys}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor db_device({1, tokens, 1, keys}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor dw_device({1, tokens, 1, values}, FTRAIN_DATA_TYPE_BF16);
    q_device.setHost(q);
    k_device.setHost(key);
    v_device.setHost(value);
    gate_device.setHost(gate);
    erase_device.setHost(erase);
    write_device.setHost(write);
    grad_out_device.setHost(grad_out);

    const std::vector<float> ref_g_f(ref_g.begin(), ref_g.end());
    std::vector<float> ref_q_f(ref_q.begin(), ref_q.end());
    std::vector<float> ref_k_f(ref_k.begin(), ref_k.end());
    std::vector<float> ref_v_f(ref_v.begin(), ref_v.end());
    std::vector<float> ref_b_f(ref_b.begin(), ref_b.end());
    std::vector<float> ref_w_f(ref_w.begin(), ref_w.end());
    roundToStorage(ref_q_f, FTRAIN_DATA_TYPE_BF16);
    roundToStorage(ref_k_f, FTRAIN_DATA_TYPE_BF16);
    roundToStorage(ref_v_f, FTRAIN_DATA_TYPE_BF16);
    roundToStorage(ref_b_f, FTRAIN_DATA_TYPE_BF16);
    roundToStorage(ref_w_f, FTRAIN_DATA_TYPE_BF16);

    PlanCase<PlanApi::Args> plan_case;
    plan_case.title   = title;
    plan_case.inputs  = {&q_device, &k_device, &v_device, &gate_device, &erase_device, &write_device, &grad_out_device};
    plan_case.outputs = {&dq_device, &dk_device, &dv_device, &dg_device, &db_device, &dw_device};
    plan_case.args    = [&] {
        PlanApi::Args args{};
        args.q           = q_device.view();
        args.k           = k_device.view();
        args.v           = v_device.view();
        args.g           = gate_device.view();
        args.b           = erase_device.view();
        args.w           = write_device.view();
        args.grad_output = grad_out_device.view();
        args.dq          = dq_device.view();
        args.dk          = dk_device.view();
        args.dv          = dv_device.view();
        args.dg          = dg_device.view();
        args.db          = db_device.view();
        args.dw          = dw_device.view();
        args.scale       = kScale;
        return args;
    };
    plan_case.expected.push_back({&dq_device, encode(ref_q_f, FTRAIN_DATA_TYPE_BF16), "dq", kGrad, {}});
    plan_case.expected.push_back({&dk_device, encode(ref_k_f, FTRAIN_DATA_TYPE_BF16), "dk", kGrad, {}});
    plan_case.expected.push_back({&dv_device, encode(ref_v_f, FTRAIN_DATA_TYPE_BF16), "dv", kGrad, {}});
    plan_case.expected.push_back({&dg_device, encode(ref_g_f, FTRAIN_DATA_TYPE_FP32), "dg", kGrad, {}});
    plan_case.expected.push_back({&db_device, encode(ref_b_f, FTRAIN_DATA_TYPE_BF16), "db", kGrad, {}});
    plan_case.expected.push_back({&dw_device, encode(ref_w_f, FTRAIN_DATA_TYPE_BF16), "dw", kGrad, {}});
    checkPlan<PlanApi>(plan_case);
}

TEST(Gdn2BackwardNumerics, SixGradientsMatchFp64Recurrence) { runBackward("native", 512, 64, 64); }

// S not a multiple of the padded tile, with K, V <= 128: zero tokens are exact no-ops.
TEST(Gdn2BackwardNumerics, PaddedShapeMatchesFp64Recurrence) { runBackward("padded", 100, 96, 96); }

}  // namespace
