// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The KDA backward's Primitives against the reference: each over the saved tensors of the forward
// Primitive of its own index, h and state being opaque; the whole call and the context-parallel phase 1,
// every judged output of every case.

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <flash_train/plan/kda.h>

#include "../support/plan_check.hpp"
#include "kda_reference.hpp"

namespace {

using namespace ftrain_test;

namespace forward_api {
FTRAIN_TEST_PLAN_API(KDAKdaForward);
}
FTRAIN_TEST_PLAN_API(KDAKdaBackward);

// One case: the shape, the dtype, the switches, the extra ports and the draw's own stream.
struct Case final {
    const char* name;
    kda::Shape shape;
    FTrainDataType type;
    kda::Options options;
    bool with_dht      = false;  // a gradient against the final state
    bool dh0           = true;   // the gradient against the initial state produced
    bool from_qn       = false;  // q and k absent, qn and kn the normalized rows
    std::uint32_t seed = 0;
};

const std::vector<std::int32_t> kCu{0, 65, 65, 128};
const std::vector<std::int32_t> kShort{0, 1, 2, 66, 66, 130};
const std::vector<std::int32_t> kEmpty{0, 0, 65, 65, 128};

const std::vector<Case> kCases = {
    {"Bf16T7K16V24GateH0DhtDh0", {7, 1, 16, 24, {}}, FTRAIN_DATA_TYPE_BF16, {true, true, true, false}, true, true},
    {"Fp32T7H2K16V24NoDht", {7, 2, 16, 24, {}}, FTRAIN_DATA_TYPE_FP32, {false, true, false, false}, false, true},
    {"Bf16T70K128V128", {70, 1, 128, 128, {}}, FTRAIN_DATA_TYPE_BF16, {false, true, false, false}, false, true},
    {"Bf16T128H2K128V128GateH0Dht",
     {128, 2, 128, 128, {}},
     FTRAIN_DATA_TYPE_BF16, {true, true, true, false},
     true, true},
    {"Bf16Seqs65_0_63Dht", {128, 1, 128, 128, kCu}, FTRAIN_DATA_TYPE_BF16, {false, true, false, false}, true, true},
    {"Bf16T128NoL2norm", {128, 1, 128, 128, {}}, FTRAIN_DATA_TYPE_BF16, {false, false, false, false}, false, true},
    {"Fp32T130H0NoDhtNoDh0", {130, 1, 128, 128, {}}, FTRAIN_DATA_TYPE_FP32, {false, true, true, false}, false, false},
    {"Bf16T128FromQnKn",
     {128, 1, 128, 128, {}},
     FTRAIN_DATA_TYPE_BF16, {true, true, false, false, true},
     false, true,
     true, 8},
    {"Bf16T128WithForwardH",
     {128, 1, 128, 128, {}},
     FTRAIN_DATA_TYPE_BF16, {true, true, true, false, true, true},
     false, true,
     false, 9},
    {"Bf16T128WithForwardState",
     {128, 1, 128, 128, {}},
     FTRAIN_DATA_TYPE_BF16, {true, true, true, false, true, false, true},
     false, true,
     false, 10},
    {"Fp16T5K32V48Gate", {5, 1, 32, 48, {}}, FTRAIN_DATA_TYPE_FP16, {true, true, false, false}, false, true, false, 11},
    {"Bf16T64Phase1Dh0",
     {64, 1, 128, 128, {}},
     FTRAIN_DATA_TYPE_BF16, {true, true, true, false, false, false, false, 1},
     false, true,
     false, 12},
    {"Bf16SeqsShortFromQn",
     {130, 2, 128, 128, kShort},
     FTRAIN_DATA_TYPE_BF16, {true, true, false, false, true, false, false, 0},
     false, true,
     true, 13},
    {"Fp32SeqsEmptyFromQK",
     {128, 1, 16, 24, kEmpty},
     FTRAIN_DATA_TYPE_FP32, {true, true, false, false, false, false, false, 0},
     false, true,
     false, 14},
};

class KdaBackwardTest : public testing::TestWithParam<Case> {};

TEST_P(KdaBackwardTest, MatchesReference) {
    const Case& params              = GetParam();
    const kda::Shape& s             = params.shape;
    const kda::Options& o           = params.options;
    const int n                     = kda::seqs(s);
    const int has_cu                = s.cu.empty() ? 0 : 1;
    const bool gradients            = o.cp_phase == 0 || o.cp_phase == 3;
    const bool dh0                  = params.dh0 && o.cp_phase != 4;
    const FTrainDataType gate_type  = o.gate ? FTRAIN_DATA_TYPE_BF16 : FTRAIN_DATA_TYPE_FP32;
    const Tolerance against_generic = kda::againstGeneric();

    kda::Inputs in = kda::draw(s, params.type, o, params.with_dht, params.seed);

    // The inputs the forward and the backward share.
    DeviceTensor q_device({s.t, s.h, s.k}, params.type);
    DeviceTensor k_device({s.t, s.h, s.k}, params.type);
    DeviceTensor v_device({s.t, s.h, s.v}, params.type);
    DeviceTensor g_device({s.t, s.h, s.k}, gate_type);
    DeviceTensor beta_device({s.t, s.h}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor a_log_device({s.h}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor dt_bias_device({s.h, s.k}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor h0_device({static_cast<std::uint32_t>(n), s.h, s.k, s.v}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor dht_device({static_cast<std::uint32_t>(n), s.h, s.k, s.v}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor cu_device({static_cast<std::uint32_t>(s.cu.size())}, FTRAIN_DATA_TYPE_INT32);
    DeviceTensor dout_device({s.t, s.h, s.v}, params.type);
    q_device.setHost(in.q);
    k_device.setHost(in.k);
    v_device.setHost(in.v);
    g_device.setHost(in.g);
    beta_device.setHost(in.beta);
    dout_device.setHost(in.dout);
    if (o.gate) {
        a_log_device.setHost(in.a_log);
        dt_bias_device.setHost(in.dt_bias);
    }
    if (o.with_h0) { h0_device.setHost(in.h0); }
    if (params.with_dht) { dht_device.setHost(in.dht); }
    if (has_cu != 0) { cu_device.setHost(toBytes(s.cu)); }

    // The forward's outputs, the saved tensors the backward reads among them.
    DeviceTensor o_device({s.t, s.h, s.v}, params.type);
    DeviceTensor aqk_device({s.t, s.h, 64}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor akk_device({s.t, s.h, 64}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor qrst_device({s.t, s.h}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor krst_device({s.t, s.h}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor qn_device({s.t, s.h, s.k}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor kn_device({s.t, s.h, s.k}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor h_device({static_cast<std::uint32_t>(ftrainKdaSavedHElements(s.t, s.h, n, has_cu))},
                          FTRAIN_DATA_TYPE_BF16);
    DeviceTensor state_device({static_cast<std::uint32_t>(ftrainKdaStateElements(s.t, s.h, n, has_cu))},
                              FTRAIN_DATA_TYPE_BF16);

    // The gradients: dq, dk, dv, dg, dbeta, then da_log and ddt_bias with the gate, then dh0.
    DeviceTensor dq_device({s.t, s.h, s.k}, params.type);
    DeviceTensor dk_device({s.t, s.h, s.k}, params.type);
    DeviceTensor dv_device({s.t, s.h, s.v}, params.type);
    DeviceTensor dg_device({s.t, s.h, s.k}, gate_type);
    DeviceTensor dbeta_device({s.t, s.h}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor da_log_device({s.h}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor ddt_bias_device({s.h, s.k}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor dh0_device({static_cast<std::uint32_t>(n), s.h, s.k, s.v}, FTRAIN_DATA_TYPE_FP32);

    // The optional ports' views, at addresses that outlive both Plans.
    const FTrainTensor a_log_view    = a_log_device.view();
    const FTrainTensor dt_bias_view  = dt_bias_device.view();
    const FTrainTensor cu_view       = cu_device.view();
    const FTrainTensor h0_view       = h0_device.view();
    const FTrainTensor dht_view      = dht_device.view();
    const FTrainTensor qrst_view     = qrst_device.view();
    const FTrainTensor krst_view     = krst_device.view();
    const FTrainTensor qn_view       = qn_device.view();
    const FTrainTensor kn_view       = kn_device.view();
    const FTrainTensor h_view        = h_device.view();
    const FTrainTensor state_view    = state_device.view();
    const FTrainTensor q_view        = q_device.view();
    const FTrainTensor k_view        = k_device.view();
    const FTrainTensor da_log_view   = da_log_device.view();
    const FTrainTensor ddt_bias_view = ddt_bias_device.view();
    const FTrainTensor dh0_view      = dh0_device.view();

    // The forward: its Primitive of an index writes the saved tensors the backward's Primitive of that index
    // reads.
    std::vector<DeviceTensor*> forward_inputs = {&q_device, &k_device, &v_device, &g_device, &beta_device};
    if (o.gate) {
        forward_inputs.push_back(&a_log_device);
        forward_inputs.push_back(&dt_bias_device);
    }
    if (o.with_h0) { forward_inputs.push_back(&h0_device); }
    if (has_cu != 0) { forward_inputs.push_back(&cu_device); }
    const std::vector<DeviceTensor*> forward_outputs = {&o_device,
                                                        &aqk_device,
                                                        &akk_device,
                                                        &qrst_device,
                                                        &krst_device,
                                                        &qn_device,
                                                        &kn_device,
                                                        &h_device,
                                                        &state_device};
    forward_api::PlanApi::Args forward_args{};
    forward_args.q             = q_device.view();
    forward_args.k             = k_device.view();
    forward_args.v             = v_device.view();
    forward_args.g             = g_device.view();
    forward_args.beta          = beta_device.view();
    forward_args.a_log         = o.gate ? &a_log_view : nullptr;
    forward_args.dt_bias       = o.gate ? &dt_bias_view : nullptr;
    forward_args.cu_seqlens    = has_cu != 0 ? &cu_view : nullptr;
    forward_args.o             = o_device.view();
    forward_args.q_rstd        = o.l2norm ? &qrst_view : nullptr;
    forward_args.k_rstd        = o.l2norm ? &krst_view : nullptr;
    forward_args.aqk           = aqk_device.view();
    forward_args.akk           = akk_device.view();
    forward_args.qn            = o.save_qkn ? &qn_view : nullptr;
    forward_args.kn            = o.save_qkn ? &kn_view : nullptr;
    forward_args.h             = o.save_h ? &h_view : nullptr;
    forward_args.state         = o.keep_state ? &state_view : nullptr;
    forward_args.initial_state = o.with_h0 ? &h0_view : nullptr;
    forward_args.attributes = FTrainKDAAttributes{0.125F, o.gate ? -1.0F : 0.0F, o.gate ? 1 : 0, o.l2norm ? 1 : 0, 0};
    forward_api::PlanApi::Plan forward_plan = nullptr;
    ASSERT_EQ(forward_api::PlanApi::create(&forward_plan, &forward_args), FTRAIN_STATUS_SUCCESS)
        << ftrainGetLastMessage();
    std::uint32_t forward_count = 0;
    ASSERT_EQ(forward_api::PlanApi::count(forward_plan, &forward_count), FTRAIN_STATUS_SUCCESS)
        << ftrainGetLastMessage();
    std::vector<std::uint64_t> forward_bytes(forward_count, 0);
    for (std::uint32_t i = 0; i < forward_count; ++i) {
        ASSERT_EQ(forward_api::PlanApi::workspace(forward_plan, i, &forward_bytes[i]), FTRAIN_STATUS_SUCCESS)
            << ftrainGetLastMessage();
    }
    const Workspace forward_workspace(*std::max_element(forward_bytes.begin(), forward_bytes.end()));

    PlanCase<PlanApi::Args> plan_case;
    plan_case.title  = params.name;
    plan_case.inputs = {&dout_device, &v_device, &g_device, &beta_device};
    if (!params.from_qn) {
        plan_case.inputs.push_back(&q_device);
        plan_case.inputs.push_back(&k_device);
    }
    if (o.gate) {
        plan_case.inputs.push_back(&a_log_device);
        plan_case.inputs.push_back(&dt_bias_device);
    }
    if (has_cu != 0) { plan_case.inputs.push_back(&cu_device); }
    if (o.l2norm) {
        plan_case.inputs.push_back(&qrst_device);
        plan_case.inputs.push_back(&krst_device);
    }
    plan_case.inputs.push_back(&aqk_device);
    plan_case.inputs.push_back(&akk_device);
    if (o.save_qkn) {
        plan_case.inputs.push_back(&qn_device);
        plan_case.inputs.push_back(&kn_device);
    }
    if (o.save_h) { plan_case.inputs.push_back(&h_device); }
    if (o.keep_state) { plan_case.inputs.push_back(&state_device); }
    if (o.with_h0) { plan_case.inputs.push_back(&h0_device); }
    if (params.with_dht) { plan_case.inputs.push_back(&dht_device); }
    plan_case.args = [&] {
        PlanApi::Args args{};
        args.grad_output   = dout_device.view();
        args.q             = params.from_qn ? nullptr : &q_view;
        args.k             = params.from_qn ? nullptr : &k_view;
        args.v             = v_device.view();
        args.g             = g_device.view();
        args.beta          = beta_device.view();
        args.a_log         = o.gate ? &a_log_view : nullptr;
        args.dt_bias       = o.gate ? &dt_bias_view : nullptr;
        args.cu_seqlens    = has_cu != 0 ? &cu_view : nullptr;
        args.q_rstd        = o.l2norm ? &qrst_view : nullptr;
        args.k_rstd        = o.l2norm ? &krst_view : nullptr;
        args.aqk           = aqk_device.view();
        args.akk           = akk_device.view();
        args.qn            = o.save_qkn ? &qn_view : nullptr;
        args.kn            = o.save_qkn ? &kn_view : nullptr;
        args.dq            = dq_device.view();
        args.dk            = dk_device.view();
        args.dv            = dv_device.view();
        args.dg            = dg_device.view();
        args.dbeta         = dbeta_device.view();
        args.da_log        = o.gate ? &da_log_view : nullptr;
        args.ddt_bias      = o.gate ? &ddt_bias_view : nullptr;
        args.h             = o.save_h ? &h_view : nullptr;
        args.state         = o.keep_state ? &state_view : nullptr;
        args.initial_state = o.with_h0 ? &h0_view : nullptr;
        args.dht           = params.with_dht ? &dht_view : nullptr;
        args.dh0           = dh0 ? &dh0_view : nullptr;
        args.attributes =
            FTrainKDAAttributes{0.125F, o.gate ? -1.0F : 0.0F, o.gate ? 1 : 0, o.l2norm ? 1 : 0, o.cp_phase};
        return args;
    };
    // The judged gradients, the outputs in their order; the generic pair's run fills their references.
    std::vector<kda::JudgedGradient> judged;
    if (gradients) {
        judged.push_back({&dq_device, "dq", &kda::Gradients::dq, params.type});
        judged.push_back({&dk_device, "dk", &kda::Gradients::dk, params.type});
        judged.push_back({&dv_device, "dv", &kda::Gradients::dv, params.type});
        judged.push_back({&dg_device, "dg", &kda::Gradients::dg, gate_type});
        judged.push_back({&dbeta_device, "dbeta", &kda::Gradients::dbeta, FTRAIN_DATA_TYPE_FP32});
        if (o.gate) {
            judged.push_back({&da_log_device, "da_log", &kda::Gradients::da_log, FTRAIN_DATA_TYPE_FP32});
            judged.push_back({&ddt_bias_device, "ddt_bias", &kda::Gradients::ddt_bias, FTRAIN_DATA_TYPE_FP32});
        }
    }
    if (dh0) { judged.push_back({&dh0_device, "dh0", &kda::Gradients::dh0, FTRAIN_DATA_TYPE_FP32}); }
    for (const kda::JudgedGradient& gradient : judged) {
        plan_case.outputs.push_back(gradient.tensor);
        plan_case.expected.push_back(
            {gradient.tensor, {}, gradient.what, kda::referenceBudget(gradient.type), against_generic});
    }
    plan_case.prepare = [&](PlanCase<PlanApi::Args>& self, std::uint32_t index) {
        const std::uint32_t twin = index < forward_count ? index : 0;
        SCOPED_TRACE("over the forward's Primitive " + std::to_string(twin));
        for (const DeviceTensor* output : forward_outputs) { output->blank(); }
        for (const DeviceTensor* input : forward_inputs) { input->upload(); }
        forward_workspace.blank();
        ASSERT_EQ(forward_api::PlanApi::execute(
                      forward_plan, twin, forward_workspace.get(), forward_workspace.bytes(), nullptr),
                  FTRAIN_STATUS_SUCCESS)
            << ftrainGetLastMessage();
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_EQ(forward_workspace.broken(), Workspace::npos) << "the forward wrote past its workspace";
        // The saved tensors, as this forward wrote them, become the backward's inputs.
        aqk_device.setHost(aqk_device.download());
        akk_device.setHost(akk_device.download());
        if (o.l2norm) {
            qrst_device.setHost(qrst_device.download());
            krst_device.setHost(krst_device.download());
        }
        if (o.save_qkn) {
            qn_device.setHost(qn_device.download());
            kn_device.setHost(kn_device.download());
        }
        if (o.save_h) { h_device.setHost(h_device.download()); }
        if (o.keep_state) { state_device.setHost(state_device.download()); }
        if (index != 0) { return; }
        // The reference of the generic pair: over the drawn q and k, or over the saved qn and kn's exact
        // bytes when the backward reads them, whose one-ulp difference from any own rounding the l2 adjoint
        // amplifies past a budget.
        kda::Gradients ref;
        if (params.from_qn) {
            in.qn_bytes = qn_device.host();
            in.kn_bytes = kn_device.host();
            ref         = kda::backward(s, in, o, true, params.dh0);
        } else {
            ref = kda::backward(s, in, o, false, params.dh0);
        }
        for (std::size_t i = 0; i < judged.size(); ++i) {
            self.expected[i].reference = kda::referenceOf(ref, judged[i]);
        }
    };
    checkPlan<PlanApi>(plan_case);
    EXPECT_EQ(forward_api::PlanApi::destroy(forward_plan), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
}

INSTANTIATE_TEST_SUITE_P(Cases, KdaBackwardTest, testing::ValuesIn(kCases),
                         [](const testing::TestParamInfo<KdaBackwardTest::ParamType>& info) {
                             return info.param.name;
                         });

TEST(KdaBackwardUnalignedTest, ScalarPortsAndWorkspaceMatchReference) {
    const kda::Shape s{
        128, 2, 128, 128, {0, 64, 128}
    };
    const kda::Options o{true, true, false, false};
    const kda::Inputs in     = kda::draw(s, FTRAIN_DATA_TYPE_BF16, o, false, 102);
    const kda::Gradients ref = kda::backward(s, in, o, false, true);

    DeviceTensor q({s.t, s.h, s.k}, FTRAIN_DATA_TYPE_BF16), k({s.t, s.h, s.k}, FTRAIN_DATA_TYPE_BF16),
        v({s.t, s.h, s.v}, FTRAIN_DATA_TYPE_BF16), g({s.t, s.h, s.k}, FTRAIN_DATA_TYPE_BF16),
        dt_bias({s.h, s.k}, FTRAIN_DATA_TYPE_FP32), dout({s.t, s.h, s.v}, FTRAIN_DATA_TYPE_BF16),
        out({s.t, s.h, s.v}, FTRAIN_DATA_TYPE_BF16), aqk({s.t, s.h, 64}, FTRAIN_DATA_TYPE_BF16),
        akk({s.t, s.h, 64}, FTRAIN_DATA_TYPE_BF16), dq({s.t, s.h, s.k}, FTRAIN_DATA_TYPE_BF16),
        dk({s.t, s.h, s.k}, FTRAIN_DATA_TYPE_BF16), dv({s.t, s.h, s.v}, FTRAIN_DATA_TYPE_BF16),
        dg({s.t, s.h, s.k}, FTRAIN_DATA_TYPE_BF16), ddt_bias({s.h, s.k}, FTRAIN_DATA_TYPE_FP32),
        dh0({static_cast<std::uint32_t>(kda::seqs(s)), s.h, s.k, s.v}, FTRAIN_DATA_TYPE_FP32);
    q.setHost(in.q);
    k.setHost(in.k);
    v.setHost(in.v);
    g.setHost(in.g);
    dt_bias.setHost(in.dt_bias);
    dout.setHost(in.dout);

    kda::ShiftedTensor beta({s.t, s.h}, FTRAIN_DATA_TYPE_FP32, 8), a_log({s.h}, FTRAIN_DATA_TYPE_FP32, 8),
        cu({static_cast<std::uint32_t>(s.cu.size())}, FTRAIN_DATA_TYPE_INT32, 4),
        qrst({s.t, s.h}, FTRAIN_DATA_TYPE_FP32, 4), krst({s.t, s.h}, FTRAIN_DATA_TYPE_FP32, 12),
        dbeta({s.t, s.h}, FTRAIN_DATA_TYPE_FP32, 8), da_log({s.h}, FTRAIN_DATA_TYPE_FP32, 8);
    beta.setHost(in.beta);
    a_log.setHost(in.a_log);
    cu.setHost(toBytes(s.cu));

    const FTrainTensor q_v = q.view(), k_v = k.view(), a_log_v = a_log.view(), dt_bias_v = dt_bias.view(),
                       cu_v = cu.view(), qrst_v = qrst.view(), krst_v = krst.view(), da_log_v = da_log.view(),
                       ddt_bias_v = ddt_bias.view(), dh0_v = dh0.view();
    ASSERT_NE(reinterpret_cast<std::uintptr_t>(a_log_v.memory) % 16, 0u);
    ASSERT_NE(reinterpret_cast<std::uintptr_t>(da_log_v.memory) % 16, 0u);
    ASSERT_NE(reinterpret_cast<std::uintptr_t>(dbeta.view().memory) % 16, 0u);

    forward_api::PlanApi::Args fwd_args{};
    fwd_args.q          = q_v;
    fwd_args.k          = k_v;
    fwd_args.v          = v.view();
    fwd_args.g          = g.view();
    fwd_args.beta       = beta.view();
    fwd_args.a_log      = &a_log_v;
    fwd_args.dt_bias    = &dt_bias_v;
    fwd_args.cu_seqlens = &cu_v;
    fwd_args.o          = out.view();
    fwd_args.q_rstd     = &qrst_v;
    fwd_args.k_rstd     = &krst_v;
    fwd_args.aqk        = aqk.view();
    fwd_args.akk        = akk.view();
    fwd_args.attributes = FTrainKDAAttributes{0.125F, -1.0F, 1, 1, 0};

    forward_api::PlanApi::Plan fwd_plan = nullptr;
    ASSERT_EQ(forward_api::PlanApi::create(&fwd_plan, &fwd_args), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
    std::uint32_t fwd_count = 0;
    ASSERT_EQ(forward_api::PlanApi::count(fwd_plan, &fwd_count), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
    std::uint64_t fwd_ws_bytes = 0;
    for (std::uint32_t i = 0; i < fwd_count; ++i) {
        std::uint64_t b = 0;
        ASSERT_EQ(forward_api::PlanApi::workspace(fwd_plan, i, &b), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
        fwd_ws_bytes = std::max(fwd_ws_bytes, b);
    }
    const Workspace fwd_ws(fwd_ws_bytes);

    PlanApi::Args bwd_args{};
    bwd_args.grad_output = dout.view();
    bwd_args.q           = &q_v;
    bwd_args.k           = &k_v;
    bwd_args.v           = v.view();
    bwd_args.g           = g.view();
    bwd_args.beta        = beta.view();
    bwd_args.a_log       = &a_log_v;
    bwd_args.dt_bias     = &dt_bias_v;
    bwd_args.cu_seqlens  = &cu_v;
    bwd_args.q_rstd      = &qrst_v;
    bwd_args.k_rstd      = &krst_v;
    bwd_args.aqk         = aqk.view();
    bwd_args.akk         = akk.view();
    bwd_args.dq          = dq.view();
    bwd_args.dk          = dk.view();
    bwd_args.dv          = dv.view();
    bwd_args.dg          = dg.view();
    bwd_args.dbeta       = dbeta.view();
    bwd_args.da_log      = &da_log_v;
    bwd_args.ddt_bias    = &ddt_bias_v;
    bwd_args.dh0         = &dh0_v;
    bwd_args.attributes  = FTrainKDAAttributes{0.125F, -1.0F, 1, 1, 0};

    kda::checkUnalignedPlan<PlanApi>(
        bwd_args,
        [&](std::uint32_t index) {
            for (DeviceTensor* d : {&out, &aqk, &akk}
                ) { d->blank(); }
            qrst.blank();
            krst.blank();
            for (DeviceTensor* d : {&q, &k, &v, &g, &dt_bias}
                ) { d->upload(); }
            beta.upload();
            a_log.upload();
            cu.upload();
            fwd_ws.blank();
            ASSERT_EQ(forward_api::PlanApi::execute(
                          fwd_plan, index < fwd_count ? index : 0, fwd_ws.get(), fwd_ws.bytes(), nullptr),
                      FTRAIN_STATUS_SUCCESS)
                << ftrainGetLastMessage();
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    },
        [&] {
            for (DeviceTensor* d : {&dq, &dk, &dv, &dg, &ddt_bias, &dh0}) { d->blank(); }
            dbeta.blank();
            da_log.blank();
            dout.upload();
        },
        {
            {"dq",
             FTRAIN_DATA_TYPE_BF16,
             kda::encodeReference(ref.dq, FTRAIN_DATA_TYPE_BF16),
             [&] { return dq.download(); }},
            {"dk",
             FTRAIN_DATA_TYPE_BF16,
             kda::encodeReference(ref.dk, FTRAIN_DATA_TYPE_BF16),
             [&] { return dk.download(); }},
            {"dv",
             FTRAIN_DATA_TYPE_BF16,
             kda::encodeReference(ref.dv, FTRAIN_DATA_TYPE_BF16),
             [&] { return dv.download(); }},
            {"dg",
             FTRAIN_DATA_TYPE_BF16,
             kda::encodeReference(ref.dg, FTRAIN_DATA_TYPE_BF16),
             [&] { return dg.download(); }},
            {"dbeta",
             FTRAIN_DATA_TYPE_FP32,
             kda::encodeReference(ref.dbeta, FTRAIN_DATA_TYPE_FP32),
             [&] { return dbeta.download(); }},
            {"da_log",
             FTRAIN_DATA_TYPE_FP32,
             kda::encodeReference(ref.da_log, FTRAIN_DATA_TYPE_FP32),
             [&] { return da_log.download(); }},
            {"ddt_bias",
             FTRAIN_DATA_TYPE_FP32,
             kda::encodeReference(ref.ddt_bias, FTRAIN_DATA_TYPE_FP32),
             [&] { return ddt_bias.download(); }},
            {"dh0",
             FTRAIN_DATA_TYPE_FP32,
             kda::encodeReference(ref.dh0, FTRAIN_DATA_TYPE_FP32),
             [&] { return dh0.download(); }},
        });
    EXPECT_EQ(forward_api::PlanApi::destroy(fwd_plan), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
}

}  // namespace
