// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The KDA forward's Primitives against the reference: the whole call and the single-call
// context-parallel phases 1, 4 and 6, every judged output of every case.

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <flash_train/plan/kda.h>

#include "../support/plan_check.hpp"
#include "kda_reference.hpp"

namespace {

using namespace ftrain_test;

FTRAIN_TEST_PLAN_API(KDAKdaForward);

// One case: the shape, the dtype, the switches and the draw's own stream.
struct Case final {
    const char* name;
    kda::Shape shape;
    FTrainDataType type;
    kda::Options options;
    std::uint32_t seed;
};

const std::vector<std::int32_t> kCu{0, 65, 65, 128};
const std::vector<std::int32_t> kShort{0, 1, 2, 66, 66, 130};

const std::vector<Case> kCases = {
    {"Bf16T7K16V24Final",                {7, 1, 16, 24, {}},      FTRAIN_DATA_TYPE_BF16, {false, true, false, true},                         1 },
    {"Fp32T7H2K16V24GateH0Final",        {7, 2, 16, 24, {}},      FTRAIN_DATA_TYPE_FP32, {true, true, true, true},                           2 },
    {"Bf16T70K128V128",                  {70, 1, 128, 128, {}},   FTRAIN_DATA_TYPE_BF16, {false, true, false, false},                        3 },
    {"Bf16T128H2K128V128GateH0Final",    {128, 2, 128, 128, {}},  FTRAIN_DATA_TYPE_BF16, {true, true, true, true},                           4 },
    {"Bf16Seqs65_0_63Final",             {128, 1, 128, 128, kCu}, FTRAIN_DATA_TYPE_BF16, {false, true, false, true},                         5 },
    {"Bf16T128NoL2norm",                 {128, 1, 128, 128, {}},  FTRAIN_DATA_TYPE_BF16, {false, false, false, false},                       6 },
    {"Bf16T64NoL2normGate",              {64, 1, 128, 128, {}},   FTRAIN_DATA_TYPE_BF16, {true, false, false, false},                        7 },
    {"Fp32T130K128V128",                 {130, 1, 128, 128, {}},  FTRAIN_DATA_TYPE_FP32, {false, true, false, true},                         8 },
    {"Bf16T128SavedQnKnH",
     {128, 1, 128, 128, {}},
     FTRAIN_DATA_TYPE_BF16,                                                              {false, true, false, false, true, true, false},
     9                                                                                                                                         },
    {"Bf16T128SavedQnKnState",
     {128, 1, 128, 128, {}},
     FTRAIN_DATA_TYPE_BF16,                                                              {false, true, false, false, true, false, true},
     10                                                                                                                                        },
    {"Fp16T5K32V48GateH0Final",          {5, 1, 32, 48, {}},      FTRAIN_DATA_TYPE_FP16, {true, true, true, true},                           11},
    {"Bf16T64Phase1",
     {64, 1, 128, 128, {}},
     FTRAIN_DATA_TYPE_BF16,                                                              {false, true, false, true, false, false, false, 1},
     12                                                                                                                                        },
    {"Bf16T64Phase4",
     {64, 1, 128, 128, {}},
     FTRAIN_DATA_TYPE_BF16,                                                              {false, true, false, false, true, false, false, 4},
     13                                                                                                                                        },
    {"Bf16T64Phase6FromI",
     {64, 1, 128, 128, {}},
     FTRAIN_DATA_TYPE_BF16,                                                              {false, true, true, true, false, false, false, 6},
     14                                                                                                                                        },
    {"Bf16T70K64V64Phase6FromI",
     {70, 1, 64, 64, {}},
     FTRAIN_DATA_TYPE_BF16,                                                              {false, true, true, true, false, false, false, 6},
     15                                                                                                                                        },
    {"Bf16T65H2K128V128GateFinalSavedH",
     {65, 2, 128, 128, {}},
     FTRAIN_DATA_TYPE_BF16,                                                              {true, true, false, true, true, true, false, 0},
     16                                                                                                                                        },
    {"Bf16SeqsShortFinalSavedQnKnH",
     {130, 2, 128, 128, kShort},
     FTRAIN_DATA_TYPE_BF16,                                                              {false, true, false, true, true, true, false, 0},
     17                                                                                                                                        },
};

class KdaForwardTest : public testing::TestWithParam<Case> {};

TEST_P(KdaForwardTest, MatchesReference) {
    const Case& params              = GetParam();
    const kda::Shape& s             = params.shape;
    const kda::Options& o           = params.options;
    const int n                     = kda::seqs(s);
    const int has_cu                = s.cu.empty() ? 0 : 1;
    const bool write_o              = o.cp_phase == 0 || o.cp_phase == 3;
    const bool want_final           = o.with_final && o.cp_phase != 4;
    const FTrainDataType gate_type  = o.gate ? FTRAIN_DATA_TYPE_BF16 : FTRAIN_DATA_TYPE_FP32;
    const Tolerance against_generic = kda::againstGeneric();

    kda::Inputs in = kda::draw(s, params.type, o, false, params.seed);
    // The phases that carry the transition matrix start it from the identity.
    if (o.with_h0 && (o.cp_phase == 2 || o.cp_phase == 6)) { kda::identityH0(in, s); }
    const kda::Forward ref = kda::forward(s, in, o);

    // The call's inputs.
    DeviceTensor q_device({s.t, s.h, s.k}, params.type);
    DeviceTensor k_device({s.t, s.h, s.k}, params.type);
    DeviceTensor v_device({s.t, s.h, s.v}, params.type);
    DeviceTensor g_device({s.t, s.h, s.k}, gate_type);
    DeviceTensor beta_device({s.t, s.h}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor a_log_device({s.h}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor dt_bias_device({s.h, s.k}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor h0_device({static_cast<std::uint32_t>(n), s.h, s.k, s.v}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor cu_device({static_cast<std::uint32_t>(s.cu.size())}, FTRAIN_DATA_TYPE_INT32);
    q_device.setHost(in.q);
    k_device.setHost(in.k);
    v_device.setHost(in.v);
    g_device.setHost(in.g);
    beta_device.setHost(in.beta);
    if (o.gate) {
        a_log_device.setHost(in.a_log);
        dt_bias_device.setHost(in.dt_bias);
    }
    if (o.with_h0) { h0_device.setHost(in.h0); }
    if (has_cu != 0) { cu_device.setHost(toBytes(s.cu)); }

    // The call's outputs: o even where the phase stages its hand-off there instead of the result.
    DeviceTensor o_device({s.t, s.h, s.v}, params.type);
    DeviceTensor aqk_device({s.t, s.h, 64}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor akk_device({s.t, s.h, 64}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor final_device({static_cast<std::uint32_t>(n) * (o.cp_phase == 6 ? 2U : 1U), s.h, s.k, s.v},
                              FTRAIN_DATA_TYPE_FP32);
    DeviceTensor qrst_device({s.t, s.h}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor krst_device({s.t, s.h}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor qn_device({s.t, s.h, s.k}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor kn_device({s.t, s.h, s.k}, FTRAIN_DATA_TYPE_BF16);
    DeviceTensor h_device({static_cast<std::uint32_t>(ftrainKdaSavedHElements(s.t, s.h, n, has_cu))},
                          FTRAIN_DATA_TYPE_BF16);
    DeviceTensor state_device({static_cast<std::uint32_t>(ftrainKdaStateElements(s.t, s.h, n, has_cu))},
                              FTRAIN_DATA_TYPE_BF16);

    // The optional ports' views, at addresses that outlive the Plan.
    const FTrainTensor a_log_view   = a_log_device.view();
    const FTrainTensor dt_bias_view = dt_bias_device.view();
    const FTrainTensor cu_view      = cu_device.view();
    const FTrainTensor h0_view      = h0_device.view();
    const FTrainTensor qrst_view    = qrst_device.view();
    const FTrainTensor krst_view    = krst_device.view();
    const FTrainTensor qn_view      = qn_device.view();
    const FTrainTensor kn_view      = kn_device.view();
    const FTrainTensor h_view       = h_device.view();
    const FTrainTensor state_view   = state_device.view();
    const FTrainTensor final_view   = final_device.view();

    PlanCase<PlanApi::Args> plan_case;
    plan_case.title  = params.name;
    plan_case.inputs = {&q_device, &k_device, &v_device, &g_device, &beta_device};
    if (o.gate) {
        plan_case.inputs.push_back(&a_log_device);
        plan_case.inputs.push_back(&dt_bias_device);
    }
    if (o.with_h0) { plan_case.inputs.push_back(&h0_device); }
    if (has_cu != 0) { plan_case.inputs.push_back(&cu_device); }
    plan_case.outputs = {&o_device, &aqk_device, &akk_device};
    if (want_final) { plan_case.outputs.push_back(&final_device); }
    if (o.l2norm) {
        plan_case.outputs.push_back(&qrst_device);
        plan_case.outputs.push_back(&krst_device);
    }
    if (o.save_qkn) {
        plan_case.outputs.push_back(&qn_device);
        plan_case.outputs.push_back(&kn_device);
    }
    if (o.save_h) { plan_case.outputs.push_back(&h_device); }
    if (o.keep_state) { plan_case.outputs.push_back(&state_device); }
    plan_case.args = [&] {
        PlanApi::Args args{};
        args.q             = q_device.view();
        args.k             = k_device.view();
        args.v             = v_device.view();
        args.g             = g_device.view();
        args.beta          = beta_device.view();
        args.a_log         = o.gate ? &a_log_view : nullptr;
        args.dt_bias       = o.gate ? &dt_bias_view : nullptr;
        args.cu_seqlens    = has_cu != 0 ? &cu_view : nullptr;
        args.o             = o_device.view();
        args.q_rstd        = o.l2norm ? &qrst_view : nullptr;
        args.k_rstd        = o.l2norm ? &krst_view : nullptr;
        args.aqk           = aqk_device.view();
        args.akk           = akk_device.view();
        args.qn            = o.save_qkn ? &qn_view : nullptr;
        args.kn            = o.save_qkn ? &kn_view : nullptr;
        args.h             = o.save_h ? &h_view : nullptr;
        args.state         = o.keep_state ? &state_view : nullptr;
        args.initial_state = o.with_h0 ? &h0_view : nullptr;
        args.final_state   = want_final ? &final_view : nullptr;
        args.attributes =
            FTrainKDAAttributes{0.125F, o.gate ? -1.0F : 0.0F, o.gate ? 1 : 0, o.l2norm ? 1 : 0, o.cp_phase};
        return args;
    };

    // Every output the phase produces, the generic Primitive against the reference and every other one
    // against the generic one's bytes.
    if (write_o) {
        plan_case.expected.push_back({&o_device,
                                      kda::encodeReference(ref.out, params.type),
                                      "o",
                                      kda::referenceBudget(params.type),
                                      against_generic});
    }
    if (want_final) {
        // The final state of phase 6 holds [S_loc; M]: one reference over the two.
        std::vector<double> finals = ref.final;
        if (o.cp_phase == 6) { finals.insert(finals.end(), ref.matrix.begin(), ref.matrix.end()); }
        plan_case.expected.push_back({&final_device,
                                      kda::encodeReference(finals, FTRAIN_DATA_TYPE_FP32),
                                      "final",
                                      kda::referenceBudget(FTRAIN_DATA_TYPE_FP32),
                                      against_generic});
    }
    if (o.l2norm) {
        plan_case.expected.push_back({&qrst_device,
                                      kda::encodeReference(ref.qrst, FTRAIN_DATA_TYPE_FP32),
                                      "q_rstd",
                                      kda::referenceBudget(FTRAIN_DATA_TYPE_FP32),
                                      against_generic});
        plan_case.expected.push_back({&krst_device,
                                      kda::encodeReference(ref.krst, FTRAIN_DATA_TYPE_FP32),
                                      "k_rstd",
                                      kda::referenceBudget(FTRAIN_DATA_TYPE_FP32),
                                      against_generic});
    }
    plan_case.expected.push_back({&aqk_device,
                                  kda::encodeReference(ref.aqk, FTRAIN_DATA_TYPE_BF16),
                                  "aqk",
                                  kda::referenceBudget(FTRAIN_DATA_TYPE_BF16),
                                  against_generic});
    plan_case.expected.push_back({&akk_device,
                                  kda::encodeReference(ref.akk, FTRAIN_DATA_TYPE_BF16),
                                  "akk",
                                  kda::referenceBudget(FTRAIN_DATA_TYPE_BF16),
                                  against_generic});
    if (o.save_qkn) {
        plan_case.expected.push_back({&qn_device,
                                      kda::encodeReference(ref.qn, FTRAIN_DATA_TYPE_BF16),
                                      "qn",
                                      kda::referenceBudget(FTRAIN_DATA_TYPE_BF16),
                                      against_generic});
        plan_case.expected.push_back({&kn_device,
                                      kda::encodeReference(ref.kn, FTRAIN_DATA_TYPE_BF16),
                                      "kn",
                                      kda::referenceBudget(FTRAIN_DATA_TYPE_BF16),
                                      against_generic});
    }
    if (o.save_h) {
        plan_case.expected.push_back({&h_device,
                                      kda::hReference(s, ref.h),
                                      "h",
                                      kda::referenceBudget(FTRAIN_DATA_TYPE_BF16),
                                      against_generic,
                                      true});
    }
    if (o.keep_state) {
        plan_case.expected.push_back({&state_device,
                                      kda::stateReference(s, ref.state),
                                      "state",
                                      kda::referenceBudget(FTRAIN_DATA_TYPE_BF16),
                                      against_generic,
                                      true});
    }
    checkPlan<PlanApi>(plan_case);
}

INSTANTIATE_TEST_SUITE_P(Cases, KdaForwardTest, testing::ValuesIn(kCases),
                         [](const testing::TestParamInfo<KdaForwardTest::ParamType>& info) { return info.param.name; });

TEST(KdaForwardUnalignedTest, ScalarPortsAndWorkspaceMatchReference) {
    const kda::Shape s{
        128, 2, 128, 128, {0, 64, 128}
    };
    const kda::Options o{true, true, false, true};
    const kda::Inputs in   = kda::draw(s, FTRAIN_DATA_TYPE_BF16, o, false, 101);
    const kda::Forward ref = kda::forward(s, in, o);

    DeviceTensor q({s.t, s.h, s.k}, FTRAIN_DATA_TYPE_BF16), k({s.t, s.h, s.k}, FTRAIN_DATA_TYPE_BF16),
        v({s.t, s.h, s.v}, FTRAIN_DATA_TYPE_BF16), g({s.t, s.h, s.k}, FTRAIN_DATA_TYPE_BF16),
        dt_bias({s.h, s.k}, FTRAIN_DATA_TYPE_FP32), out({s.t, s.h, s.v}, FTRAIN_DATA_TYPE_BF16),
        aqk({s.t, s.h, 64}, FTRAIN_DATA_TYPE_BF16), akk({s.t, s.h, 64}, FTRAIN_DATA_TYPE_BF16),
        fin({static_cast<std::uint32_t>(kda::seqs(s)), s.h, s.k, s.v}, FTRAIN_DATA_TYPE_FP32);
    q.setHost(in.q);
    k.setHost(in.k);
    v.setHost(in.v);
    g.setHost(in.g);
    dt_bias.setHost(in.dt_bias);

    kda::ShiftedTensor beta({s.t, s.h}, FTRAIN_DATA_TYPE_FP32, 8), a_log({s.h}, FTRAIN_DATA_TYPE_FP32, 8),
        cu({static_cast<std::uint32_t>(s.cu.size())}, FTRAIN_DATA_TYPE_INT32, 4),
        qrst({s.t, s.h}, FTRAIN_DATA_TYPE_FP32, 4), krst({s.t, s.h}, FTRAIN_DATA_TYPE_FP32, 12);
    beta.setHost(in.beta);
    a_log.setHost(in.a_log);
    cu.setHost(toBytes(s.cu));

    const FTrainTensor a_log_v = a_log.view(), dt_bias_v = dt_bias.view(), cu_v = cu.view(), qrst_v = qrst.view(),
                       krst_v = krst.view(), fin_v = fin.view();
    ASSERT_NE(reinterpret_cast<std::uintptr_t>(a_log_v.memory) % 16, 0u);
    ASSERT_NE(reinterpret_cast<std::uintptr_t>(beta.view().memory) % 16, 0u);
    ASSERT_NE(reinterpret_cast<std::uintptr_t>(cu_v.memory) % 16, 0u);

    PlanApi::Args args{};
    args.q           = q.view();
    args.k           = k.view();
    args.v           = v.view();
    args.g           = g.view();
    args.beta        = beta.view();
    args.a_log       = &a_log_v;
    args.dt_bias     = &dt_bias_v;
    args.cu_seqlens  = &cu_v;
    args.o           = out.view();
    args.q_rstd      = &qrst_v;
    args.k_rstd      = &krst_v;
    args.aqk         = aqk.view();
    args.akk         = akk.view();
    args.final_state = &fin_v;
    args.attributes  = FTrainKDAAttributes{0.125F, -1.0F, 1, 1, 0};

    kda::checkUnalignedPlan<PlanApi>(args,
                                     {
    },
                                     [&] {
                                         for (DeviceTensor* d : {&out, &aqk, &akk, &fin}) { d->blank(); }
                                         qrst.blank();
                                         krst.blank();
                                         for (DeviceTensor* d : {&q, &k, &v, &g, &dt_bias}) { d->upload(); }
                                         beta.upload();
                                         a_log.upload();
                                         cu.upload();
                                     },
                                     {
                                         {"o",
                                          FTRAIN_DATA_TYPE_BF16,
                                          kda::encodeReference(ref.out, FTRAIN_DATA_TYPE_BF16),
                                          [&] { return out.download(); }},
                                         {"final",
                                          FTRAIN_DATA_TYPE_FP32,
                                          kda::encodeReference(ref.final, FTRAIN_DATA_TYPE_FP32),
                                          [&] { return fin.download(); }},
                                         {"q_rstd",
                                          FTRAIN_DATA_TYPE_FP32,
                                          kda::encodeReference(ref.qrst, FTRAIN_DATA_TYPE_FP32),
                                          [&] { return qrst.download(); }},
                                         {"k_rstd",
                                          FTRAIN_DATA_TYPE_FP32,
                                          kda::encodeReference(ref.krst, FTRAIN_DATA_TYPE_FP32),
                                          [&] { return krst.download(); }},
                                         {"aqk",
                                          FTRAIN_DATA_TYPE_BF16,
                                          kda::encodeReference(ref.aqk, FTRAIN_DATA_TYPE_BF16),
                                          [&] { return aqk.download(); }},
                                         {"akk",
                                          FTRAIN_DATA_TYPE_BF16,
                                          kda::encodeReference(ref.akk, FTRAIN_DATA_TYPE_BF16),
                                          [&] { return akk.download(); }},
                                     });
}

}  // namespace
