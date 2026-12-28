// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The context-parallel phases that reuse a preprocessing. Phase 3 of each call reads what its phase 1 left
// in the workspace and in the output buffers, and phase 2 of the forward reads the same on its way to the
// transition matrix: run on what an earlier phase left, each must give what the whole call gives from
// scratch, the generic Primitive against the reference and every other one against the generic.

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <flash_train/plan/kda.h>

#include "kda_reference.hpp"
#include "../support/plan_check.hpp"

namespace {

using namespace ftrain_test;

namespace forward_api {
FTRAIN_TEST_PLAN_API(KDAKdaForward);
}
FTRAIN_TEST_PLAN_API(KDAKdaBackward);

// One call in one phase: its Plan with every Primitive's name and workspace.
template<typename Api>
class Phase final {
  public:
    static constexpr std::uint32_t kNone = static_cast<std::uint32_t>(-1);

    explicit Phase(const typename Api::Args& args) {
        EXPECT_EQ(Api::create(&plan_, &args), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
        std::uint32_t count = 0;
        EXPECT_EQ(Api::count(plan_, &count), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
        EXPECT_GT(count, 0u);
        for (std::uint32_t index = 0; index < count; ++index) {
            const char* name    = nullptr;
            std::uint64_t bytes = 0;
            EXPECT_EQ(Api::name(plan_, index, &name), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
            EXPECT_EQ(Api::workspace(plan_, index, &bytes), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
            names_.emplace_back(name);
            bytes_.push_back(bytes);
        }
    }
    Phase(const Phase&)            = delete;
    Phase& operator=(const Phase&) = delete;
    ~Phase() { static_cast<void>(Api::destroy(plan_)); }

    std::uint32_t count() const { return static_cast<std::uint32_t>(names_.size()); }
    const std::string& name(std::uint32_t index) const { return names_[index]; }
    std::uint64_t bytes(std::uint32_t index) const { return bytes_[index]; }

    // The Primitive of the name, kNone when the phase has it not.
    std::uint32_t indexOf(const std::string& name) const {
        const auto found = std::find(names_.begin(), names_.end(), name);
        return found == names_.end() ? kNone : static_cast<std::uint32_t>(found - names_.begin());
    }

    // Runs a Primitive on the workspace as it is: the caller uploads, blanks and synchronizes.
    void run(std::uint32_t index, const Workspace& workspace) const {
        ASSERT_EQ(Api::execute(plan_, index, workspace.get(), workspace.bytes(), nullptr), FTRAIN_STATUS_SUCCESS)
            << ftrainGetLastMessage() << " (" << names_[index] << ")";
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_EQ(workspace.broken(), Workspace::npos) << names_[index] << " wrote past its workspace";
    }

  private:
    typename Api::Plan plan_ = nullptr;
    std::vector<std::string> names_;
    std::vector<std::uint64_t> bytes_;
};

// The inputs a forward and its backward share, with the views of the pointer members.
struct Inputs final {
    kda::Shape s;
    kda::Inputs host;
    DeviceTensor q, k, v, g, beta, a_log, dt_bias, cu, dout;
    const FTrainTensor a_log_view, dt_bias_view, cu_view, q_view, k_view;
    int has_cu;

    Inputs(const kda::Shape& shape, FTrainDataType type, const kda::Options& options, std::uint32_t seed)
        : s(shape), host(kda::draw(shape, type, options, false, seed)), q({s.t, s.h, s.k}, type),
          k({s.t, s.h, s.k}, type), v({s.t, s.h, s.v}, type), g({s.t, s.h, s.k}, FTRAIN_DATA_TYPE_BF16),
          beta({s.t, s.h}, FTRAIN_DATA_TYPE_FP32), a_log({s.h}, FTRAIN_DATA_TYPE_FP32),
          dt_bias({s.h, s.k}, FTRAIN_DATA_TYPE_FP32),
          cu({static_cast<std::uint32_t>(s.cu.empty() ? 0 : s.cu.size())}, FTRAIN_DATA_TYPE_INT32),
          dout({s.t, s.h, s.v}, type), a_log_view(a_log.view()), dt_bias_view(dt_bias.view()), cu_view(cu.view()),
          q_view(q.view()), k_view(k.view()), has_cu(s.cu.empty() ? 0 : 1) {
        q.setHost(host.q);
        k.setHost(host.k);
        v.setHost(host.v);
        g.setHost(host.g);
        beta.setHost(host.beta);
        a_log.setHost(host.a_log);
        dt_bias.setHost(host.dt_bias);
        dout.setHost(host.dout);
        if (has_cu != 0) { cu.setHost(toBytes(s.cu)); }
    }

    // The inputs the forward reads: everything but dout.
    std::vector<DeviceTensor*> forward() {
        std::vector<DeviceTensor*> inputs{&q, &k, &v, &g, &beta, &a_log, &dt_bias};
        if (has_cu != 0) { inputs.push_back(&cu); }
        return inputs;
    }
    std::vector<DeviceTensor*> backward() {
        std::vector<DeviceTensor*> inputs{&dout, &q, &k, &v, &g, &beta, &a_log, &dt_bias};
        if (has_cu != 0) { inputs.push_back(&cu); }
        return inputs;
    }
};

// One set of the forward's outputs: the final state, o, which phase 1 fills with its hand-off instead of
// the result, and the preprocessing's chunk scores and l2 factors, which the later phases read.
struct ForwardOutputs final {
    DeviceTensor o, final_state, aqk, akk, qrst, krst;
    const FTrainTensor qrst_view, krst_view, final_view;

    ForwardOutputs(const kda::Shape& s, FTrainDataType type, std::uint32_t n)
        : o({s.t, s.h, s.v}, type), final_state({n, s.h, s.k, s.v}, FTRAIN_DATA_TYPE_FP32),
          aqk({s.t, s.h, 64}, FTRAIN_DATA_TYPE_BF16), akk({s.t, s.h, 64}, FTRAIN_DATA_TYPE_BF16),
          qrst({s.t, s.h}, FTRAIN_DATA_TYPE_FP32), krst({s.t, s.h}, FTRAIN_DATA_TYPE_FP32), qrst_view(qrst.view()),
          krst_view(krst.view()), final_view(final_state.view()) {}

    std::vector<DeviceTensor*> all() { return {&o, &final_state, &aqk, &akk, &qrst, &krst}; }
};

forward_api::PlanApi::Args forwardArgs(const Inputs& in, int phase, ForwardOutputs& outputs) {
    forward_api::PlanApi::Args args{};
    args.q           = in.q.view();
    args.k           = in.k.view();
    args.v           = in.v.view();
    args.g           = in.g.view();
    args.beta        = in.beta.view();
    args.a_log       = &in.a_log_view;
    args.dt_bias     = &in.dt_bias_view;
    args.cu_seqlens  = in.has_cu != 0 ? &in.cu_view : nullptr;
    args.o           = outputs.o.view();
    args.q_rstd      = &outputs.qrst_view;
    args.k_rstd      = &outputs.krst_view;
    args.aqk         = outputs.aqk.view();
    args.akk         = outputs.akk.view();
    args.final_state = &outputs.final_view;
    args.attributes  = FTrainKDAAttributes{0.125F, -1.0F, 1, 1, phase};
    return args;
}

// One set of the backward's gradients: dq, dk and dg double as scratch, and dh0 is what phase 1 produces.
struct GradientOutputs final {
    DeviceTensor dq, dk, dv, dg, dbeta, da_log, ddt_bias, dh0;
    const FTrainTensor da_log_view, ddt_bias_view, dh0_view;

    GradientOutputs(const kda::Shape& s, FTrainDataType type, std::uint32_t n)
        : dq({s.t, s.h, s.k}, type), dk({s.t, s.h, s.k}, type), dv({s.t, s.h, s.v}, type),
          dg({s.t, s.h, s.k}, FTRAIN_DATA_TYPE_BF16), dbeta({s.t, s.h}, FTRAIN_DATA_TYPE_FP32),
          da_log({s.h}, FTRAIN_DATA_TYPE_FP32), ddt_bias({s.h, s.k}, FTRAIN_DATA_TYPE_FP32),
          dh0({n, s.h, s.k, s.v}, FTRAIN_DATA_TYPE_FP32), da_log_view(da_log.view()), ddt_bias_view(ddt_bias.view()),
          dh0_view(dh0.view()) {}

    std::vector<DeviceTensor*> all() { return {&dq, &dk, &dv, &dg, &dbeta, &da_log, &ddt_bias, &dh0}; }
};

PlanApi::Args backwardArgs(const Inputs& in, const ForwardOutputs& saved, int phase, GradientOutputs& grads) {
    PlanApi::Args args{};
    args.grad_output = in.dout.view();
    args.q           = &in.q_view;
    args.k           = &in.k_view;
    args.v           = in.v.view();
    args.g           = in.g.view();
    args.beta        = in.beta.view();
    args.a_log       = &in.a_log_view;
    args.dt_bias     = &in.dt_bias_view;
    args.cu_seqlens  = in.has_cu != 0 ? &in.cu_view : nullptr;
    args.q_rstd      = &saved.qrst_view;
    args.k_rstd      = &saved.krst_view;
    args.aqk         = saved.aqk.view();
    args.akk         = saved.akk.view();
    args.dq          = grads.dq.view();
    args.dk          = grads.dk.view();
    args.dv          = grads.dv.view();
    args.dg          = grads.dg.view();
    args.dbeta       = grads.dbeta.view();
    args.da_log      = &grads.da_log_view;
    args.ddt_bias    = &grads.ddt_bias_view;
    args.dh0         = &grads.dh0_view;
    args.attributes  = FTrainKDAAttributes{0.125F, -1.0F, 1, 1, phase};
    return args;
}

// Blanks every buffer and uploads every input: a run from scratch.
void fresh(const std::vector<DeviceTensor*>& outputs, const std::vector<DeviceTensor*>& inputs) {
    for (DeviceTensor* output : outputs) { output->blank(); }
    for (const DeviceTensor* input : inputs) { input->upload(); }
}

// One case: the gate and l2norm on, over the partial chunks and the sequences of the packed layout.
struct Case final {
    const char* name;
    kda::Shape shape;
    FTrainDataType type;
};

const Case kCases[] = {
    {"Bf16DenseT200",   {200, 2, 128, 128, {}},                   FTRAIN_DATA_TYPE_BF16},
    {"Bf16Seqs65_0_63", {128, 1, 128, 128, {0, 65, 65, 128}},     FTRAIN_DATA_TYPE_BF16},
    {"Bf16SeqsShort",   {130, 2, 64, 64, {0, 1, 2, 66, 66, 130}}, FTRAIN_DATA_TYPE_BF16},
    {"Fp32DenseT130",   {130, 1, 16, 24, {}},                     FTRAIN_DATA_TYPE_FP32},
};

class KdaCpPhaseTest : public testing::TestWithParam<Case> {};

TEST_P(KdaCpPhaseTest, ForwardPhasesReuseThePreprocessing) {
    const Case& c         = GetParam();
    const kda::Shape& s   = c.shape;
    const std::uint32_t n = static_cast<std::uint32_t>(kda::seqs(s));
    const kda::Options options{true, true, false, true, false, false, false, 0};
    kda::Options to_matrix = options;
    to_matrix.cp_phase     = 2;
    SCOPED_TRACE(c.name);

    Inputs in(s, c.type, options, 5);
    const kda::Forward ref  = kda::forward(s, in.host, options);
    const kda::Forward ref2 = kda::forward(s, in.host, to_matrix);

    ForwardOutputs whole_outputs(s, c.type, n);
    ForwardOutputs reused(s, c.type, n);
    const Phase<forward_api::PlanApi> whole(forwardArgs(in, 0, whole_outputs));
    const Phase<forward_api::PlanApi> first(forwardArgs(in, 1, reused));
    const Phase<forward_api::PlanApi> matrix(forwardArgs(in, 2, reused));
    const Phase<forward_api::PlanApi> third(forwardArgs(in, 3, reused));

    for (std::uint32_t index = 0; index < whole.count(); ++index) {
        SCOPED_TRACE(whole.name(index));
        // The generic Primitive by the reference's budget; every other one by G2's, against the whole
        // call's own output and the reference alike.
        const Tolerance fp32 = index == 0 ? kda::referenceBudget(FTRAIN_DATA_TYPE_FP32) : kda::againstGeneric();
        const Tolerance same = index == 0 ? kda::referenceBudget(c.type) : kda::againstGeneric();
        const std::uint32_t first_index  = first.indexOf(whole.name(index));
        const std::uint32_t matrix_index = matrix.indexOf(whole.name(index));
        const std::uint32_t third_index  = third.indexOf(whole.name(index));
        ASSERT_NE(first_index, Phase<forward_api::PlanApi>::kNone);
        ASSERT_NE(third_index, Phase<forward_api::PlanApi>::kNone);

        // The whole call from scratch: the measure of what the reused phases give.
        const Workspace whole_workspace(whole.bytes(index));
        fresh(whole_outputs.all(), in.forward());
        whole_workspace.blank();
        whole.run(index, whole_workspace);
        const Bytes whole_o     = whole_outputs.o.download();
        const Bytes whole_final = whole_outputs.final_state.download();

        // Phase 1, then phase 3 on the workspace and the buffers phase 1 left: nothing is uploaded, blanked
        // or reallocated in between.
        const Workspace reused_workspace(std::max(first.bytes(first_index), third.bytes(third_index)));
        fresh(reused.all(), in.forward());
        reused_workspace.blank();
        first.run(first_index, reused_workspace);
        compareBytes(reused.final_state.download(),
                     kda::encodeReference(ref.final, FTRAIN_DATA_TYPE_FP32),
                     FTRAIN_DATA_TYPE_FP32,
                     fp32,
                     "phase 1: the final state");
        third.run(third_index, reused_workspace);
        const std::string what = whole.name(index) + ": phase 3 on phase 1, ";
        compareBytes(
            reused.o.download(), kda::encodeReference(ref.out, c.type), c.type, same, what + "o against the reference");
        compareBytes(reused.o.download(), whole_o, c.type, same, what + "o against the whole call");
        compareBytes(reused.final_state.download(),
                     kda::encodeReference(ref.final, FTRAIN_DATA_TYPE_FP32),
                     FTRAIN_DATA_TYPE_FP32,
                     fp32,
                     what + "the final state against the reference");
        compareBytes(reused.final_state.download(),
                     whole_final,
                     FTRAIN_DATA_TYPE_FP32,
                     fp32,
                     what + "the final state against the whole call");

        // Phase 2 after a phase 1 of its own: the transition matrix, for the square state.
        if (s.k == s.v && matrix_index != Phase<forward_api::PlanApi>::kNone) {
            const Workspace matrix_workspace(std::max(first.bytes(first_index), matrix.bytes(matrix_index)));
            fresh(reused.all(), in.forward());
            matrix_workspace.blank();
            first.run(first_index, matrix_workspace);
            matrix.run(matrix_index, matrix_workspace);
            compareBytes(reused.final_state.download(),
                         kda::encodeReference(ref2.matrix, FTRAIN_DATA_TYPE_FP32),
                         FTRAIN_DATA_TYPE_FP32,
                         fp32,
                         whole.name(index) + ": phase 2 on phase 1, the transition matrix");
        }
    }
}

TEST_P(KdaCpPhaseTest, BackwardPhase3ReusesPhase1) {
    const Case& c         = GetParam();
    const kda::Shape& s   = c.shape;
    const std::uint32_t n = static_cast<std::uint32_t>(kda::seqs(s));
    const kda::Options options{true, true, false, false, false, false, false, 0};
    SCOPED_TRACE(c.name);

    Inputs in(s, c.type, options, 6);

    // The forward's saved tensors, as one generic forward wrote them: the chunk scores and the l2 factors.
    ForwardOutputs saved(s, c.type, n);
    {
        const Phase<forward_api::PlanApi> phase(forwardArgs(in, 0, saved));
        const Workspace workspace(phase.bytes(0));
        fresh(saved.all(), in.forward());
        workspace.blank();
        phase.run(0, workspace);
    }
    for (DeviceTensor* tensor : {&saved.aqk, &saved.akk, &saved.qrst, &saved.krst}) {
        tensor->setHost(tensor->download());
    }
    const kda::Gradients ref = kda::backward(s, in.host, options, false, true);
    const std::vector<Bytes> references{kda::encodeReference(ref.dq, c.type),
                                        kda::encodeReference(ref.dk, c.type),
                                        kda::encodeReference(ref.dv, c.type),
                                        kda::encodeReference(ref.dg, FTRAIN_DATA_TYPE_BF16),
                                        kda::encodeReference(ref.dbeta, FTRAIN_DATA_TYPE_FP32),
                                        kda::encodeReference(ref.da_log, FTRAIN_DATA_TYPE_FP32),
                                        kda::encodeReference(ref.ddt_bias, FTRAIN_DATA_TYPE_FP32),
                                        kda::encodeReference(ref.dh0, FTRAIN_DATA_TYPE_FP32)};
    const FTrainDataType types[]{c.type,
                                 c.type,
                                 c.type,
                                 FTRAIN_DATA_TYPE_BF16,
                                 FTRAIN_DATA_TYPE_FP32,
                                 FTRAIN_DATA_TYPE_FP32,
                                 FTRAIN_DATA_TYPE_FP32,
                                 FTRAIN_DATA_TYPE_FP32};
    const char* const names[]{"dq", "dk", "dv", "dg", "dbeta", "da_log", "ddt_bias", "dh0"};

    GradientOutputs whole_outputs(s, c.type, n);
    GradientOutputs reused(s, c.type, n);
    const Phase<PlanApi> whole(backwardArgs(in, saved, 0, whole_outputs));
    const Phase<PlanApi> first(backwardArgs(in, saved, 1, reused));
    const Phase<PlanApi> third(backwardArgs(in, saved, 3, reused));

    for (std::uint32_t index = 0; index < whole.count(); ++index) {
        SCOPED_TRACE(whole.name(index));
        const std::uint32_t first_index = first.indexOf(whole.name(index));
        const std::uint32_t third_index = third.indexOf(whole.name(index));
        ASSERT_NE(first_index, Phase<PlanApi>::kNone);
        ASSERT_NE(third_index, Phase<PlanApi>::kNone);

        // The whole call from scratch, then phase 1 and phase 3 on one workspace and one set of buffers.
        const Workspace whole_workspace(whole.bytes(index));
        fresh(whole_outputs.all(), in.backward());
        whole_workspace.blank();
        whole.run(index, whole_workspace);
        std::vector<Bytes> whole_bytes;
        for (DeviceTensor* tensor : whole_outputs.all()) { whole_bytes.push_back(tensor->download()); }

        const Workspace reused_workspace(std::max(first.bytes(first_index), third.bytes(third_index)));
        fresh(reused.all(), in.backward());
        reused_workspace.blank();
        first.run(first_index, reused_workspace);
        third.run(third_index, reused_workspace);
        std::vector<DeviceTensor*> buffers = reused.all();
        for (std::size_t output = 0; output < buffers.size(); ++output) {
            const Bytes actual     = buffers[output]->download();
            const std::string what = whole.name(index) + ": phase 3 on phase 1, " + names[output];
            // The generic Primitive by the reference's budget; every other one by G2's.
            const Tolerance budget = index == 0 ? kda::referenceBudget(types[output]) : kda::againstGeneric();
            compareBytes(actual, references[output], types[output], budget, what + " against the reference");
            compareBytes(actual, whole_bytes[output], types[output], budget, what + " against the whole call");
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Cases, KdaCpPhaseTest, testing::ValuesIn(kCases),
                         [](const testing::TestParamInfo<KdaCpPhaseTest::ParamType>& info) { return info.param.name; });

}  // namespace
