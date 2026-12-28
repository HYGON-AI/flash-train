// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <c10/hip/HIPStream.h>
#include <torch/extension.h>

#include <flash_train/common.h>
#include <flash_train/plan/kda.h>

#include "flash_train_torch/flash_train_torch.hpp"

using namespace ftrain_torch;

namespace {

using KdaForwardPlan  = Plan<FTrainKDAKdaForwardPlan, FTrainKDAKdaForwardArgs, ftrainKDAKdaForwardPlanCreate,
                             ftrainKDAKdaForwardPlanDestroy>;
using KdaBackwardPlan = Plan<FTrainKDAKdaBackwardPlan, FTrainKDAKdaBackwardArgs, ftrainKDAKdaBackwardPlanCreate,
                             ftrainKDAKdaBackwardPlanDestroy>;

bool isFloat(const at::Tensor& tensor) {
    const at::ScalarType type = tensor.scalar_type();
    return type == at::kFloat || type == at::kHalf || type == at::kBFloat16;
}

FTrainTensor asFTrainTensor(const at::Tensor& tensor, const char* name) {
    FTRAIN_TORCH_REQUIRE(!tensor.is_nested(), "kda: %s is a nested tensor", name);
    FTRAIN_TORCH_REQUIRE(tensor.layout() == at::kStrided, "kda: %s is not a strided tensor", name);
    FTRAIN_TORCH_REQUIRE(tensor.is_cuda() && tensor.is_contiguous(), "kda: tensors must be contiguous device tensors");
    FTRAIN_TORCH_REQUIRE(tensor.dim() >= 1 && tensor.dim() <= FTRAIN_TENSOR_MAX_DIMS,
                         "kda: tensors must be rank 1..%d, %s has rank %ld",
                         FTRAIN_TENSOR_MAX_DIMS,
                         name,
                         tensor.dim());
    FTRAIN_TORCH_REQUIRE(
        isFloat(tensor) || tensor.scalar_type() == at::kInt, "kda: unsupported dtype %s", tensor.scalar_type());
    FTrainTensor result{};
    result.memory    = tensor.data_ptr() != nullptr ? tensor.data_ptr() : emptyTensorStandIn();
    result.num_dims  = static_cast<uint8_t>(tensor.dim());
    result.data_type = asFTrainDataType(tensor.scalar_type());
    for (int64_t index = 0; index < tensor.dim(); ++index) {
        FTRAIN_TORCH_REQUIRE(tensor.size(index) <= std::numeric_limits<uint32_t>::max(),
                             "kda: %s has an extent above %u",
                             name,
                             std::numeric_limits<uint32_t>::max());
        result.dims[index] = static_cast<uint32_t>(tensor.size(index));
    }
    return result;
}

// An optional port: null when the call leaves it out or the tensor is empty.
class Port final {
  public:
    Port() = default;

    Port(const std::optional<at::Tensor>& tensor, const char* name) {
        if (!tensor.has_value() || !tensor->defined() || tensor->numel() == 0) { return; }
        value_ = asFTrainTensor(*tensor, name);
        ptr_   = &value_;
    }

    const FTrainTensor* get() const noexcept { return ptr_; }

  private:
    FTrainTensor value_{};
    const FTrainTensor* ptr_ = nullptr;
};

struct Prepared final {
    uint32_t index = 0;
    at::Tensor workspace;
};

// The Primitive to run and its workspace: the first after the generic one, which the finds put there. A CP
// phase that reuses the preprocessing is handed the workspace of the phase that produced it.
template<typename Handle, typename CountFunction, typename WorkspaceFunction>
Prepared prepare(CountFunction countFunction, WorkspaceFunction workspaceFunction, Handle handle, const char* name,
                 const std::optional<at::Tensor>& reuse_workspace) {
    Prepared prepared;
    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(countFunction, handle, &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "%s: no primitive supports this call", name);
    prepared.index = count > 1 ? 1 : 0;
    uint64_t bytes = 0;
    FTRAIN_TORCH_CHECK_API(workspaceFunction, handle, prepared.index, &bytes);
    if (reuse_workspace.has_value() && reuse_workspace->defined()) {
        prepared.workspace = *reuse_workspace;
        FTRAIN_TORCH_REQUIRE(bytes == 0 || static_cast<std::uint64_t>(prepared.workspace.numel()) >= bytes,
                             "%s needs a %llu-byte workspace, got %ld",
                             name,
                             static_cast<unsigned long long>(bytes),
                             prepared.workspace.numel());
    } else if (bytes != 0) {
        prepared.workspace = emptyOnCurrentDevice({static_cast<int64_t>(bytes)}, at::kByte);
    }
    return prepared;
}

// o, q_rstd, k_rstd, aqk, akk, qn, kn, h, state, final_state and the workspace. q_rstd/k_rstd are empty
// without l2norm_qk; the optional outputs are empty unless requested: save_qkn (l2norm_qk only) -> qn, kn;
// save_h -> h (the recurrent state h); keep_state -> state (h plus the backward's v_new operands). save_h
// and keep_state are exclusive.
std::vector<at::Tensor> kdaForward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& g,
                                   const at::Tensor& beta, const std::optional<at::Tensor>& a_log,
                                   const std::optional<at::Tensor>& dt_bias,
                                   const std::optional<at::Tensor>& cu_seqlens, double scale, double lower_bound,
                                   bool gate_in_kernel, bool l2norm_qk, bool keep_state, bool save_qkn, bool save_h,
                                   const std::optional<at::Tensor>& initial_state, bool output_final_state,
                                   int64_t cp_phase, const std::optional<at::Tensor>& cp_workspace,
                                   const std::optional<at::Tensor>& cp_out) {
    FTRAIN_TORCH_REQUIRE(q.is_cuda() && v.is_cuda(), "kda: q and v must be tensors on a cuda device");
    FTRAIN_TORCH_REQUIRE(q.dim() == 3 && v.dim() == 3, "kda: q/k/v must be [T, H, D]");
    FTRAIN_TORCH_REQUIRE(cp_phase >= 0 && cp_phase <= 6 && cp_phase != 5, "kda: forward cp_phase must be 0..4 or 6");
    FTRAIN_TORCH_REQUIRE(!(keep_state && save_h), "kda: keep_state and save_h are exclusive");
    const int64_t T = q.size(0), H = q.size(1);
    // The prep stages one hand-off in o, so the phases that reuse it get the same buffer back.
    at::Tensor o      = cp_out.has_value() && cp_out->defined() ? *cp_out : torch::empty_like(v);
    auto fopt         = q.options().dtype(at::kFloat);
    at::Tensor q_rstd = l2norm_qk ? torch::empty({T, H}, fopt) : torch::empty({0}, fopt);
    at::Tensor k_rstd = l2norm_qk ? torch::empty({T, H}, fopt) : torch::empty({0}, fopt);
    at::Tensor aqk    = torch::empty({T, H, 64}, q.options());
    at::Tensor akk    = torch::empty({T, H, 64}, q.options());
    const bool qkn    = save_qkn && l2norm_qk;
    at::Tensor qn     = qkn ? torch::empty_like(q) : torch::empty({0}, q.options());
    at::Tensor kn     = qkn ? torch::empty_like(k) : torch::empty({0}, k.options());
    const bool has_cu = cu_seqlens.has_value() && cu_seqlens->defined();
    const int64_t N   = has_cu ? cu_seqlens->numel() - 1 : 1;
    at::Tensor h = torch::empty({save_h ? static_cast<int64_t>(ftrainKdaSavedHElements(T, H, N, has_cu ? 1 : 0)) : 0},
                                q.options());
    at::Tensor state = torch::empty(
        {keep_state ? static_cast<int64_t>(ftrainKdaStateElements(T, H, N, has_cu ? 1 : 0)) : 0}, q.options());
    at::Tensor final_state = output_final_state
                                 ? torch::empty({cp_phase == 6 ? 2 * N : N, H, q.size(2), v.size(2)}, fopt)
                                 : torch::empty({0}, fopt);

    const at::Device device  = q.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    const Port a_log_port(a_log, "a_log"), dt_bias_port(dt_bias, "dt_bias"), cu_port(cu_seqlens, "cu_seqlens"),
        q_rstd_port(q_rstd, "q_rstd"), k_rstd_port(k_rstd, "k_rstd"), qn_port(qn, "qn"), kn_port(kn, "kn"),
        h_port(h, "h"), state_port(state, "state"), initial_port(initial_state, "initial_state"),
        final_port(final_state, "final_state");
    const FTrainKDAKdaForwardArgs args{
        asFTrainTensor(q, "q"),
        asFTrainTensor(k, "k"),
        asFTrainTensor(v, "v"),
        asFTrainTensor(g, "g"),
        asFTrainTensor(beta, "beta"),
        a_log_port.get(),
        dt_bias_port.get(),
        cu_port.get(),
        asFTrainTensor(o, "o"),
        q_rstd_port.get(),
        k_rstd_port.get(),
        asFTrainTensor(aqk, "aqk"),
        asFTrainTensor(akk, "akk"),
        qn_port.get(),
        kn_port.get(),
        h_port.get(),
        state_port.get(),
        initial_port.get(),
        final_port.get(),
        FTrainKDAAttributes{static_cast<float>(scale),
                            static_cast<float>(lower_bound),
                            gate_in_kernel ? 1 : 0,
                            l2norm_qk ? 1 : 0,
                            static_cast<std::int32_t>(cp_phase)}
    };

    KdaForwardPlan plan(args);
    const Prepared prepared = prepare(ftrainKDAKdaForwardPlanGetPrimsCount,
                                      ftrainKDAKdaForwardPlanGetPrimWs,
                                      plan.get(),
                                      "ftrainKdaForward",
                                      cp_workspace);
    FTRAIN_TORCH_CHECK_API(ftrainKDAKdaForwardPlanExecutePrim,
                           plan.get(),
                           prepared.index,
                           prepared.workspace.defined() ? prepared.workspace.data_ptr() : nullptr,
                           prepared.workspace.defined() ? static_cast<uint64_t>(prepared.workspace.numel()) : 0,
                           reinterpret_cast<hipStream_t>(c10::cuda::CUDAStream(stream).stream()));
    return {o, q_rstd, k_rstd, aqk, akk, qn, kn, h, state, final_state, prepared.workspace};
}

// dq, dk, dv, dg, dbeta, da_log, ddt_bias (the last two are empty without gate_in_kernel). q / k may be
// None when the forward saved qn / kn; h / state are the forward's optional outputs.
std::vector<at::Tensor> kdaBackward(
    const at::Tensor& d_o, const std::optional<at::Tensor>& q, const std::optional<at::Tensor>& k, const at::Tensor& v,
    const at::Tensor& g, const at::Tensor& beta, const std::optional<at::Tensor>& a_log,
    const std::optional<at::Tensor>& dt_bias, const std::optional<at::Tensor>& cu_seqlens, const at::Tensor& q_rstd,
    const at::Tensor& k_rstd, const at::Tensor& aqk, const at::Tensor& akk, const std::optional<at::Tensor>& qn,
    const std::optional<at::Tensor>& kn, const std::optional<at::Tensor>& h, const std::optional<at::Tensor>& state,
    double scale, double lower_bound, bool gate_in_kernel, bool l2norm_qk,
    const std::optional<at::Tensor>& initial_state, const std::optional<at::Tensor>& dht, bool output_dh0,
    int64_t cp_phase, const std::optional<at::Tensor>& cp_workspace,
    const std::optional<std::vector<at::Tensor>>& cp_outs) {
    const bool has_qk = q.has_value() && q->defined() && q->numel() > 0;
    FTRAIN_TORCH_REQUIRE(has_qk || (qn.has_value() && qn->defined() && qn->numel() > 0),
                         "kda: backward needs q/k or qn/kn");
    const at::Tensor& qs = has_qk ? *q : *qn;  // the [T, H, K] shape and options of q / k
    // dq | dk as one buffer: with qn / kn saved the backward stages its fp32 gate scratch there
    // (it would otherwise sit in the workspace beside the two idle outputs).
    FTRAIN_TORCH_REQUIRE(cp_phase == 0 || cp_phase == 1 || cp_phase == 3 || cp_phase == 4,
                         "kda: backward cp_phase must be 0, 1, 3 or 4");
    std::vector<int64_t> dqk_shape = {2};
    dqk_shape.insert(dqk_shape.end(), qs.sizes().begin(), qs.sizes().end());
    auto fopt = qs.options().dtype(at::kFloat);
    // The preprocessing stages hand-offs in the gradient buffers, so the phase that reuses it
    // writes its gradients into the buffers of the phase that produced them.
    const bool reuse_outs = cp_outs.has_value() && !cp_outs->empty();
    FTRAIN_TORCH_REQUIRE(!reuse_outs || cp_outs->size() == 6,
                         "kda: cp_outs must be (dqk, dv, dg, dbeta, da_log, ddt_bias)");
    at::Tensor dqk = reuse_outs ? (*cp_outs)[0] : torch::empty(dqk_shape, qs.options());
    at::Tensor dq = dqk[0], dk = dqk[1];
    at::Tensor dv    = reuse_outs ? (*cp_outs)[1] : torch::empty_like(v);
    at::Tensor dg    = reuse_outs ? (*cp_outs)[2] : torch::empty_like(g);
    at::Tensor dbeta = reuse_outs ? (*cp_outs)[3] : torch::empty_like(beta);
    at::Tensor da_log =
        reuse_outs ? (*cp_outs)[4] : (gate_in_kernel ? torch::empty_like(*a_log) : torch::empty({0}, fopt));
    at::Tensor ddt_bias =
        reuse_outs ? (*cp_outs)[5] : (gate_in_kernel ? torch::empty_like(*dt_bias) : torch::empty({0}, fopt));
    const bool has_cu = cu_seqlens.has_value() && cu_seqlens->defined();
    const int64_t N   = has_cu ? cu_seqlens->numel() - 1 : 1;
    at::Tensor dh0 = output_dh0 ? torch::empty({N, qs.size(1), qs.size(2), v.size(2)}, fopt) : torch::empty({0}, fopt);

    const at::Device device  = qs.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    const Port q_port(q, "q"), k_port(k, "k"), a_log_port(a_log, "a_log"), dt_bias_port(dt_bias, "dt_bias"),
        cu_port(cu_seqlens, "cu_seqlens"), qn_port(qn, "qn"), kn_port(kn, "kn"), h_port(h, "h"),
        state_port(state, "state"), initial_port(initial_state, "initial_state"), dht_port(dht, "dht"),
        dh0_port(dh0, "dh0"), da_log_port(da_log, "da_log"), ddt_bias_port(ddt_bias, "ddt_bias"),
        q_rstd_port(q_rstd, "q_rstd"), k_rstd_port(k_rstd, "k_rstd");
    const FTrainKDAKdaBackwardArgs args{
        asFTrainTensor(d_o, "d_o"),
        q_port.get(),
        k_port.get(),
        asFTrainTensor(v, "v"),
        asFTrainTensor(g, "g"),
        asFTrainTensor(beta, "beta"),
        a_log_port.get(),
        dt_bias_port.get(),
        cu_port.get(),
        q_rstd_port.get(),
        k_rstd_port.get(),
        asFTrainTensor(aqk, "aqk"),
        asFTrainTensor(akk, "akk"),
        qn_port.get(),
        kn_port.get(),
        asFTrainTensor(dq, "dq"),
        asFTrainTensor(dk, "dk"),
        asFTrainTensor(dv, "dv"),
        asFTrainTensor(dg, "dg"),
        asFTrainTensor(dbeta, "dbeta"),
        da_log_port.get(),
        ddt_bias_port.get(),
        h_port.get(),
        state_port.get(),
        initial_port.get(),
        dht_port.get(),
        dh0_port.get(),
        FTrainKDAAttributes{static_cast<float>(scale),
                            static_cast<float>(lower_bound),
                            gate_in_kernel ? 1 : 0,
                            l2norm_qk ? 1 : 0,
                            static_cast<std::int32_t>(cp_phase)}
    };

    KdaBackwardPlan plan(args);
    const Prepared prepared = prepare(ftrainKDAKdaBackwardPlanGetPrimsCount,
                                      ftrainKDAKdaBackwardPlanGetPrimWs,
                                      plan.get(),
                                      "ftrainKdaBackward",
                                      cp_workspace);
    FTRAIN_TORCH_CHECK_API(ftrainKDAKdaBackwardPlanExecutePrim,
                           plan.get(),
                           prepared.index,
                           prepared.workspace.defined() ? prepared.workspace.data_ptr() : nullptr,
                           prepared.workspace.defined() ? static_cast<uint64_t>(prepared.workspace.numel()) : 0,
                           reinterpret_cast<hipStream_t>(c10::cuda::CUDAStream(stream).stream()));
    return {dq, dk, dv, dg, dbeta, da_log, ddt_bias, dh0, prepared.workspace, dqk};
}

}  // namespace

void bindKDA(py::module_& module) {
    py::module_ kda = module.def_submodule("kda", "Kimi Delta Attention.");
    kda.def("kda_forward",
            &kdaForward,
            "KDA forward on the current stream -> (o, q_rstd, k_rstd, aqk, akk, qn, kn, h, state, final_state, "
            "workspace)",
            py::arg("q"),
            py::arg("k"),
            py::arg("v"),
            py::arg("g"),
            py::arg("beta"),
            py::arg("a_log"),
            py::arg("dt_bias"),
            py::arg("cu_seqlens"),
            py::arg("scale"),
            py::arg("lower_bound"),
            py::arg("gate_in_kernel"),
            py::arg("l2norm_qk"),
            py::arg("keep_state") = false,
            py::arg("save_qkn") = false,
            py::arg("save_h") = false,
            py::arg("initial_state") = std::nullopt,
            py::arg("output_final_state") = false,
            py::arg("cp_phase") = 0,
            py::arg("cp_workspace") = std::nullopt,
            py::arg("cp_out") = std::nullopt);
    kda.def("kda_backward",
            &kdaBackward,
            "KDA backward on the current stream -> (dq, dk, dv, dg, dbeta, da_log, ddt_bias, dh0, workspace, dqk)",
            py::arg("d_o"),
            py::arg("q"),
            py::arg("k"),
            py::arg("v"),
            py::arg("g"),
            py::arg("beta"),
            py::arg("a_log"),
            py::arg("dt_bias"),
            py::arg("cu_seqlens"),
            py::arg("q_rstd"),
            py::arg("k_rstd"),
            py::arg("aqk"),
            py::arg("akk"),
            py::arg("qn"),
            py::arg("kn"),
            py::arg("h"),
            py::arg("state"),
            py::arg("scale"),
            py::arg("lower_bound"),
            py::arg("gate_in_kernel"),
            py::arg("l2norm_qk"),
            py::arg("initial_state") = std::nullopt,
            py::arg("dht")           = std::nullopt,
            py::arg("output_dh0")    = false,
            py::arg("cp_phase")      = 0,
            py::arg("cp_workspace")  = std::nullopt,
            py::arg("cp_outs")       = std::nullopt);
}
