// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <c10/hip/HIPStream.h>
#include <torch/extension.h>

#include <flash_train/common.h>
#include <flash_train/plan/gdn.h>

#include "flash_train_torch/flash_train_torch.hpp"

using namespace ftrain_torch;

namespace {

using GdnForwardPlan   = Plan<FTrainGDNGdnForwardPlan, FTrainGDNGdnForwardArgs, ftrainGDNGdnForwardPlanCreate,
                              ftrainGDNGdnForwardPlanDestroy>;
using GdnBackwardPlan  = Plan<FTrainGDNGdnBackwardPlan, FTrainGDNGdnBackwardArgs, ftrainGDNGdnBackwardPlanCreate,
                              ftrainGDNGdnBackwardPlanDestroy>;
using Gdn2ForwardPlan  = Plan<FTrainGDNGdn2ForwardPlan, FTrainGDNGdn2ForwardArgs, ftrainGDNGdn2ForwardPlanCreate,
                              ftrainGDNGdn2ForwardPlanDestroy>;
using Gdn2BackwardPlan = Plan<FTrainGDNGdn2BackwardPlan, FTrainGDNGdn2BackwardArgs, ftrainGDNGdn2BackwardPlanCreate,
                              ftrainGDNGdn2BackwardPlanDestroy>;

FTrainTensor asFTrainTensor(const at::Tensor& tensor) {
    FTRAIN_TORCH_REQUIRE(!tensor.is_nested(), "GDN bindings met a nested tensor");
    FTRAIN_TORCH_REQUIRE(tensor.layout() == at::kStrided, "GDN bindings met a tensor whose layout is not strided");
    FTRAIN_TORCH_REQUIRE(tensor.is_contiguous(), "GDN bindings met a non-contiguous tensor");
    FTRAIN_TORCH_REQUIRE(tensor.dim() <= FTRAIN_TENSOR_MAX_DIMS,
                         "GDN bindings met a tensor of rank %ld above %d, of shape %s",
                         tensor.dim(),
                         FTRAIN_TENSOR_MAX_DIMS,
                         tensor.sizes());
    FTrainTensor result{};
    result.memory    = tensor.data_ptr() != nullptr ? tensor.data_ptr() : emptyTensorStandIn();
    result.num_dims  = static_cast<uint8_t>(tensor.dim());
    result.data_type = asFTrainDataType(tensor.scalar_type());
    for (int64_t index = 0; index < tensor.dim(); ++index) {
        FTRAIN_TORCH_REQUIRE(tensor.size(index) <= std::numeric_limits<uint32_t>::max(),
                             "GDN bindings met a tensor with an extent above %u, of shape %s",
                             std::numeric_limits<uint32_t>::max(),
                             tensor.sizes());
        result.dims[index] = static_cast<uint32_t>(tensor.size(index));
    }
    return result;
}

bool isFloat(const at::Tensor& tensor) {
    const at::ScalarType type = tensor.scalar_type();
    return type == at::kFloat || type == at::kHalf || type == at::kBFloat16;
}

// Every operand on q's device; the floating ones contiguous. The shapes and dtypes are the SDK's to judge. An
// operand the call leaves out comes as a null pointer.
void checkOperands(const char* name, const at::Tensor& q, const std::vector<const at::Tensor*>& operands) {
    FTRAIN_TORCH_REQUIRE(q.is_cuda(), "%s: q must be a tensor on a cuda device", name);
    FTRAIN_TORCH_REQUIRE(isFloat(q), "%s: unsupported q dtype %s, not a floating dtype", name, q.scalar_type());
    for (const at::Tensor* tensor : operands) {
        if (tensor != nullptr && tensor->defined()) {
            FTRAIN_TORCH_REQUIRE(
                tensor->is_cuda() && tensor->device() == q.device(), "%s: every operand must be on q's device", name);
            FTRAIN_TORCH_REQUIRE(tensor->is_contiguous(), "%s: every operand must be contiguous", name);
        }
    }
}

float getScale(const std::optional<double>& scale, int64_t key) {
    const double selected = scale.value_or(1.0 / std::sqrt(static_cast<double>(key)));
    FTRAIN_TORCH_REQUIRE(std::isfinite(selected) && selected > 0 && selected <= std::numeric_limits<float>::max(),
                         "scale must be finite and positive");
    return static_cast<float>(selected);
}

// The (B,HV,K,V) FP32 state Tensor of an optional operand: null when the call has none.
const FTrainTensor* stateTensor(const std::optional<at::Tensor>& state, FTrainTensor& holder) {
    if (!state.has_value() || !state->defined()) { return nullptr; }
    holder = asFTrainTensor(*state);
    return &holder;
}

// The workspace the Primitive at index asks for, if any.
at::Tensor workspaceFor(uint64_t bytes, const at::Device& device) {
    if (bytes == 0) { return at::Tensor{}; }
    return emptyOnCurrentDevice({static_cast<int64_t>(bytes)}, at::kByte);
}

std::tuple<at::Tensor, std::optional<at::Tensor>> gdnForward(const at::Tensor& q, const at::Tensor& k,
                                                             const at::Tensor& v, const at::Tensor& g,
                                                             const at::Tensor& beta, std::optional<double> scale,
                                                             std::optional<at::Tensor> initial_state,
                                                             bool output_final_state) {
    checkOperands("gdn_forward", q, {&q, &k, &v, &g, &beta, initial_state ? &*initial_state : nullptr});
    const at::Device device  = q.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor out = emptyOnCurrentDevice(v.sizes(), q.scalar_type());
    at::Tensor ht;
    if (output_final_state) { ht = emptyOnCurrentDevice({q.size(0), v.size(2), q.size(3), v.size(3)}, at::kFloat); }

    FTrainTensor h0_tensor{}, ht_tensor{};
    const FTrainGDNGdnForwardArgs args{asFTrainTensor(q),
                                       asFTrainTensor(k),
                                       asFTrainTensor(v),
                                       asFTrainTensor(g),
                                       asFTrainTensor(beta),
                                       stateTensor(initial_state, h0_tensor),
                                       asFTrainTensor(out),
                                       output_final_state ? stateTensor(ht, ht_tensor) : nullptr,
                                       getScale(scale, q.size(3))};

    GdnForwardPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainGDNGdnForwardPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "gdn_forward: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainGDNGdnForwardPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace = workspaceFor(ws_bytes, device);
    FTRAIN_TORCH_CHECK_API(ftrainGDNGdnForwardPlanExecutePrim,
                           plan.get(),
                           index,
                           ws_bytes != 0 ? workspace.data_ptr() : nullptr,
                           ws_bytes,
                           reinterpret_cast<hipStream_t>(c10::cuda::CUDAStream(stream).stream()));
    return {out, output_final_state ? std::optional<at::Tensor>(ht) : std::nullopt};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, std::optional<at::Tensor>> gdnBackward(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& g, const at::Tensor& beta,
    const at::Tensor& do_, std::optional<double> scale, std::optional<at::Tensor> h0, std::optional<at::Tensor> dht,
    bool need_dh0) {
    checkOperands("gdn_backward", q, {&q, &k, &v, &g, &beta, &do_, h0 ? &*h0 : nullptr, dht ? &*dht : nullptr});
    const at::Device device  = q.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor dq    = emptyOnCurrentDevice(q.sizes(), q.scalar_type());
    at::Tensor dk    = emptyOnCurrentDevice(k.sizes(), k.scalar_type());
    at::Tensor dv    = emptyOnCurrentDevice(v.sizes(), v.scalar_type());
    at::Tensor dg    = emptyOnCurrentDevice(g.sizes(), g.scalar_type());
    at::Tensor dbeta = emptyOnCurrentDevice(beta.sizes(), beta.scalar_type());
    std::optional<at::Tensor> dh0;
    if (need_dh0) { dh0 = emptyOnCurrentDevice({q.size(0), v.size(2), q.size(3), v.size(3)}, at::kFloat); }

    FTrainTensor h0_tensor{}, dht_tensor{}, dh0_tensor{};
    const FTrainGDNGdnBackwardArgs args{asFTrainTensor(q),
                                        asFTrainTensor(k),
                                        asFTrainTensor(v),
                                        asFTrainTensor(g),
                                        asFTrainTensor(beta),
                                        asFTrainTensor(do_),
                                        stateTensor(h0, h0_tensor),
                                        stateTensor(dht, dht_tensor),
                                        asFTrainTensor(dq),
                                        asFTrainTensor(dk),
                                        asFTrainTensor(dv),
                                        asFTrainTensor(dg),
                                        asFTrainTensor(dbeta),
                                        need_dh0 ? stateTensor(dh0, dh0_tensor) : nullptr,
                                        getScale(scale, q.size(3))};

    GdnBackwardPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainGDNGdnBackwardPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "gdn_backward: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainGDNGdnBackwardPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace = workspaceFor(ws_bytes, device);
    FTRAIN_TORCH_CHECK_API(ftrainGDNGdnBackwardPlanExecutePrim,
                           plan.get(),
                           index,
                           ws_bytes != 0 ? workspace.data_ptr() : nullptr,
                           ws_bytes,
                           reinterpret_cast<hipStream_t>(c10::cuda::CUDAStream(stream).stream()));
    return {dq, dk, dv, dg, dbeta, dh0};
}

at::Tensor gdn2Forward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& g,
                       const at::Tensor& b, const at::Tensor& w, std::optional<double> scale) {
    checkOperands("gdn2_forward", q, {&q, &k, &v, &g, &b, &w});
    const at::Device device  = q.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor out = emptyOnCurrentDevice(v.sizes(), q.scalar_type());

    const FTrainGDNGdn2ForwardArgs args{asFTrainTensor(q),
                                        asFTrainTensor(k),
                                        asFTrainTensor(v),
                                        asFTrainTensor(g),
                                        asFTrainTensor(b),
                                        asFTrainTensor(w),
                                        asFTrainTensor(out),
                                        getScale(scale, q.size(3))};

    Gdn2ForwardPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainGDNGdn2ForwardPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "gdn2_forward: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainGDNGdn2ForwardPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace = workspaceFor(ws_bytes, device);
    FTRAIN_TORCH_CHECK_API(ftrainGDNGdn2ForwardPlanExecutePrim,
                           plan.get(),
                           index,
                           ws_bytes != 0 ? workspace.data_ptr() : nullptr,
                           ws_bytes,
                           reinterpret_cast<hipStream_t>(c10::cuda::CUDAStream(stream).stream()));
    return out;
}

std::vector<at::Tensor> gdn2Backward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& g,
                                     const at::Tensor& b, const at::Tensor& w, const at::Tensor& do_,
                                     std::optional<double> scale) {
    checkOperands("gdn2_backward", q, {&q, &k, &v, &g, &b, &w, &do_});
    const at::Device device  = q.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor dq = emptyOnCurrentDevice(q.sizes(), q.scalar_type());
    at::Tensor dk = emptyOnCurrentDevice(k.sizes(), k.scalar_type());
    at::Tensor dv = emptyOnCurrentDevice(v.sizes(), v.scalar_type());
    at::Tensor dg = emptyOnCurrentDevice(g.sizes(), g.scalar_type());
    // Both Gdn2ChunkBackwardBf16 and Gdn2ChunkBackwardBf16Gfx938 write db/dw in q's dtype (BF16 for BF16);
    // the Python chunk_gdn2 autograd layer casts back to b/w's original dtypes.
    at::Tensor db = emptyOnCurrentDevice(b.sizes(), q.scalar_type());
    at::Tensor dw = emptyOnCurrentDevice(w.sizes(), q.scalar_type());

    const FTrainGDNGdn2BackwardArgs args{asFTrainTensor(q),
                                         asFTrainTensor(k),
                                         asFTrainTensor(v),
                                         asFTrainTensor(g),
                                         asFTrainTensor(b),
                                         asFTrainTensor(w),
                                         asFTrainTensor(do_),
                                         asFTrainTensor(dq),
                                         asFTrainTensor(dk),
                                         asFTrainTensor(dv),
                                         asFTrainTensor(dg),
                                         asFTrainTensor(db),
                                         asFTrainTensor(dw),
                                         getScale(scale, q.size(3))};

    Gdn2BackwardPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainGDNGdn2BackwardPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "gdn2_backward: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainGDNGdn2BackwardPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace = workspaceFor(ws_bytes, device);
    FTRAIN_TORCH_CHECK_API(ftrainGDNGdn2BackwardPlanExecutePrim,
                           plan.get(),
                           index,
                           ws_bytes != 0 ? workspace.data_ptr() : nullptr,
                           ws_bytes,
                           reinterpret_cast<hipStream_t>(c10::cuda::CUDAStream(stream).stream()));
    return {dq, dk, dv, dg, db, dw};
}

}  // namespace

void bindGDN(py::module_& module) {
    py::module_ gdn = module.def_submodule("gdn", "Gated Delta Net and GDN2.");
    gdn.def("gdn_forward",
            &gdnForward,
            "GDN forward: out, and the final state when asked for",
            py::arg("q"),
            py::arg("k"),
            py::arg("v"),
            py::arg("g"),
            py::arg("beta"),
            py::arg("scale")              = std::nullopt,
            py::arg("initial_state")      = std::nullopt,
            py::arg("output_final_state") = false);
    gdn.def("gdn_backward",
            &gdnBackward,
            "GDN backward: dq, dk, dv, dg, dbeta, and dh0 with need_dh0, else None",
            py::arg("q"),
            py::arg("k"),
            py::arg("v"),
            py::arg("g"),
            py::arg("beta"),
            py::arg("do"),
            py::arg("scale")    = std::nullopt,
            py::arg("h0")       = std::nullopt,
            py::arg("dht")      = std::nullopt,
            py::arg("need_dh0") = false);
    gdn.def("gdn2_forward",
            &gdn2Forward,
            "GDN2 forward",
            py::arg("q"),
            py::arg("k"),
            py::arg("v"),
            py::arg("g"),
            py::arg("b"),
            py::arg("w"),
            py::arg("scale") = std::nullopt);
    gdn.def("gdn2_backward",
            &gdn2Backward,
            "GDN2 backward: dq, dk, dv, dg, db, dw",
            py::arg("q"),
            py::arg("k"),
            py::arg("v"),
            py::arg("g"),
            py::arg("b"),
            py::arg("w"),
            py::arg("do"),
            py::arg("scale") = std::nullopt);
}
