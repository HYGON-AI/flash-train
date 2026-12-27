// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <c10/hip/HIPStream.h>
#include <torch/extension.h>

#include <flash_train/common.h>
#include <flash_train/plan/mhc.h>

#include "flash_train/device.hpp"

#include "flash_train_torch/flash_train_torch.hpp"

using namespace ftrain_torch;

namespace {

using HAggregateFwdPlan = Plan<FTrainMHCHAggregateFwdPlan, FTrainMHCHAggregateFwdArgs, ftrainMHCHAggregateFwdPlanCreate,
                               ftrainMHCHAggregateFwdPlanDestroy>;
using HAggregateBwdPlan = Plan<FTrainMHCHAggregateBwdPlan, FTrainMHCHAggregateBwdArgs, ftrainMHCHAggregateBwdPlanCreate,
                               ftrainMHCHAggregateBwdPlanDestroy>;
using HPostBdaFwdPlan   = Plan<FTrainMHCHPostBdaFwdPlan, FTrainMHCHPostBdaFwdArgs, ftrainMHCHPostBdaFwdPlanCreate,
                               ftrainMHCHPostBdaFwdPlanDestroy>;
using HPostBdaBwdPlan   = Plan<FTrainMHCHPostBdaBwdPlan, FTrainMHCHPostBdaBwdArgs, ftrainMHCHPostBdaBwdPlanCreate,
                               ftrainMHCHPostBdaBwdPlanDestroy>;
using ProjRmsFwdPlan    = Plan<FTrainMHCProjRmsFwdPlan, FTrainMHCProjRmsFwdArgs, ftrainMHCProjRmsFwdPlanCreate,
                               ftrainMHCProjRmsFwdPlanDestroy>;
using ProjRmsBwdPlan    = Plan<FTrainMHCProjRmsBwdPlan, FTrainMHCProjRmsBwdArgs, ftrainMHCProjRmsBwdPlanCreate,
                               ftrainMHCProjRmsBwdPlanDestroy>;
using ProjRmsComputeHFwdPlan = Plan<FTrainMHCProjRmsComputeHFwdPlan, FTrainMHCProjRmsComputeHFwdArgs,
                                    ftrainMHCProjRmsComputeHFwdPlanCreate, ftrainMHCProjRmsComputeHFwdPlanDestroy>;
using ProjRmsComputeHBwdPlan = Plan<FTrainMHCProjRmsComputeHBwdPlan, FTrainMHCProjRmsComputeHBwdArgs,
                                    ftrainMHCProjRmsComputeHBwdPlanCreate, ftrainMHCProjRmsComputeHBwdPlanDestroy>;
using SinkhornFwdPlan        = Plan<FTrainMHCSinkhornFwdPlan, FTrainMHCSinkhornFwdArgs, ftrainMHCSinkhornFwdPlanCreate,
                                    ftrainMHCSinkhornFwdPlanDestroy>;
using SinkhornBwdPlan        = Plan<FTrainMHCSinkhornBwdPlan, FTrainMHCSinkhornBwdArgs, ftrainMHCSinkhornBwdPlanCreate,
                                    ftrainMHCSinkhornBwdPlanDestroy>;

FTrainTensor asFTrainTensor(const at::Tensor& tensor) {
    FTRAIN_TORCH_REQUIRE(!tensor.is_nested(), "mHC bindings met a nested tensor");
    FTRAIN_TORCH_REQUIRE(tensor.layout() == at::kStrided, "mHC bindings met a tensor whose layout is not strided");
    FTRAIN_TORCH_REQUIRE(tensor.is_contiguous(), "mHC bindings met a non-contiguous tensor");
    FTRAIN_TORCH_REQUIRE(tensor.dim() <= FTRAIN_TENSOR_MAX_DIMS,
                         "mHC bindings met a tensor of rank %ld above %d, of shape %s",
                         tensor.dim(),
                         FTRAIN_TENSOR_MAX_DIMS,
                         tensor.sizes());
    FTrainTensor result{};
    result.memory    = tensor.data_ptr();
    result.num_dims  = static_cast<uint8_t>(tensor.dim());
    result.data_type = asFTrainDataType(tensor.scalar_type());
    for (int64_t index = 0; index < tensor.dim(); ++index) {
        FTRAIN_TORCH_REQUIRE(tensor.size(index) <= std::numeric_limits<uint32_t>::max(),
                             "mHC bindings met a tensor with an extent above %u, of shape %s",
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

// Whether the current device, which the DeviceGuard set to the call's, is of the architecture named: the
// SDK reads the device once, its name up to the first ':'.
bool isArch(const at::Device& device, const char* arch) { return ftrain::currentDevice().arch == arch; }

at::Tensor hAggregateFwd(const at::Tensor& x, const at::Tensor& h_pre, const std::optional<at::Tensor>& out) {
    FTRAIN_TORCH_REQUIRE(x.is_cuda(), "h_aggregate_fwd: x must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(h_pre.is_cuda(), "h_aggregate_fwd: h_pre must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(x.dim() == 4 && h_pre.dim() == 3,
                         "h_aggregate_fwd: x must be (S,B,N,C) and h_pre (S,B,N), got %s and %s",
                         x.sizes(),
                         h_pre.sizes());
    FTRAIN_TORCH_REQUIRE(h_pre.device() == x.device(), "h_aggregate_fwd: all operands must be on the same device");
    const bool bf16_mapping = x.scalar_type() == at::kBFloat16 && h_pre.scalar_type() == at::kBFloat16;
    FTRAIN_TORCH_REQUIRE(h_pre.scalar_type() == at::kFloat || bf16_mapping,
                         "h_aggregate_fwd: unsupported tensor dtype combination, x %s and h_pre %s",
                         x.scalar_type(),
                         h_pre.scalar_type());
    const std::array<int64_t, 3> shape{x.size(0), x.size(1), x.size(3)};
    if (out) {
        FTRAIN_TORCH_REQUIRE(out->is_cuda(), "h_aggregate_fwd: out must be a tensor on a cuda device");
        FTRAIN_TORCH_REQUIRE(out->sizes() == at::IntArrayRef(shape),
                             "h_aggregate_fwd: out must have shape (S,B,C), got %s",
                             out->sizes());
        FTRAIN_TORCH_REQUIRE(out->scalar_type() == x.scalar_type() && out->device() == x.device(),
                             "h_aggregate_fwd: out dtype and device must match x");
        FTRAIN_TORCH_REQUIRE(out->is_contiguous() && !out->requires_grad(),
                             "h_aggregate_fwd: out must be contiguous and detached");
        at::assert_no_overlap(*out, x);
        at::assert_no_overlap(*out, h_pre);
    }

    const at::Device device  = x.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor aggregated = out ? *out : emptyOnCurrentDevice(shape, x.scalar_type());
    // A BF16 mapping over BF16 activations is widened to FP32 off gfx938.
    at::Tensor widened;
    if (bf16_mapping && !isArch(device, "gfx938")) { widened = h_pre.to(at::kFloat); }
    const at::Tensor& mapping = widened.defined() ? widened : h_pre;

    const FTrainMHCHAggregateFwdArgs args{asFTrainTensor(x), asFTrainTensor(mapping), asFTrainTensor(aggregated)};

    HAggregateFwdPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainMHCHAggregateFwdPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "h_aggregate_fwd: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainMHCHAggregateFwdPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainMHCHAggregateFwdPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<hipStream_t>(c10::cuda::CUDAStream(stream).stream()));
    return aggregated;
}

std::vector<at::Tensor> hAggregateBwd(const at::Tensor& grad_aggregated, const at::Tensor& x, const at::Tensor& h_pre) {
    FTRAIN_TORCH_REQUIRE(grad_aggregated.is_cuda(),
                         "h_aggregate_bwd: grad_aggregated must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(x.is_cuda(), "h_aggregate_bwd: x must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(h_pre.is_cuda(), "h_aggregate_bwd: h_pre must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(
        x.dim() == 4 && h_pre.dim() == 3 && grad_aggregated.dim() == 3,
        "h_aggregate_bwd: grad_aggregated must be (S,B,C), x (S,B,N,C) and h_pre (S,B,N), got %s, %s " "and %s",
        grad_aggregated.sizes(),
        x.sizes(),
        h_pre.sizes());
    FTRAIN_TORCH_REQUIRE(x.device() == grad_aggregated.device() && h_pre.device() == grad_aggregated.device(),
                         "h_aggregate_bwd: all operands must be on the same device");
    FTRAIN_TORCH_REQUIRE(
        h_pre.scalar_type() == at::kFloat || (h_pre.scalar_type() == x.scalar_type() &&
                                              (x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf)),
        "h_aggregate_bwd: unsupported tensor dtype combination, x %s and h_pre %s",
        x.scalar_type(),
        h_pre.scalar_type());

    const at::Device device  = grad_aggregated.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor grad_x = emptyOnCurrentDevice(x.sizes(), x.scalar_type());
    at::Tensor grad_h = emptyOnCurrentDevice(h_pre.sizes(), h_pre.scalar_type());

    const FTrainMHCHAggregateBwdArgs args{asFTrainTensor(grad_aggregated),
                                          asFTrainTensor(x),
                                          asFTrainTensor(h_pre),
                                          asFTrainTensor(grad_x),
                                          asFTrainTensor(grad_h)};

    HAggregateBwdPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainMHCHAggregateBwdPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "h_aggregate_bwd: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainMHCHAggregateBwdPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainMHCHAggregateBwdPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<hipStream_t>(c10::cuda::CUDAStream(stream).stream()));
    return {grad_x, grad_h};
}

at::Tensor hPostBdaFwd(const at::Tensor& h_res, const at::Tensor& residual, const at::Tensor& h_post,
                       const at::Tensor& x, const std::optional<at::Tensor>& bias) {
    FTRAIN_TORCH_REQUIRE(h_res.is_cuda(), "h_post_bda_fwd: h_res must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(residual.is_cuda(), "h_post_bda_fwd: residual must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(h_post.is_cuda(), "h_post_bda_fwd: h_post must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(x.is_cuda(), "h_post_bda_fwd: x must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(h_res.dim() == 4 && residual.dim() == 4 && h_post.dim() == 3 && x.dim() == 3,
                         "h_post_bda_fwd: h_res must be (S,B,N,N), residual (S,B,N,C), h_post (S,B,N) and x (S,B,C), "
                         "got %s, %s, %s and %s",
                         h_res.sizes(),
                         residual.sizes(),
                         h_post.sizes(),
                         x.sizes());
    FTRAIN_TORCH_REQUIRE(
        residual.device() == h_res.device() && h_post.device() == h_res.device() && x.device() == h_res.device(),
        "h_post_bda_fwd: all operands must be on the same device");
    FTRAIN_TORCH_REQUIRE(isFloat(residual) && x.scalar_type() == residual.scalar_type(),
                         "h_post_bda_fwd: unsupported tensor dtype combination, residual %s and x %s",
                         residual.scalar_type(),
                         x.scalar_type());
    if (bias) {
        FTRAIN_TORCH_REQUIRE(bias->is_cuda(), "h_post_bda_fwd: bias must be a tensor on a cuda device");
        FTRAIN_TORCH_REQUIRE(bias->device() == h_res.device(),
                             "h_post_bda_fwd: all operands must be on the same device");
        FTRAIN_TORCH_REQUIRE(
            bias->scalar_type() == at::kFloat, "h_post_bda_fwd: bias must be FP32, got %s", bias->scalar_type());
    }

    const at::Device device  = h_res.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor output = emptyOnCurrentDevice(residual.sizes(), residual.scalar_type());

    const std::optional<FTrainTensor> bias_tensor = bias ? std::optional(asFTrainTensor(*bias)) : std::nullopt;
    const FTrainMHCHPostBdaFwdArgs args{asFTrainTensor(h_res),
                                        asFTrainTensor(residual),
                                        asFTrainTensor(h_post),
                                        asFTrainTensor(x),
                                        bias_tensor ? &*bias_tensor : nullptr,
                                        asFTrainTensor(output)};

    HPostBdaFwdPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainMHCHPostBdaFwdPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "h_post_bda_fwd: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainMHCHPostBdaFwdPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainMHCHPostBdaFwdPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<hipStream_t>(c10::cuda::CUDAStream(stream).stream()));
    return output;
}

py::tuple hPostBdaBwd(const at::Tensor& grad_output, const at::Tensor& residual, const at::Tensor& x,
                      const at::Tensor& h_res, const at::Tensor& h_post, const std::optional<at::Tensor>& bias,
                      bool want_bias_gradient, bool bias_from_stored_x) {
    FTRAIN_TORCH_REQUIRE(grad_output.is_cuda(), "h_post_bda_bwd: grad_output must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(residual.is_cuda(), "h_post_bda_bwd: residual must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(x.is_cuda(), "h_post_bda_bwd: x must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(h_res.is_cuda(), "h_post_bda_bwd: h_res must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(h_post.is_cuda(), "h_post_bda_bwd: h_post must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(h_res.dim() == 4 && residual.dim() == 4 && h_post.dim() == 3 && x.dim() == 3,
                         "h_post_bda_bwd: residual must be (S,B,N,C), x (S,B,C), h_res (S,B,N,N) and h_post (S,B,N), "
                         "got %s, %s, %s and %s",
                         residual.sizes(),
                         x.sizes(),
                         h_res.sizes(),
                         h_post.sizes());
    FTRAIN_TORCH_REQUIRE(residual.device() == grad_output.device() && x.device() == grad_output.device() &&
                             h_res.device() == grad_output.device() && h_post.device() == grad_output.device(),
                         "h_post_bda_bwd: all operands must be on the same device");
    FTRAIN_TORCH_REQUIRE(isFloat(residual) && grad_output.scalar_type() == residual.scalar_type() &&
                             x.scalar_type() == residual.scalar_type(),
                         "h_post_bda_bwd: unsupported tensor dtype combination, grad_output %s, residual %s and x %s",
                         grad_output.scalar_type(),
                         residual.scalar_type(),
                         x.scalar_type());
    if (bias) {
        FTRAIN_TORCH_REQUIRE(bias->is_cuda(), "h_post_bda_bwd: bias must be a tensor on a cuda device");
        FTRAIN_TORCH_REQUIRE(bias->device() == grad_output.device(),
                             "h_post_bda_bwd: all operands must be on the same device");
        FTRAIN_TORCH_REQUIRE(
            bias->scalar_type() == at::kFloat, "h_post_bda_bwd: bias must be FP32, got %s", bias->scalar_type());
    }

    const at::Device device  = grad_output.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor grad_residual = emptyOnCurrentDevice(residual.sizes(), residual.scalar_type());
    at::Tensor grad_x        = emptyOnCurrentDevice(x.sizes(), x.scalar_type());
    at::Tensor grad_h_res    = emptyOnCurrentDevice(h_res.sizes(), h_res.scalar_type());
    at::Tensor grad_h_post   = emptyOnCurrentDevice(h_post.sizes(), h_post.scalar_type());
    // The bias gradient is produced when asked for, as FP32; or when the bias comes from the stored x, in the
    // x's type; absent otherwise.
    const bool stored_bias = bias_from_stored_x && bias.has_value();
    at::Tensor grad_bias;
    if (want_bias_gradient || stored_bias) {
        grad_bias = emptyOnCurrentDevice({residual.size(3)}, stored_bias ? x.scalar_type() : at::kFloat);
    }

    const std::optional<FTrainTensor> bias_tensor = bias ? std::optional(asFTrainTensor(*bias)) : std::nullopt;
    const std::optional<FTrainTensor> grad_bias_tensor =
        grad_bias.defined() ? std::optional(asFTrainTensor(grad_bias)) : std::nullopt;
    const FTrainMHCHPostBdaBwdArgs args{asFTrainTensor(grad_output),
                                        asFTrainTensor(residual),
                                        asFTrainTensor(x),
                                        bias_tensor ? &*bias_tensor : nullptr,
                                        asFTrainTensor(h_res),
                                        asFTrainTensor(h_post),
                                        asFTrainTensor(grad_residual),
                                        asFTrainTensor(grad_x),
                                        asFTrainTensor(grad_h_res),
                                        asFTrainTensor(grad_h_post),
                                        grad_bias_tensor ? &*grad_bias_tensor : nullptr};

    HPostBdaBwdPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainMHCHPostBdaBwdPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "h_post_bda_bwd: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainMHCHPostBdaBwdPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainMHCHPostBdaBwdPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<hipStream_t>(c10::cuda::CUDAStream(stream).stream()));
    return py::make_tuple(
        grad_residual, grad_x, grad_h_res, grad_h_post, grad_bias.defined() ? py::cast(grad_bias) : py::none());
}

std::vector<at::Tensor> projRmsFwd(const at::Tensor& x, const at::Tensor& weight, double eps) {
    FTRAIN_TORCH_REQUIRE(x.is_cuda(), "proj_rms_fwd: x must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(weight.is_cuda(), "proj_rms_fwd: weight must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(x.dim() == 2 && weight.dim() == 2,
                         "proj_rms_fwd: x must be (M,K) and weight (N,K), got %s and %s",
                         x.sizes(),
                         weight.sizes());
    FTRAIN_TORCH_REQUIRE(weight.device() == x.device(), "proj_rms_fwd: all operands must be on the same device");
    FTRAIN_TORCH_REQUIRE(isFloat(x) && isFloat(weight),
                         "proj_rms_fwd: unsupported floating tensor dtype, x %s and weight %s",
                         x.scalar_type(),
                         weight.scalar_type());

    const at::Device device  = x.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor proj = emptyOnCurrentDevice({x.size(0), weight.size(0)}, x.scalar_type());
    at::Tensor r    = emptyOnCurrentDevice({x.size(0), 1}, x.scalar_type());

    const FTrainMHCProjRmsFwdArgs args{
        asFTrainTensor(x), asFTrainTensor(weight), asFTrainTensor(proj), asFTrainTensor(r), static_cast<float>(eps)};

    ProjRmsFwdPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainMHCProjRmsFwdPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "proj_rms_fwd: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainMHCProjRmsFwdPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainMHCProjRmsFwdPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<hipStream_t>(c10::cuda::CUDAStream(stream).stream()));
    return {proj, r};
}

std::vector<at::Tensor> projRmsBwd(const at::Tensor& grad_proj, const at::Tensor& grad_r, const at::Tensor& x,
                                   const at::Tensor& weight, const at::Tensor& r, double eps) {
    FTRAIN_TORCH_REQUIRE(grad_proj.is_cuda(), "proj_rms_bwd: grad_proj must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(grad_r.is_cuda(), "proj_rms_bwd: grad_r must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(x.is_cuda(), "proj_rms_bwd: x must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(weight.is_cuda(), "proj_rms_bwd: weight must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(r.is_cuda(), "proj_rms_bwd: r must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(grad_proj.dim() == 2 && grad_r.dim() == 2 && x.dim() == 2 && weight.dim() == 2 && r.dim() == 2,
                         "proj_rms_bwd: grad_proj must be (M,N), grad_r (M,1), x (M,K), weight (N,K) and r (M,1), got "
                         "%s, %s, %s, %s and %s",
                         grad_proj.sizes(),
                         grad_r.sizes(),
                         x.sizes(),
                         weight.sizes(),
                         r.sizes());
    FTRAIN_TORCH_REQUIRE(grad_r.device() == grad_proj.device() && x.device() == grad_proj.device() &&
                             weight.device() == grad_proj.device() && r.device() == grad_proj.device(),
                         "proj_rms_bwd: all operands must be on the same device");
    FTRAIN_TORCH_REQUIRE(
        isFloat(grad_proj) && isFloat(grad_r) && isFloat(x) && isFloat(weight) && isFloat(r),
        "proj_rms_bwd: unsupported floating tensor dtype, grad_proj %s, grad_r %s, x %s, weight %s and " "r %s",
        grad_proj.scalar_type(),
        grad_r.scalar_type(),
        x.scalar_type(),
        weight.scalar_type(),
        r.scalar_type());

    const at::Device device  = grad_proj.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor grad_x      = emptyOnCurrentDevice(x.sizes(), x.scalar_type());
    at::Tensor grad_weight = emptyOnCurrentDevice(weight.sizes(), weight.scalar_type());

    const FTrainMHCProjRmsBwdArgs args{asFTrainTensor(grad_proj),
                                       asFTrainTensor(grad_r),
                                       asFTrainTensor(x),
                                       asFTrainTensor(weight),
                                       asFTrainTensor(r),
                                       asFTrainTensor(grad_x),
                                       asFTrainTensor(grad_weight),
                                       static_cast<float>(eps)};

    ProjRmsBwdPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainMHCProjRmsBwdPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "proj_rms_bwd: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainMHCProjRmsBwdPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainMHCProjRmsBwdPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<hipStream_t>(c10::cuda::CUDAStream(stream).stream()));
    return {grad_x, grad_weight};
}

bool usesUniformComputeHInputs(const at::Tensor& x, const at::Tensor& weight) {
    const at::ScalarType dtype = x.scalar_type();
    return dtype == weight.scalar_type() && (dtype == at::kBFloat16 || dtype == at::kHalf || dtype == at::kFloat);
}

// A contiguous view can still start at an element offset; it is materialized only when it cannot use the uniform
// projection's vector loads.
at::Tensor copyUnalignedComputeHInput(const at::Tensor& tensor) {
    return (reinterpret_cast<std::uintptr_t>(tensor.data_ptr()) & 15) != 0 ? tensor.clone() : at::Tensor{};
}

std::vector<at::Tensor> projRmsComputeHFwd(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& alpha_pre,
                                           const at::Tensor& alpha_post, const at::Tensor& alpha_res,
                                           const at::Tensor& bias, int64_t n, double eps, double compute_h_eps,
                                           bool save_fp32_projection) {
    FTRAIN_TORCH_REQUIRE(x.is_cuda(), "proj_rms_compute_h_fwd: x must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(weight.is_cuda(), "proj_rms_compute_h_fwd: weight must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(alpha_pre.is_cuda(), "proj_rms_compute_h_fwd: alpha_pre must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(alpha_post.is_cuda(), "proj_rms_compute_h_fwd: alpha_post must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(alpha_res.is_cuda(), "proj_rms_compute_h_fwd: alpha_res must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(bias.is_cuda(), "proj_rms_compute_h_fwd: bias must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(x.dim() == 2 && weight.dim() == 2,
                         "proj_rms_compute_h_fwd: x must be (M,K) and weight (N,K), got %s and %s",
                         x.sizes(),
                         weight.sizes());
    FTRAIN_TORCH_REQUIRE(weight.device() == x.device() && alpha_pre.device() == x.device() &&
                             alpha_post.device() == x.device() && alpha_res.device() == x.device() &&
                             bias.device() == x.device(),
                         "proj_rms_compute_h_fwd: all operands must be on the same device");
    FTRAIN_TORCH_REQUIRE(isFloat(x) && isFloat(weight),
                         "proj_rms_compute_h_fwd: unsupported floating tensor dtype, x %s and weight %s",
                         x.scalar_type(),
                         weight.scalar_type());
    FTRAIN_TORCH_REQUIRE(alpha_pre.scalar_type() == at::kFloat && alpha_post.scalar_type() == at::kFloat &&
                             alpha_res.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
                         "proj_rms_compute_h_fwd: unsupported tensor dtype combination: alpha_pre, alpha_post, "
                         "alpha_res " "and bias must be FP32");

    const at::Device device  = x.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    const int64_t rows = x.size(0), outputs = weight.size(0);
    // Mixed mapping parameters require promoted outputs and backward state.
    const at::ScalarType state_type = at::promote_types(x.scalar_type(), weight.scalar_type());
    at::Tensor h_pre                = emptyOnCurrentDevice({rows, n}, state_type);
    at::Tensor h_post               = emptyOnCurrentDevice({rows, n}, state_type);
    at::Tensor h_res                = emptyOnCurrentDevice({rows, outputs - 2 * n}, state_type);
    at::Tensor r                    = emptyOnCurrentDevice({rows, 1}, state_type);
    const at::ScalarType proj_type  = save_fp32_projection ? at::kFloat : state_type;
    at::Tensor proj                 = emptyOnCurrentDevice({rows, outputs}, proj_type);

    // One call on the given x and weight, the best Primitive of its Plan executed; a Plan of the Generic alone
    // has found no vector load for them.
    const auto invoke = [&](const at::Tensor& x_input, const at::Tensor& weight_input) {
        const FTrainMHCProjRmsComputeHFwdArgs args{asFTrainTensor(x_input),
                                                   asFTrainTensor(weight_input),
                                                   asFTrainTensor(alpha_pre),
                                                   asFTrainTensor(alpha_post),
                                                   asFTrainTensor(alpha_res),
                                                   asFTrainTensor(bias),
                                                   asFTrainTensor(h_pre),
                                                   asFTrainTensor(h_post),
                                                   asFTrainTensor(h_res),
                                                   asFTrainTensor(r),
                                                   asFTrainTensor(proj),
                                                   n,
                                                   static_cast<float>(eps),
                                                   static_cast<float>(compute_h_eps)};

        ProjRmsComputeHFwdPlan plan(args);

        uint32_t count = 0;
        FTRAIN_TORCH_CHECK_API(ftrainMHCProjRmsComputeHFwdPlanGetPrimsCount, plan.get(), &count);
        FTRAIN_TORCH_REQUIRE(count != 0, "proj_rms_compute_h_fwd: no primitive supports this call");
        uint32_t index    = count > 1 ? 1 : 0;
        uint64_t ws_bytes = 0;
        FTRAIN_TORCH_CHECK_API(ftrainMHCProjRmsComputeHFwdPlanGetPrimWs, plan.get(), index, &ws_bytes);

        at::Tensor workspace;
        void* workspace_ptr = nullptr;
        if (ws_bytes != 0) {
            workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
            workspace_ptr = workspace.data_ptr();
        }

        FTRAIN_TORCH_CHECK_API(ftrainMHCProjRmsComputeHFwdPlanExecutePrim,
                               plan.get(),
                               index,
                               workspace_ptr,
                               ws_bytes,
                               reinterpret_cast<hipStream_t>(c10::cuda::CUDAStream(stream).stream()));
        return count;
    };

    // With an FP32 projection and uniform inputs, x or weight off a 16-byte boundary goes into an aligned copy;
    // the offset paths that take long activations as they are are tried first.
    const bool can_stage =
        save_fp32_projection && usesUniformComputeHInputs(x, weight) &&
        ((reinterpret_cast<std::uintptr_t>(x.data_ptr()) | reinterpret_cast<std::uintptr_t>(weight.data_ptr())) & 15) !=
            0;
    const int64_t k             = x.size(1);
    const bool wide_offset_tail = outputs == 24 && rows > 1024 && rows <= 4096 && k > 8192 && k <= 8240 && k % 16 == 8;
    const bool native_v2_offset = [&] {
        // The scalar-staging V2 path offsets the cost of copying long activation matrices.
        if (!can_stage || x.scalar_type() == at::kFloat || rows < 8192 || outputs > 32 || k < 4096 || k % 16 != 0 ||
            (reinterpret_cast<std::uintptr_t>(x.data_ptr()) & 15) == 0) {
            return false;
        }
        return isArch(device, "gfx938") || (x.scalar_type() == at::kBFloat16 && isArch(device, "gfx936"));
    }();
    const bool try_offset =
        native_v2_offset ||
        (k >= 4096 && (x.scalar_type() == at::kFloat || (rows <= 1024 && k % 16 == 8) || wide_offset_tail));
    at::Tensor aligned_x, aligned_weight;
    const auto invoke_staged = [&] {
        aligned_x      = copyUnalignedComputeHInput(x);
        aligned_weight = copyUnalignedComputeHInput(weight);
        return invoke(aligned_x.defined() ? aligned_x : x, aligned_weight.defined() ? aligned_weight : weight);
    };
    if (can_stage && !try_offset) {
        invoke_staged();
    } else if (invoke(x, weight) == 1 && can_stage && try_offset) {
        invoke_staged();
    }
    return {h_pre, h_post, h_res, r, proj};
}

std::vector<at::Tensor> projRmsComputeHBwd(const at::Tensor& grad_h_pre, const at::Tensor& grad_h_post,
                                           const at::Tensor& grad_h_res, const at::Tensor& grad_r,
                                           const at::Tensor& h_pre, const at::Tensor& h_post, const at::Tensor& proj,
                                           const at::Tensor& r, const at::Tensor& x, const at::Tensor& weight,
                                           const at::Tensor& alpha_pre, const at::Tensor& alpha_post,
                                           const at::Tensor& alpha_res, int64_t n, double eps, double compute_h_eps) {
    FTRAIN_TORCH_REQUIRE(grad_h_pre.is_cuda(), "proj_rms_compute_h_bwd: grad_h_pre must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(grad_h_post.is_cuda(),
                         "proj_rms_compute_h_bwd: grad_h_post must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(grad_h_res.is_cuda(), "proj_rms_compute_h_bwd: grad_h_res must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(grad_r.is_cuda(), "proj_rms_compute_h_bwd: grad_r must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(h_pre.is_cuda(), "proj_rms_compute_h_bwd: h_pre must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(h_post.is_cuda(), "proj_rms_compute_h_bwd: h_post must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(proj.is_cuda(), "proj_rms_compute_h_bwd: proj must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(r.is_cuda(), "proj_rms_compute_h_bwd: r must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(x.is_cuda(), "proj_rms_compute_h_bwd: x must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(weight.is_cuda(), "proj_rms_compute_h_bwd: weight must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(alpha_pre.is_cuda(), "proj_rms_compute_h_bwd: alpha_pre must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(alpha_post.is_cuda(), "proj_rms_compute_h_bwd: alpha_post must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(alpha_res.is_cuda(), "proj_rms_compute_h_bwd: alpha_res must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(x.dim() == 2 && weight.dim() == 2,
                         "proj_rms_compute_h_bwd: x must be (M,K) and weight (N,K), got %s and %s",
                         x.sizes(),
                         weight.sizes());
    FTRAIN_TORCH_REQUIRE(grad_h_post.device() == grad_h_pre.device() && grad_h_res.device() == grad_h_pre.device() &&
                             grad_r.device() == grad_h_pre.device() && h_pre.device() == grad_h_pre.device() &&
                             h_post.device() == grad_h_pre.device() && proj.device() == grad_h_pre.device() &&
                             r.device() == grad_h_pre.device() && x.device() == grad_h_pre.device() &&
                             weight.device() == grad_h_pre.device() && alpha_pre.device() == grad_h_pre.device() &&
                             alpha_post.device() == grad_h_pre.device() && alpha_res.device() == grad_h_pre.device(),
                         "proj_rms_compute_h_bwd: all operands must be on the same device");
    FTRAIN_TORCH_REQUIRE(isFloat(grad_h_pre) && isFloat(grad_h_post) && isFloat(grad_h_res) && isFloat(grad_r) &&
                             isFloat(h_pre) && isFloat(h_post) && isFloat(proj) && isFloat(r) && isFloat(x) &&
                             isFloat(weight),
                         "proj_rms_compute_h_bwd: unsupported floating tensor dtype among the gradients, the saved "
                         "state, x and weight");
    FTRAIN_TORCH_REQUIRE(alpha_pre.scalar_type() == at::kFloat && alpha_post.scalar_type() == at::kFloat &&
                             alpha_res.scalar_type() == at::kFloat,
                         "proj_rms_compute_h_bwd: unsupported tensor dtype combination: alpha_pre, alpha_post and "
                         "alpha_res must be FP32");

    const at::Device device  = grad_h_pre.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor grad_x      = emptyOnCurrentDevice(x.sizes(), x.scalar_type());
    at::Tensor grad_weight = emptyOnCurrentDevice(weight.sizes(), weight.scalar_type());
    at::Tensor grad_alpha  = emptyOnCurrentDevice({3}, at::kFloat);
    at::Tensor grad_bias   = emptyOnCurrentDevice({weight.size(0)}, at::kFloat);

    // With an FP32 projection and uniform inputs, x or weight off a 16-byte boundary goes into an aligned copy,
    // unless the native full-K path takes them as they are.
    const auto use_native_offset = [&] {
        const int64_t k = x.size(1), outputs = weight.size(0);
        const bool native_full_k      = x.scalar_type() == at::kFloat && k % 256 == 0;
        const bool separate_gradients = x.size(0) >= 64 && outputs >= 16 && k % 8 == 0 && k % 256 != 0;
        if (k < 4096 || outputs > 32 || (!native_full_k && !separate_gradients) ||
            ((reinterpret_cast<std::uintptr_t>(x.data_ptr()) | reinterpret_cast<std::uintptr_t>(weight.data_ptr())) &
             15) == 0) {
            return false;
        }
        return isArch(device, "gfx938");
    };
    at::Tensor aligned_x, aligned_weight;
    if (proj.scalar_type() == at::kFloat && usesUniformComputeHInputs(x, weight) && !use_native_offset()) {
        aligned_x      = copyUnalignedComputeHInput(x);
        aligned_weight = copyUnalignedComputeHInput(weight);
    }
    const at::Tensor& x_input      = aligned_x.defined() ? aligned_x : x;
    const at::Tensor& weight_input = aligned_weight.defined() ? aligned_weight : weight;

    const FTrainMHCProjRmsComputeHBwdArgs args{asFTrainTensor(grad_h_pre),  asFTrainTensor(grad_h_post),
                                               asFTrainTensor(grad_h_res),  asFTrainTensor(grad_r),
                                               asFTrainTensor(h_pre),       asFTrainTensor(h_post),
                                               asFTrainTensor(proj),        asFTrainTensor(r),
                                               asFTrainTensor(x_input),     asFTrainTensor(weight_input),
                                               asFTrainTensor(alpha_pre),   asFTrainTensor(alpha_post),
                                               asFTrainTensor(alpha_res),   asFTrainTensor(grad_x),
                                               asFTrainTensor(grad_weight), asFTrainTensor(grad_alpha),
                                               asFTrainTensor(grad_bias),   n,
                                               static_cast<float>(eps),     static_cast<float>(compute_h_eps)};

    ProjRmsComputeHBwdPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainMHCProjRmsComputeHBwdPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "proj_rms_compute_h_bwd: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainMHCProjRmsComputeHBwdPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainMHCProjRmsComputeHBwdPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<hipStream_t>(c10::cuda::CUDAStream(stream).stream()));
    return {grad_x, grad_weight, grad_alpha, grad_bias};
}

std::vector<at::Tensor> sinkhornFwd(const at::Tensor& logits, int64_t num_iterations, double eps) {
    FTRAIN_TORCH_REQUIRE(logits.is_cuda(), "sinkhorn_fwd: logits must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(logits.dim() >= 2 && logits.size(-1) > 0,
                         "sinkhorn_fwd: logits must be matrices with a positive width, got %s",
                         logits.sizes());
    FTRAIN_TORCH_REQUIRE(
        isFloat(logits), "sinkhorn_fwd: unsupported floating tensor dtype, logits %s", logits.scalar_type());

    const at::Device device  = logits.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    const int64_t size  = logits.size(-1);
    const int64_t batch = logits.numel() / size / size;
    at::Tensor output   = emptyOnCurrentDevice(logits.sizes(), logits.scalar_type());
    at::Tensor m_init   = emptyOnCurrentDevice({batch, size, size}, at::kFloat);

    const FTrainMHCSinkhornFwdArgs args{asFTrainTensor(logits),
                                        asFTrainTensor(output),
                                        asFTrainTensor(m_init),
                                        num_iterations,
                                        static_cast<float>(eps)};

    SinkhornFwdPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainMHCSinkhornFwdPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "sinkhorn_fwd: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainMHCSinkhornFwdPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainMHCSinkhornFwdPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<hipStream_t>(c10::cuda::CUDAStream(stream).stream()));
    return {output, m_init};
}

at::Tensor sinkhornBwd(const at::Tensor& grad_output, const at::Tensor& m_init, int64_t num_iterations, double eps) {
    FTRAIN_TORCH_REQUIRE(grad_output.is_cuda(), "sinkhorn_bwd: grad_output must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(m_init.is_cuda(), "sinkhorn_bwd: m_init must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(m_init.device() == grad_output.device(),
                         "sinkhorn_bwd: all operands must be on the same device");
    FTRAIN_TORCH_REQUIRE(
        m_init.scalar_type() == at::kFloat, "sinkhorn_bwd: m_init must be FP32, got %s", m_init.scalar_type());
    FTRAIN_TORCH_REQUIRE(isFloat(grad_output),
                         "sinkhorn_bwd: unsupported floating tensor dtype, grad_output %s",
                         grad_output.scalar_type());

    const at::Device device  = grad_output.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor grad_logits = emptyOnCurrentDevice(grad_output.sizes(), grad_output.scalar_type());

    const FTrainMHCSinkhornBwdArgs args{asFTrainTensor(grad_output),
                                        asFTrainTensor(m_init),
                                        asFTrainTensor(grad_logits),
                                        num_iterations,
                                        static_cast<float>(eps)};

    SinkhornBwdPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainMHCSinkhornBwdPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "sinkhorn_bwd: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainMHCSinkhornBwdPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainMHCSinkhornBwdPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<hipStream_t>(c10::cuda::CUDAStream(stream).stream()));
    return grad_logits;
}

}  // namespace

void bindMHC(py::module_& module) {
    py::module_ mhc = module.def_submodule("mhc", "Manifold-Constrained Hyper-Connections.");
    mhc.def("h_aggregate_bwd",
            &hAggregateBwd,
            "Aggregation backward",
            py::arg("grad_aggregated"),
            py::arg("x"),
            py::arg("h_pre"));
    mhc.def("h_aggregate_fwd",
            &hAggregateFwd,
            "Weighted n-stream aggregation",
            py::arg("x"),
            py::arg("h_pre"),
            py::arg("out") = py::none());
    mhc.def("h_post_bda_bwd", &hPostBdaBwd,
            "h_post_bda backward; the bias gradient is produced only when asked for, or as the stored x's type when "
            "the bias comes from it",
            py::arg("grad_output"), py::arg("residual"), py::arg("x"), py::arg("h_res"), py::arg("h_post"),
            py::arg("bias") = py::none(), py::arg("want_bias_gradient") = true, py::arg("bias_from_stored_x") = false);
    mhc.def("h_post_bda_fwd",
            &hPostBdaFwd,
            "h_res^T @ residual + h_post * (x + bias)",
            py::arg("h_res"),
            py::arg("residual"),
            py::arg("h_post"),
            py::arg("x"),
            py::arg("bias") = py::none());
    mhc.def("proj_rms_bwd",
            &projRmsBwd,
            "Projection and RMS backward",
            py::arg("grad_proj"),
            py::arg("grad_r"),
            py::arg("x"),
            py::arg("weight"),
            py::arg("r"),
            py::arg("eps") = 1e-6);
    mhc.def("proj_rms_compute_h_bwd",
            &projRmsComputeHBwd,
            "compute_h backward: projection, weight, scalar, and bias gradients",
            py::arg("grad_h_pre"),
            py::arg("grad_h_post"),
            py::arg("grad_h_res"),
            py::arg("grad_r"),
            py::arg("h_pre"),
            py::arg("h_post"),
            py::arg("proj"),
            py::arg("r"),
            py::arg("x"),
            py::arg("weight"),
            py::arg("alpha_pre"),
            py::arg("alpha_post"),
            py::arg("alpha_res"),
            py::arg("n"),
            py::arg("eps")           = 1e-6,
            py::arg("compute_h_eps") = 1e-6);
    mhc.def("proj_rms_compute_h_fwd",
            &projRmsComputeHFwd,
            "Projection, RMS factor, and mHC activation split",
            py::arg("x"),
            py::arg("weight"),
            py::arg("alpha_pre"),
            py::arg("alpha_post"),
            py::arg("alpha_res"),
            py::arg("bias"),
            py::arg("n"),
            py::arg("eps")           = 1e-6,
            py::arg("compute_h_eps") = 1e-6,
            py::kw_only(),
            py::arg("save_fp32_projection") = false);
    mhc.def("proj_rms_fwd",
            &projRmsFwd,
            "Fused projection plus RMS factor",
            py::arg("x"),
            py::arg("weight"),
            py::arg("eps") = 1e-6);
    mhc.def("sinkhorn_bwd",
            &sinkhornBwd,
            "Sinkhorn-Knopp backward",
            py::arg("grad_output"),
            py::arg("m_init"),
            py::arg("num_iterations"),
            py::arg("eps") = 1e-6);
    mhc.def("sinkhorn_fwd",
            &sinkhornFwd,
            "Sinkhorn-Knopp projection plus its FP32 backward state",
            py::arg("logits"),
            py::arg("num_iterations"),
            py::arg("eps") = 1e-6);
}
