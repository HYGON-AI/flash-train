// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FLASH_TRAIN_TORCH_HPP
#define FLASH_TRAIN_TORCH_HPP

#include <cstdint>
#include <optional>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <ATen/EmptyTensor.h>
#include <ATen/detail/CUDAHooksInterface.h>
#include <c10/hip/HIPStream.h>
#include <torch/extension.h>

#include <flash_train/flash_train.h>

#include "flash_train_torch/error.hpp"

// The SDK header does not declare the tensor the SDK takes yet; remove this block once it does.
extern "C" {

enum { FTRAIN_TENSOR_MAX_DIMS = 8 };

typedef FTrainNumericType FTrainDataType;

typedef struct {
    void* memory;
    uint32_t dims[FTRAIN_TENSOR_MAX_DIMS];
    FTrainDataType data_type;
    uint8_t num_dims;
} FTrainTensor;

}  // extern "C"

namespace ftrain_torch {

namespace py = pybind11;

class DeviceGuard final {
  public:
    explicit DeviceGuard(int device) {
        if (hipGetDevice(&previous_) != hipSuccess || (previous_ != device && hipSetDevice(device) != hipSuccess)) {
            FTRAIN_TORCH_RUNTIME_ERROR("Cannot select the HIP device");
        }
        current_ = device;
    }
    ~DeviceGuard() {
        if (previous_ != current_) { static_cast<void>(hipSetDevice(previous_)); }
    }

  private:
    int previous_ = 0;
    int current_  = 0;
};

namespace error {

inline void toErrorText(Buffer& out, const at::ScalarType& type) {
    switch (type) {
        case at::kFloat: out.appendStr("FP32"); break;
        case at::kHalf: out.appendStr("FP16"); break;
        case at::kBFloat16: out.appendStr("BF16"); break;
        case at::kDouble: out.appendStr("FP64"); break;
        case at::kInt: out.appendStr("int32"); break;
        case at::kLong: out.appendStr("int64"); break;
        case at::kBool: out.appendStr("bool"); break;
        case at::kByte: out.appendStr("uint8"); break;
        default: out.appendFormat("torch dtype %d", static_cast<int>(type)); break;
    }
}

inline void toErrorText(Buffer& out, const at::IntArrayRef& shape) {
    out.appendStr("(");
    for (size_t index = 0; index < shape.size(); ++index) {
        if (index != 0) { out.appendStr(", "); }
        out.appendFormat("%ld", shape[index]);
    }
    out.appendStr(shape.size() == 1 ? ",)" : ")");
}

}  // namespace error

inline at::Tensor emptyOnCurrentDevice(at::IntArrayRef shape, at::ScalarType dtype) {
    return at::detail::empty_generic(shape,
                                     at::detail::getCUDAHooks().getCUDADeviceAllocator(),
                                     c10::DispatchKeySet(c10::DispatchKey::CUDA),
                                     dtype,
                                     std::nullopt);
}

inline FTrainDataType asFTrainDataType(at::ScalarType type) {
    switch (type) {
        case at::kBFloat16: return FTRAIN_NUMERIC_TYPE_BF16;
        case at::kHalf: return FTRAIN_NUMERIC_TYPE_FP16;
        case at::kFloat: return FTRAIN_NUMERIC_TYPE_FP32;
        case at::kDouble: return FTRAIN_NUMERIC_TYPE_FP64;
        case at::kChar: return FTRAIN_NUMERIC_TYPE_INT8;
        case at::kShort: return FTRAIN_NUMERIC_TYPE_INT16;
        case at::kInt: return FTRAIN_NUMERIC_TYPE_INT32;
        case at::kLong: return FTRAIN_NUMERIC_TYPE_INT64;
        case at::kBool: return FTRAIN_NUMERIC_TYPE_UINT8;
        case at::kByte: return FTRAIN_NUMERIC_TYPE_UINT8;
        case at::kUInt16: return FTRAIN_NUMERIC_TYPE_UINT16;
        case at::kUInt32: return FTRAIN_NUMERIC_TYPE_UINT32;
        case at::kUInt64: return FTRAIN_NUMERIC_TYPE_UINT64;
        default: FTRAIN_TORCH_RUNTIME_ERROR("torch bindings met a dtype they cannot describe");
    }
}

template<typename Handle, typename Args, auto Create, auto Destroy>
class Plan final {
  public:
    explicit Plan(const Args& args) { FTRAIN_TORCH_CHECK_API(Create, &handle_, &args); }
    Plan(const Plan&)            = delete;
    Plan& operator=(const Plan&) = delete;
    ~Plan() { static_cast<void>(Destroy(handle_)); }

    Handle get() const { return handle_; }

  private:
    Handle handle_ = nullptr;
};

}  // namespace ftrain_torch

#endif
