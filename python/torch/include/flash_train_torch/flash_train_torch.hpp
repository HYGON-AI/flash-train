// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FLASH_TRAIN_TORCH_HPP
#define FLASH_TRAIN_TORCH_HPP

#include <cstdint>
#include <optional>
#include <string>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <ATen/EmptyTensor.h>
#include <ATen/detail/CUDAHooksInterface.h>
#include <c10/hip/HIPStream.h>
#include <torch/extension.h>

#include <flash_train/common.h>

#include "flash_train_torch/error.hpp"

namespace ftrain_torch {

namespace py = pybind11;

class DeviceGuard final {
  public:
    explicit DeviceGuard(int device) {
        if (hipGetDevice(&previous_) != hipSuccess || (previous_ != device && hipSetDevice(device) != hipSuccess)) {
            FTRAIN_TORCH_THROW("Cannot select the HIP device");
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

// The current device's gcnArchName up to its first ':', such as "gfx938": the name the SDK's support rules
// go by.
inline std::string currentDeviceArch() {
    int device = 0;
    hipDeviceProp_t properties{};
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&properties, device) != hipSuccess) {
        FTRAIN_TORCH_THROW("Cannot read the HIP device");
    }
    const std::string name = properties.gcnArchName;
    return name.substr(0, name.find(':'));
}

// A torch tensor without elements has a null data pointer while the SDK requires every tensor's memory to be
// non-null: such tensors get this never-read allocation instead.
inline void* emptyTensorStandIn() {
    static const hipDeviceptr_t memory = [] {
        hipDeviceptr_t allocated = nullptr;
        if (hipMalloc(&allocated, 256) != hipSuccess) {
            FTRAIN_TORCH_THROW("Cannot allocate the stand-in memory of the empty tensors");
        }
        return allocated;
    }();
    return memory;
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

inline at::Tensor emptyOnCurrentDevice(at::IntArrayRef shape, at::ScalarType dtype) {
    return at::detail::empty_generic(shape,
                                     at::detail::getCUDAHooks().getCUDADeviceAllocator(),
                                     c10::DispatchKeySet(c10::DispatchKey::CUDA),
                                     dtype,
                                     std::nullopt);
}

inline FTrainDataType asFTrainDataType(at::ScalarType type) {
    switch (type) {
        case at::kBFloat16: return FTRAIN_DATA_TYPE_BF16;
        case at::kHalf: return FTRAIN_DATA_TYPE_FP16;
        case at::kFloat: return FTRAIN_DATA_TYPE_FP32;
        case at::kDouble: return FTRAIN_DATA_TYPE_FP64;
        case at::kChar: return FTRAIN_DATA_TYPE_INT8;
        case at::kShort: return FTRAIN_DATA_TYPE_INT16;
        case at::kInt: return FTRAIN_DATA_TYPE_INT32;
        case at::kLong: return FTRAIN_DATA_TYPE_INT64;
        case at::kBool: return FTRAIN_DATA_TYPE_UINT8;
        case at::kByte: return FTRAIN_DATA_TYPE_UINT8;
        case at::kUInt16: return FTRAIN_DATA_TYPE_UINT16;
        case at::kUInt32: return FTRAIN_DATA_TYPE_UINT32;
        case at::kUInt64: return FTRAIN_DATA_TYPE_UINT64;
        default: FTRAIN_TORCH_THROW("torch bindings met a dtype they cannot describe");
    }
}

inline void toErrorText(ErrorBuffer& out, const at::ScalarType& type) {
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

inline void toErrorText(ErrorBuffer& out, const at::IntArrayRef& shape) {
    out.appendStr("(");
    for (size_t index = 0; index < shape.size(); ++index) {
        if (index != 0) { out.appendStr(", "); }
        out.appendFormat("%ld", shape[index]);
    }
    out.appendStr(shape.size() == 1 ? ",)" : ")");
}

}  // namespace ftrain_torch

#endif
