// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FLASH_TRAIN_TORCH_HPP
#define FLASH_TRAIN_TORCH_HPP

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <ATen/EmptyTensor.h>
#include <ATen/detail/CUDAHooksInterface.h>
#include <c10/hip/HIPStream.h>
#include <torch/extension.h>

#include <flash_train/flash_train.h>

// The SDK header does not declare the tensor the SDK takes yet; remove this block once it does.
extern "C" {

enum { FTRAIN_TENSOR_MAX_DIMS = 8 };

typedef FTrainNumericType FTrainDataType;

typedef struct {
    void* memory;
    int64_t dims[FTRAIN_TENSOR_MAX_DIMS];
    int64_t strides[FTRAIN_TENSOR_MAX_DIMS];
    uint32_t num_dims;
    FTrainDataType data_type;
    bool is_contiguous;
} FTrainTensor;

}  // extern "C"

#define REQUIRE(condition, ...)                                             \
    do {                                                                    \
        if (!(condition)) { ::ftrain_torch::throwValueError(__VA_ARGS__); } \
    } while (false)

#define CHECK_FTRAIN(callee, ...)                                           \
    do {                                                                    \
        const FTrainStatus ftrain_status_ = callee(__VA_ARGS__);            \
        if (ftrain_status_ != FTRAIN_STATUS_SUCCESS) {                      \
            ::ftrain_torch::throwFtrain(__func__, #callee, ftrain_status_); \
        }                                                                   \
    } while (false)

namespace ftrain_torch {

namespace py = pybind11;

class DeviceGuard final {
  public:
    explicit DeviceGuard(int device) {
        if (hipGetDevice(&previous_) != hipSuccess || (previous_ != device && hipSetDevice(device) != hipSuccess)) {
            throw std::runtime_error("Cannot select the HIP device");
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

inline std::string toErrorTxt(const at::IntArrayRef& shape) {
    std::string result = "(";
    for (size_t index = 0; index < shape.size(); ++index) {
        result += (index == 0 ? "" : ", ") + std::to_string(shape[index]);
    }
    return result + (shape.size() == 1 ? ",)" : ")");
}

inline std::string dtypeName(at::ScalarType type) {
    switch (type) {
        case at::kFloat: return "FP32";
        case at::kHalf: return "FP16";
        case at::kBFloat16: return "BF16";
        case at::kDouble: return "FP64";
        case at::kInt: return "int32";
        case at::kLong: return "int64";
        case at::kBool: return "bool";
        case at::kByte: return "uint8";
        default: return "torch dtype " + std::to_string(static_cast<int>(type));
    }
}

inline std::string toErrorTxt(const at::Tensor& tensor) {
    if (!tensor.defined()) { return "None"; }
    if (tensor.is_nested()) {
        return "a nested " + dtypeName(tensor.scalar_type()) + " tensor on " + tensor.device().str();
    }
    const std::string text = "a " + std::string(tensor.layout() == at::kStrided ? "" : "non-strided ") +
                             dtypeName(tensor.scalar_type()) + " tensor of shape " + toErrorTxt(tensor.sizes());
    if (tensor.layout() != at::kStrided) { return text + " on " + tensor.device().str(); }
    return text + (tensor.is_contiguous() ? "" : " with strides " + toErrorTxt(tensor.strides())) + " on " +
           tensor.device().str();
}

inline std::string toErrorTxt(const at::Device& device) { return device.str(); }

// A type has error text only when an overload is exactly std::string toErrorTxt(const T&); taking
// the address of the overload set admits no conversion.
template<typename T>
std::true_type takesExactly(std::string (*)(const T&));

template<typename T, typename = void>
struct HasToErrorText : std::false_type {};

template<typename T>
struct HasToErrorText<T, std::void_t<decltype(takesExactly<T>(toErrorTxt))>> : std::true_type {};

#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 1, 2)))
#endif
inline std::string formatPattern(const char* pattern, ...) {
    va_list args;
    va_start(args, pattern);
    va_list probe;
    va_copy(probe, args);
    const int size = std::vsnprintf(nullptr, 0, pattern, probe);
    va_end(probe);
    std::string result(size > 0 ? static_cast<size_t>(size) : 0, '\0');
    if (size > 0) { std::vsnprintf(result.data(), static_cast<size_t>(size) + 1, pattern, args); }
    va_end(args);
    return result;
}

// Types with a toErrorTxt overload render here before the printf call; a deque keeps each
// entry in place while the others are added.
template<typename Type>
auto parseArg(std::deque<std::string>& rendered, const Type& value) {
    if constexpr (HasToErrorText<Type>::value) {
        return rendered.emplace_back(toErrorTxt(value)).c_str();
    } else if constexpr (std::is_arithmetic_v<Type> || std::is_enum_v<Type> || std::is_pointer_v<Type> ||
                         std::is_convertible_v<Type, const char*>) {
        return value;
    } else {
        static_assert(sizeof(Type) == 0,
                      "torch bindings: type is not formattable. Pass text as const char* or overload "
                      "toErrorTxt(const T&) next to the type, returning std::string");
    }
}

template<typename... Arguments>
std::string format(const char* pattern, const Arguments&... arguments) {
    if constexpr (sizeof...(Arguments) == 0) {
        return pattern;
    } else {
        std::deque<std::string> rendered;
        return formatPattern(pattern, parseArg(rendered, arguments)...);
    }
}

[[noreturn]] inline void throwFtrain(const char* caller, const char* callee, FTrainStatus status) {
    throw std::runtime_error(format("%s: %s failed (status %d): %s", caller, callee, status, ftrainGetLastMessage()));
}

template<typename... Arguments>
[[noreturn]] void throwValueError(const char* pattern, const Arguments&... arguments) {
    throw py::value_error(format(pattern, arguments...));
}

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
        default: throw std::runtime_error("torch bindings met a dtype they cannot describe");
    }
}

inline FTrainTensor asFTrainTensor(const at::Tensor& tensor) {
    REQUIRE(!tensor.is_nested(), "torch bindings met a nested tensor");
    REQUIRE(tensor.layout() == at::kStrided, "torch bindings met a tensor whose layout is not strided");
    REQUIRE(tensor.dim() <= FTRAIN_TENSOR_MAX_DIMS,
            "torch bindings met a tensor of rank %ld above %d, of shape %s",
            tensor.dim(),
            FTRAIN_TENSOR_MAX_DIMS,
            tensor.sizes());
    FTrainTensor result{};
    result.memory        = tensor.data_ptr();
    result.num_dims      = static_cast<uint32_t>(tensor.dim());
    result.data_type     = asFTrainDataType(tensor.scalar_type());
    result.is_contiguous = tensor.is_contiguous();
    for (int64_t index = 0; index < tensor.dim(); ++index) {
        result.dims[index]    = tensor.size(index);
        result.strides[index] = tensor.stride(index);
    }
    return result;
}

template<typename Handle, typename Args, auto Create, auto Destroy>
class Plan final {
  public:
    explicit Plan(const Args& args) { CHECK_FTRAIN(Create, &handle_, &args); }
    Plan(const Plan&)            = delete;
    Plan& operator=(const Plan&) = delete;
    ~Plan() { static_cast<void>(Destroy(handle_)); }

    Handle get() const { return handle_; }

  private:
    Handle handle_ = nullptr;
};

}  // namespace ftrain_torch

#endif
