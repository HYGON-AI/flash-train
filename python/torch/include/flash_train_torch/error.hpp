// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FLASH_TRAIN_TORCH_ERROR_HPP
#define FLASH_TRAIN_TORCH_ERROR_HPP

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

#include <pybind11/pybind11.h>

#include <flash_train/common.h>

#define FTRAIN_TORCH_REQUIRE(condition, ...)                                                                   \
    do {                                                                                                       \
        if (!(condition)) { ::ftrain_torch::error::detail::throwError<::pybind11::value_error>(__VA_ARGS__); } \
    } while (false)

#define FTRAIN_TORCH_THROW(...) \
    do { ::ftrain_torch::error::detail::throwError<::std::runtime_error>(__VA_ARGS__); } while (false)

#define FTRAIN_TORCH_CHECK_API(callee, ...)                                                                  \
    do {                                                                                                     \
        const FTrainStatus ftrain_status_ = callee(__VA_ARGS__);                                             \
        if (ftrain_status_ != FTRAIN_STATUS_SUCCESS) {                                                       \
            FTRAIN_TORCH_THROW(                                                                              \
                "%s: %s failed (status %d): %s", __func__, #callee, ftrain_status_, ftrainGetLastMessage()); \
        }                                                                                                    \
    } while (false)

namespace ftrain_torch {

namespace py = pybind11;

// Bounded arena for rendering custom types as text. Consecutive writes concatenate in order and
// data() is always a terminated string; ends() closes the current string so that the next write
// starts a new one. Overflow truncates.
class ErrorBuffer final {
  public:
    static constexpr std::size_t kCapacity = 2048;
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 2, 3)))
#endif
    void appendFormat(const char* pattern, ...) noexcept;
    void clear() noexcept {
        size_    = 0;
        data_[0] = '\0';
    }
    void appendStr(std::string_view text) noexcept;
    const char* data() const noexcept { return data_.data(); }
    std::size_t size() const noexcept { return size_; }
    void ends() noexcept {
        if (size_ < kCapacity) {
            data_[size_]  = '\0';
            size_        += 1;
        }
    }

  private:
    std::array<char, kCapacity> data_{};
    std::size_t size_ = 0;
};

// How to make a type render at "%s":
//   void toErrorText(ftrain_torch::ErrorBuffer& out, const MyType& value);
// A throwing overload renders its argument as "[format_error]".

// Renders pattern with arguments into out as one message that ends with "...[truncated]"
// when it does not fit the ErrorBuffer. With no argument the pattern is plain text. Neither
// pattern nor arguments may point into out.
template<typename... Arguments>
void genMessage(ErrorBuffer& out, const char* pattern, const Arguments&... arguments) noexcept;

namespace error {
namespace detail {

// Throws Exception with the message genMessage renders from pattern and arguments.
template<typename Exception, typename... Arguments>
[[noreturn]] void throwError(const char* pattern, const Arguments&... arguments);

// Types with a toErrorText overload render here before the printf call, each at its own offset of the
// arena.
template<typename Type>
auto parseArg(ErrorBuffer& rendered, const Type& value) noexcept;

// Copies text into out; when text is too long to be followed by the marker, it is cut and the
// marker "...[truncated]" follows.
void toMessage(ErrorBuffer& out, const ErrorBuffer& text) noexcept;

// Overload resolution prefers this one to any toErrorText that needs a conversion, so the trait below
// accepts an exact overload only, wherever a call would find it.
struct NoText {};
template<typename T>
NoText toErrorText(ErrorBuffer&, const T&);

template<typename T, typename = void>
struct HasToErrorText : std::false_type {};

template<typename T>
struct HasToErrorText<T, std::enable_if_t<std::is_same_v<
                             decltype(toErrorText(std::declval<ErrorBuffer&>(), std::declval<const T&>())), void>>>
    : std::true_type {};

template<typename Type>
auto parseArg(ErrorBuffer& rendered, const Type& value) noexcept {
    if constexpr (HasToErrorText<Type>::value) {
        const std::size_t begin = rendered.size();
        if (begin == ErrorBuffer::kCapacity) { return ""; }
        try {
            toErrorText(rendered, value);
        }
        catch (...) {
            return "[format_error]";
        }
        rendered.ends();
        return rendered.data() + begin;
    } else if constexpr (std::is_arithmetic_v<Type> || std::is_enum_v<Type> || std::is_pointer_v<Type> ||
                         std::is_convertible_v<Type, const char*>) {
        return value;
    } else {
        static_assert(sizeof(Type) == 0,
                      "torch bindings: type is not formattable. Pass text as const char* or overload "
                      "toErrorText(ftrain_torch::ErrorBuffer&, const T&) next to the type");
    }
}

template<typename Exception, typename... Arguments>
[[noreturn]] void throwError(const char* pattern, const Arguments&... arguments) {
    ErrorBuffer message;
    genMessage(message, pattern, arguments...);
    throw Exception(message.data());
}

}  // namespace detail

}  // namespace error

template<typename... Arguments>
void genMessage(ErrorBuffer& out, const char* pattern, const Arguments&... arguments) noexcept {
    ErrorBuffer text;
    if constexpr (sizeof...(Arguments) == 0) {
        if (pattern != nullptr) { text.appendStr(pattern); }
    } else {
        out.clear();
        text.appendFormat(pattern, error::detail::parseArg(out, arguments)...);
    }
    out.clear();
    error::detail::toMessage(out, text);
}

}  // namespace ftrain_torch

#endif
