// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_ERROR_HPP_
#define FTRAIN_ERROR_HPP_

#include <array>
#include <cstddef>
#include <exception>
#include <string_view>
#include <type_traits>
#include <utility>

#include "flash_train/common.h"

// Throws Exception with status and the message makeErrorMessage renders from pattern and arguments.
#define FTRAIN_THROW(status, ...) ::ftrain::error::detail::throwError<status>(__VA_ARGS__)

// Throws Exception with status and the message makeErrorMessage renders from pattern and arguments
// when condition is false.
#define FTRAIN_REQUIRE(condition, status, ...)                   \
    do {                                                         \
        if (!(condition)) { FTRAIN_THROW(status, __VA_ARGS__); } \
    } while (false)

// Calls callee, a DTK runtime function that returns hipError_t, with the given arguments and
// throws Exception with FTRAIN_STATUS_INTERNAL_ERROR and the HIP error text when the result is
// not hipSuccess.
#define FTRAIN_CHECK_HIP(callee, ...)                              \
    do {                                                           \
        const hipError_t ftrain_hip_status_ = callee(__VA_ARGS__); \
        if (ftrain_hip_status_ != hipSuccess) {                    \
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,             \
                         "%s: %s failed: %s",                      \
                         __func__,                                 \
                         #callee,                                  \
                         hipGetErrorString(ftrain_hip_status_));   \
        }                                                          \
    } while (false)

namespace ftrain {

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

// A status code plus a diagnostic message stored inside the object (at most
// 2047 characters). A successful Result always has an empty message; the
// message is always null-terminated. Copies are independent.
struct Result final {
    Result() noexcept = default;

    // Stores status and a copy of message's text. A success status stores an empty message.
    Result(FTrainStatus status, const ErrorBuffer& message) noexcept;

    void clear() noexcept { set(FTRAIN_STATUS_SUCCESS, nullptr); }

    // Stores status and copies message into this Result as plain text (percent signs are
    // literal) in place of what it held. A success status or null message stores an empty
    // message; otherwise message must be null-terminated. Text longer than the capacity is
    // truncated.
    void set(FTrainStatus status, const char* message) noexcept;

    bool isSuccess() const noexcept { return status_ == FTRAIN_STATUS_SUCCESS; }

    FTrainStatus getStatus() const noexcept { return status_; }

    // Returns this Result's message: always non-null and null-terminated. The
    // pointer stays valid until this Result is modified or destroyed.
    const char* getMessage() const noexcept { return message_.data(); }

  private:
    FTrainStatus status_{FTRAIN_STATUS_SUCCESS};
    ErrorBuffer message_{};
};

// How to make a type render at "%s":
//   void toErrorText(ftrain::ErrorBuffer& out, const MyType& value);
// A throwing overload renders its argument as "[format_error]".

// Renders pattern with arguments as one message that ends with "...[truncated]"
// when it does not fit the ErrorBuffer. With no argument the pattern is plain text.
template<typename... Arguments>
ErrorBuffer makeErrorMessage(const char* pattern, const Arguments&... arguments) noexcept;

// Returns status with the message makeErrorMessage renders from pattern and arguments.
template<typename... Arguments>
Result makeResult(FTrainStatus status, const char* pattern, const Arguments&... arguments) noexcept;

// An exception carrying a non-success Result; what() returns that Result's
// message. Constructing an Exception with FTRAIN_STATUS_SUCCESS instead stores
// FTRAIN_STATUS_INTERNAL_ERROR with the message "Exception cannot be
// constructed with FTRAIN_STATUS_SUCCESS".
class Exception final : public std::exception {
  public:
    // Stores a copy of result.
    explicit Exception(const Result& result) noexcept;

    // Stores status and the message makeResult renders from pattern and arguments.
    template<typename... Arguments>
    Exception(FTrainStatus status, const char* pattern, const Arguments&... arguments) noexcept
        : Exception(makeResult(status, pattern, arguments...)) {}

    // Returns the stored Result; the reference stays valid for this
    // exception's lifetime.
    const Result& getResult() const noexcept { return result_; }

    const char* what() const noexcept override { return result_.getMessage(); }

  private:
    Result result_;
};

namespace error {
namespace detail {

// Throws Exception with kStatus and the message makeErrorMessage renders from pattern and arguments.
template<FTrainStatus kStatus, typename... Arguments>
[[noreturn]] void throwError(const char* pattern, const Arguments&... arguments);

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

// Types with a toErrorText overload render here before the printf call, each at its own offset of the
// arena.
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
                      "flash-train: type is not formattable. Pass text as const char* or overload "
                      "toErrorText(ftrain::ErrorBuffer&, const T&) next to the type");
    }
}

// Copies text into out; when text is too long to be followed by the marker, it is cut and the
// marker "...[truncated]" follows.
void toMessage(ErrorBuffer& out, const ErrorBuffer& text) noexcept;

template<FTrainStatus kStatus, typename... Arguments>
[[noreturn]] void throwError(const char* pattern, const Arguments&... arguments) {
    static_assert(kStatus != FTRAIN_STATUS_SUCCESS, "flash-train: throwError needs a failure status");
    throw Exception(makeResult(kStatus, pattern, arguments...));
}

}  // namespace detail

}  // namespace error

template<typename... Arguments>
ErrorBuffer makeErrorMessage(const char* pattern, const Arguments&... arguments) noexcept {
    ErrorBuffer text;
    ErrorBuffer message;
    if constexpr (sizeof...(Arguments) == 0) {
        if (pattern != nullptr) { text.appendStr(pattern); }
    } else {
        text.appendFormat(pattern, error::detail::parseArg(message, arguments)...);
    }
    message.clear();
    error::detail::toMessage(message, text);
    return message;
}

template<typename... Arguments>
Result makeResult(FTrainStatus status, const char* pattern, const Arguments&... arguments) noexcept {
    return Result(status, makeErrorMessage(pattern, arguments...));
}

}  // namespace ftrain

#endif
