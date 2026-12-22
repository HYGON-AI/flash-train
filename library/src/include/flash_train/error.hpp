// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_ERROR_HPP_
#define FTRAIN_ERROR_HPP_

#include <array>
#include <cassert>
#include <cstddef>
#include <exception>
#include <string_view>
#include <type_traits>
#include <utility>

#include "flash_train/common.h"

// Throws Exception with status and the message genMessage renders from pattern and arguments.
#define FTRAIN_THROW(status, ...) ::ftrain::error::detail::throwError<status>(__VA_ARGS__)

// Throws Exception with status and the message genMessage renders from pattern and arguments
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
    static constexpr std::size_t kCapacity = 1024;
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
//   void toErrorText(ftrain::ErrorBuffer& out, const MyType& value);
// A throwing overload renders its argument as "[format_error]".

// Renders pattern with arguments into out as one message that ends with "...[truncated]"
// when it does not fit the ErrorBuffer. With no argument the pattern is plain text. Neither
// pattern nor arguments may point into out.
template<typename... Arguments>
void genMessage(ErrorBuffer& out, const char* pattern, const Arguments&... arguments) noexcept;

// A status code plus a diagnostic message stored inside the object (at most
// 1023 characters). A successful Result always has an empty message; the
// message is always null-terminated. Copies are independent.
struct Result final {
    Result() noexcept = default;

    // Initializes with the same status and message semantics as set().
    Result(FTrainStatus status, const char* message) noexcept { set(status, message); }

    void clear() noexcept { set(FTRAIN_STATUS_SUCCESS, nullptr); }

    // Stores status and copies message into this Result as plain text (percent signs are
    // literal) in place of what it held. A success status or null message stores an empty
    // message; otherwise message must be null-terminated. Text longer than the capacity is
    // truncated.
    void set(FTrainStatus status, const char* message) noexcept;

    // Stores status in place of what this Result held; a success status also clears the message.
    void setStatus(FTrainStatus status) noexcept {
        status_ = status;
        if (status == FTRAIN_STATUS_SUCCESS) { message_.clear(); }
    }

    bool isSuccess() const noexcept { return status_ == FTRAIN_STATUS_SUCCESS; }

    FTrainStatus getStatus() const noexcept { return status_; }

    // Returns this Result's message: always non-null and null-terminated. The
    // pointer stays valid until this Result is modified or destroyed.
    const char* getMessage() const noexcept { return message_.data(); }

    // Returns this Result's message buffer; the reference stays valid until this Result is
    // modified or destroyed.
    const ErrorBuffer& getBuffer() const noexcept { return message_; }
    ErrorBuffer& getBuffer() noexcept { return message_; }

  private:
    FTrainStatus status_{FTRAIN_STATUS_SUCCESS};
    ErrorBuffer message_{};
};

// Stores status and the message genMessage renders from pattern and arguments into out, in place
// of what it held. A success status stores an empty message.
template<typename... Arguments>
void genResult(Result& out, FTrainStatus status, const char* pattern, const Arguments&... arguments) noexcept;

namespace error {
namespace detail {

// An exception carrying a non-success Result; what() returns that Result's
// message. Constructing it with FTRAIN_STATUS_SUCCESS trips an assert.
class Exception final : public std::exception {
  public:
    // Stores status and a copy of message.
    Exception(FTrainStatus status, const char* message) noexcept {
        assert(status != FTRAIN_STATUS_SUCCESS);
        result_.set(status, message);
    }

    // Stores status and the message genMessage renders from pattern and arguments.
    template<typename... Arguments>
    Exception(FTrainStatus status, const char* pattern, const Arguments&... arguments) noexcept {
        assert(status != FTRAIN_STATUS_SUCCESS);
        result_.setStatus(status);
        genMessage(result_.getBuffer(), pattern, arguments...);
    }

    // Returns the stored Result; the reference stays valid for this
    // exception's lifetime.
    const Result& getResult() const noexcept { return result_; }
    Result& getResult() noexcept { return result_; }

    FTrainStatus getStatus() const noexcept { return result_.getStatus(); }

    const char* what() const noexcept override { return result_.getMessage(); }

  private:
    Result result_;
};

// Throws Exception with kStatus and the message genMessage renders from pattern and arguments.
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
    throw Exception(kStatus, pattern, arguments...);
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

template<typename... Arguments>
void genResult(Result& out, FTrainStatus status, const char* pattern, const Arguments&... arguments) noexcept {
    if (status == FTRAIN_STATUS_SUCCESS) {
        out.clear();
        return;
    }
    out.setStatus(status);
    genMessage(out.getBuffer(), pattern, arguments...);
}

}  // namespace ftrain

#endif
