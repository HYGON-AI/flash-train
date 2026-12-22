// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_ERROR_HPP_
#define FTRAIN_ERROR_HPP_

#include <array>
#include <cstdarg>
#include <cstddef>
#include <exception>
#include <string_view>
#include <type_traits>
#include <utility>

#include "flash_train/common.h"

namespace ftrain {

// A status code plus a diagnostic message stored inside the object (at most
// 2047 characters). A successful Result always has an empty message; the
// message is always null-terminated. Copies are independent.
struct Result final {
    Result() noexcept = default;

    // Initializes with the same status and plain-text message semantics as set().
    Result(FTrainStatus status, const char* message) noexcept { set(status, message); }

    void clear() noexcept {
        status_     = FTRAIN_STATUS_SUCCESS;
        message_[0] = '\0';
    }

    // Stores status and copies message as plain text (percent signs are
    // literal). A success status or null message stores an empty message;
    // otherwise message must be null-terminated. Text longer than the capacity
    // is truncated.
    void set(FTrainStatus status, const char* message) noexcept;

    // Stores status and formats the message printf-style; format must be a
    // valid format string for the supplied arguments. A success status or null
    // format stores an empty message. Oversized output is truncated; a
    // formatting failure keeps the status and stores an empty message.
    void setFormat(FTrainStatus status, const char* format, ...) noexcept;

    bool isSuccess() const noexcept { return status_ == FTRAIN_STATUS_SUCCESS; }

    FTrainStatus getStatus() const noexcept { return status_; }

    // Returns this Result's message: always non-null and null-terminated. The
    // pointer stays valid until this Result is modified or destroyed.
    const char* getMessage() const noexcept { return message_.data(); }

  private:
    // Total message storage capacity, including the terminating null character.
    static constexpr std::size_t kMessageCapacity = 2048;
    friend class Exception;

    void setVFormat(FTrainStatus status, const char* format, std::va_list arguments) noexcept;

    FTrainStatus status_{FTRAIN_STATUS_SUCCESS};
    std::array<char, kMessageCapacity> message_{};
};

// An exception carrying a non-success Result; what() returns that Result's
// message. Constructing an Exception with FTRAIN_STATUS_SUCCESS instead stores
// FTRAIN_STATUS_INTERNAL_ERROR with the message "Exception cannot be
// constructed with FTRAIN_STATUS_SUCCESS".
class Exception final : public std::exception {
  public:
    // Stores a copy of result.
    explicit Exception(const Result& result) noexcept;

    // Stores status and a printf-formatted message.
    Exception(FTrainStatus status, const char* format, ...) noexcept;

    // Returns the stored Result; the reference stays valid for this
    // exception's lifetime.
    const Result& getResult() const noexcept { return result_; }

    const char* what() const noexcept override { return result_.getMessage(); }

  private:
    Result result_;
};

// Bounded arena for rendering custom types as text. Consecutive writes concatenate in order;
// ends() finalizes the accumulation into one terminated string that is safe as a "%s" argument.
// Overflow truncates.
class ErrorBuffer final {
  public:
    static constexpr std::size_t kCapacity = 2048;
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 2, 3)))
#endif
    void appendFormat(const char* pattern, ...) noexcept;
    void clear() noexcept { size_ = 0; }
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

// Renders pattern with arguments as one message that ends with "...[truncated]"
// when it does not fit the ErrorBuffer. With no argument the pattern is plain text.
template<typename... Arguments>
ErrorBuffer makeErrorMessage(const char* pattern, const Arguments&... arguments) noexcept;

namespace detail {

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

}  // namespace detail

template<typename... Arguments>
ErrorBuffer makeErrorMessage(const char* pattern, const Arguments&... arguments) noexcept {
    ErrorBuffer text;
    ErrorBuffer message;
    if constexpr (sizeof...(Arguments) == 0) {
        text.appendStr(pattern);
    } else {
        text.appendFormat(pattern, detail::parseArg(message, arguments)...);
    }
    message.clear();
    detail::toMessage(message, text);
    return message;
}

}  // namespace ftrain

#endif
