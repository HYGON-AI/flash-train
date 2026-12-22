// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <string_view>

#include "flash_train/error.hpp"

namespace ftrain {

Result::Result(FTrainStatus status, const ErrorBuffer& message) noexcept : status_(status) {
    if (status != FTRAIN_STATUS_SUCCESS) { message_ = message; }
}

void Result::set(FTrainStatus status, const char* message) noexcept {
    status_ = status;
    message_.clear();
    if (status != FTRAIN_STATUS_SUCCESS && message != nullptr) { message_.appendStr(message); }
}

Exception::Exception(const Result& result) noexcept : result_(result) {
    if (result_.isSuccess()) {
        result_.set(FTRAIN_STATUS_INTERNAL_ERROR, "Exception cannot be constructed with FTRAIN_STATUS_SUCCESS");
    }
}

void ErrorBuffer::appendFormat(const char* pattern, ...) noexcept {
    if (pattern == nullptr || size_ == kCapacity) { return; }
    va_list arguments;
    va_start(arguments, pattern);
    const int count = std::vsnprintf(data_.data() + size_, kCapacity - size_, pattern, arguments);
    va_end(arguments);
    if (count < 0) {
        appendStr("[format_error]");
        return;
    }
    size_ += std::min(static_cast<std::size_t>(count), kCapacity - size_ - 1);
}

void ErrorBuffer::appendStr(std::string_view text) noexcept {
    if (text.empty() || size_ >= kCapacity - 1) { return; }
    const std::size_t count = std::min(text.size(), kCapacity - 1 - size_);
    std::memcpy(data_.data() + size_, text.data(), count);
    size_        += count;
    data_[size_]  = '\0';
}

namespace error {
namespace detail {

void toMessage(ErrorBuffer& out, const ErrorBuffer& text) noexcept {
    constexpr std::string_view marker{"...[truncated]"};
    constexpr std::size_t limit = ErrorBuffer::kCapacity - 1 - marker.size();
    const std::string_view input{text.data(), text.size()};
    if (input.size() > limit) {
        out.appendStr(input.substr(0, limit));
        out.appendStr(marker);
        return;
    }
    out.appendStr(input);
}

}  // namespace detail

}  // namespace error

}  // namespace ftrain
