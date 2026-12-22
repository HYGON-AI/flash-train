// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <string_view>

#include "flash_train/error.hpp"

namespace ftrain {

void Result::set(FTrainStatus status, const char* message) noexcept {
    status_     = status;
    message_[0] = '\0';

    if (status == FTRAIN_STATUS_SUCCESS || message == nullptr) { return; }

    std::size_t index = 0;
    while (index + 1 < message_.size() && message[index] != '\0') {
        message_[index] = message[index];
        ++index;
    }
    message_[index] = '\0';
}

void Result::setFormat(FTrainStatus status, const char* format, ...) noexcept {
    std::va_list arguments;
    va_start(arguments, format);
    setVFormat(status, format, arguments);
    va_end(arguments);
}

void Result::setVFormat(FTrainStatus status, const char* format, std::va_list arguments) noexcept {
    status_     = status;
    message_[0] = '\0';

    if (status == FTRAIN_STATUS_SUCCESS || format == nullptr) { return; }

    const int format_result = std::vsnprintf(message_.data(), message_.size(), format, arguments);
    if (format_result < 0) {
        message_[0] = '\0';
        return;
    }
    message_.back() = '\0';
}

Exception::Exception(const Result& result) noexcept : result_(result) {
    if (result_.isSuccess()) {
        result_.set(FTRAIN_STATUS_INTERNAL_ERROR, "Exception cannot be constructed with FTRAIN_STATUS_SUCCESS");
    }
}

Exception::Exception(FTrainStatus status, const char* format, ...) noexcept {
    if (status == FTRAIN_STATUS_SUCCESS) {
        result_.set(FTRAIN_STATUS_INTERNAL_ERROR, "Exception cannot be constructed with FTRAIN_STATUS_SUCCESS");
        return;
    }

    std::va_list arguments;
    va_start(arguments, format);
    result_.setVFormat(status, format, arguments);
    va_end(arguments);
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

}  // namespace ftrain
