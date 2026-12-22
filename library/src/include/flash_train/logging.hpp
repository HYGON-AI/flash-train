// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_LOGGING_HPP_
#define FTRAIN_LOGGING_HPP_

#include <cerrno>

#include "flash_train/error.hpp"

// Logs to stderr when the level passes the FTRAIN_LOG_LEVEL threshold.
// Arguments are evaluated only after the level check; custom types render
// at "%s" through their toErrorText() overload; evaluation and output failures
// never escape into business code.
#define FTRAIN_LOG(level, fmt, ...)                                             \
    do {                                                                        \
        const ::ftrain::log::detail::EntryGuard ftrain_log_guard_;              \
        const ::ftrain::log::Level ftrain_log_level_ = (level);                 \
        if (::ftrain::log::detail::permit(ftrain_log_level_)) {                 \
            ::ftrain::log::detail::emit(ftrain_log_level_, fmt, ##__VA_ARGS__); \
        }                                                                       \
    } while (false)

namespace ftrain {
namespace log {

// The level vocabulary of FTRAIN_LOG's first argument and of FTRAIN_LOG_LEVEL.
enum class Level { kOff, kError, kWarning, kInfo, kDebug, kTrace };

namespace detail {

// Guards a log entry against side effects on process state:
// Today errno is the only polluted resource;
// extend or compose here if more state ever needs preserving. The macro's
// expansion is its sole construction site and covers every internal path.
struct EntryGuard final {
    EntryGuard() noexcept : errno_(errno) {}
    ~EntryGuard() { errno = errno_; }

  private:
    int errno_;
};

// The gate FTRAIN_LOG checks before evaluating arguments.
bool permit(Level level) noexcept;

// Format-string entry behind the macro's gate: renders fmt with its arguments
// through genMessage and writes it as one line behind the level prefix.
// Forwarding through this template removes the format(printf) compile-time
// check on the fmt string; the macro's gate keeps argument evaluation lazy.
template<typename... Arguments>
void emit(Level level, const char* fmt, const Arguments&... arguments) noexcept;

void addPrefix(ErrorBuffer& buf, Level level) noexcept;

// Wire pass: appends raw input to out as one bounded line of valid UTF-8. \n\r\t
// become their escapes, other control bytes print as \xNN, invalid sequences
// become '?'. Cuts land between units, so the single trailing truncation
// marker never splits a codepoint.
void toOneLine(ErrorBuffer& out, const ErrorBuffer& input) noexcept;

void writeRecord(const ErrorBuffer& record);

// Level's wire text; FTRAIN_LOG_LEVEL parsing accepts these same spellings.
const char* levelToText(Level level) noexcept;

template<typename... Arguments>
void emit(Level level, const char* fmt, const Arguments&... arguments) noexcept {
    ErrorBuffer message, record;
    genMessage(message, fmt, arguments...);
    addPrefix(record, level);
    toOneLine(record, message);
    try {
        writeRecord(record);
    }
    catch (...) {
        // Diagnostics are best effort. Never report a logging failure recursively.
    }
}

inline const char* levelToText(Level level) noexcept {
    switch (level) {
        case Level::kError: return "ERROR";
        case Level::kWarning: return "WARNING";
        case Level::kInfo: return "INFO";
        case Level::kDebug: return "DEBUG";
        case Level::kTrace: return "TRACE";
        default: return "OFF";
    }
}

}  // namespace detail

inline void toErrorText(ftrain::ErrorBuffer& out, Level level) { out.appendFormat("%s", detail::levelToText(level)); }

}  // namespace log
}  // namespace ftrain

#endif
