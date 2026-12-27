// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdlib>
#include <string_view>

#include "flash_train/env.h"
#include "flash_train/restrict.hpp"

namespace ftrain {
namespace {

// Whether an environment variable is set on: it holds a value other than empty or "0" once trimmed
// of spaces and tabs.
bool isSetOn(const char* value) noexcept {
    if (value == nullptr) { return false; }
    std::string_view text{value};
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) { text.remove_prefix(1); }
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t')) { text.remove_suffix(1); }
    return !text.empty() && text != "0";
}

// The process's Restrictions as the environment sets them.
Restrictions readRestrictions() {
    return Restrictions{isSetOn(std::getenv(FTRAIN_FORCE_DETERMINISTIC)),
                        isSetOn(std::getenv(FTRAIN_SKIP_FINDS)),
                        isSetOn(std::getenv(FTRAIN_LOW_MEMORY_WORKSPACE))};
}

}  // namespace

// The process's Restrictions, read once: the environment does not change while the process runs.
const Restrictions& restrictions() {
    static const Restrictions current = readRestrictions();
    return current;
}

}  // namespace ftrain
