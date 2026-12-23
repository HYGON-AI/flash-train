// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_RESTRICT_HPP_
#define FTRAIN_RESTRICT_HPP_

namespace ftrain {

// What the environment limits the Primitives of every call in the process to.
struct Restrictions final {
    // Whether only deterministic Primitives may be used.
    bool force_deterministic = false;

    // Whether the finds are skipped when a Plan takes its Primitives.
    bool skip_finds = false;
};

// The process's Restrictions, read once from the environment on the first call: FTRAIN_FORCE_DETERMINISTIC
// and FTRAIN_SKIP_FINDS each turn their switch on when they hold a value other than empty or "0" once
// trimmed of spaces and tabs.
const Restrictions& restrictions() noexcept;

}  // namespace ftrain

#endif
