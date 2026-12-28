// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The tests' main: the finds stay off unless the caller switched them on, so every Plan holds each applicable
// Primitive beside the generic one, in name order; then googletest's own run.

#include <cstdlib>

#include <gtest/gtest.h>

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    if (std::getenv("FTRAIN_SKIP_FINDS") == nullptr) { setenv("FTRAIN_SKIP_FINDS", "1", 0); }
    return RUN_ALL_TESTS();
}
