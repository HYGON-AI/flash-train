// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/common.hpp"

namespace ftrain {
namespace {

Result& getMutableLastResult() noexcept {
    static thread_local Result tls_last_result;
    return tls_last_result;
}

}  // namespace

const Result& getLastResult() noexcept { return getMutableLastResult(); }

void clearLastResult() noexcept { getMutableLastResult().clear(); }

void setLastResult(FTrainStatus status, const char* message) noexcept { getMutableLastResult().set(status, message); }

}  // namespace ftrain

extern "C" FTrainVersion ftrainGetVersion(void) {
    return FTrainVersion{FTRAIN_VERSION_MAJOR, FTRAIN_VERSION_MINOR, FTRAIN_VERSION_PATCH};
}

extern "C" FTrainStatus ftrainGetLastStatus(void) { return ftrain::getLastResult().getStatus(); }

extern "C" const char* ftrainGetLastMessage(void) { return ftrain::getLastResult().getMessage(); }
