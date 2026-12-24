// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_PRIMITIVE_HPP_
#define FTRAIN_PRIMITIVE_HPP_

#include <memory>
#include <vector>

#include "flash_train/common.h"

namespace ftrain {

// One implementation of an operator, configured for the parameters of one Plan.
// execute() enqueues asynchronous work without synchronizing it: the
// Primitive, the referenced memory and the workspace must stay valid until
// that work completes, and concurrent execute() calls on one Primitive require
// external synchronization.
struct Primitive {
    virtual ~Primitive() = default;

    // The workspace bytes execute() needs.
    virtual uint64_t getRequiredWorkspaceBytes() const noexcept = 0;

    // workspace holds at least getRequiredWorkspaceBytes() bytes, and is
    // non-null when that is nonzero.
    virtual void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const = 0;

    // The name of the implementation.
    virtual const char* getName() const noexcept = 0;
};

}  // namespace ftrain

#endif
