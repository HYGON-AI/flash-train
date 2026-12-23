// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_HPP_
#define FTRAIN_DSA_HPP_

#include <memory>
#include <vector>

#include "flash_train/op/dsa.h"
#include "flash_train/primitive.hpp"

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainDSAIndexerFwdPlanStruct final {
    // Converts args into the Problem of one Indexer forward call, then takes the
    // Primitives that support it, each configured for that Problem: the generic one
    // first, the optimized one after it when there is one, none when no
    // implementation supports it, and never a null one. Throws Exception with
    // FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent.
    explicit FTrainDSAIndexerFwdPlanStruct(const FTrainDSAIndexerFwdArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

#endif
