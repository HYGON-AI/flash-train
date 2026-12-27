// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_GDN_GDN2_BACKWARD_HPP_
#define FTRAIN_GDN_GDN2_BACKWARD_HPP_

#include <cstdint>
#include <memory>
#include <vector>

#include "flash_train/gdn/problem.hpp"
#include "flash_train/primitive.hpp"

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainGDNGdn2BackwardPlanStruct final {
    // Converts args into the Problem of one GDN2 backward call, then takes the Primitives that
    // support it, each configured for that Problem: the generic implementation first, then the
    // implementations the finds select for it, falling back to every one that supports it, and never a
    // null one. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, with
    // FTRAIN_STATUS_UNSUPPORTED when the generic implementation does not support them, and with
    // FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current device.
    explicit FTrainGDNGdn2BackwardPlanStruct(const FTrainGDNGdn2BackwardArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

    // The name of the implementation behind the Primitive at index, which is below the number of
    // Primitives.
    const char* getPrimitiveName(uint32_t index) const noexcept { return primitives[index]->getName(); }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

#endif
