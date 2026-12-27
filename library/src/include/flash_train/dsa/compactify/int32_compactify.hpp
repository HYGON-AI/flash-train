// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_COMPACTIFY_INT32_COMPACTIFY_HPP_
#define FTRAIN_DSA_COMPACTIFY_INT32_COMPACTIFY_HPP_

#include <cstdint>

#include "flash_train/dsa/compactify.hpp"

namespace ftrain {
namespace dsa {

// Defined in int32_compactify.hip; requires a successfully selected/configured primitive.
template<class Implementation>
void launchInt32Compactify(hipStream_t stream, const int* indices, int* output, int* topk_length, int num_rows,
                           int selection_width);

// The Compactify Primitive: the ported row-wise pack, no workspace and no
// dtype chain.
template<class Implementation>
class Int32CompactifyBase : public Primitive {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr bool kSmall = false;
    static constexpr bool kLarge = false;

    static const char* name() noexcept { return Implementation::kName; }

    static bool isApplicable(const CompactifyProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Int32CompactifyBase(const CompactifyProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;

    const int* indices_  = nullptr;
    int* output_         = nullptr;
    int* topk_length_    = nullptr;
    int num_rows_        = 0;
    int selection_width_ = 0;
};

class Int32Compactify final : public Int32CompactifyBase<Int32Compactify> {
  public:
    using Int32CompactifyBase<Int32Compactify>::Int32CompactifyBase;
    static constexpr const char* kName = "Compactify";
    static constexpr bool kSmall       = true;
};

class Int32CompactifyLarge final : public Int32CompactifyBase<Int32CompactifyLarge> {
  public:
    using Int32CompactifyBase<Int32CompactifyLarge>::Int32CompactifyBase;
    static constexpr const char* kName = "CompactifyLarge";
    static constexpr bool kLarge       = true;
};

}  // namespace dsa
}  // namespace ftrain

#endif
