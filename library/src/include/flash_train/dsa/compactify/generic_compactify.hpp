// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_COMPACTIFY_GENERIC_COMPACTIFY_HPP_
#define FTRAIN_DSA_COMPACTIFY_GENERIC_COMPACTIFY_HPP_

#include <cstdint>

#include "flash_train/dsa/compactify.hpp"

namespace ftrain {
namespace dsa {

// The compactify for any problem: a plain kernel with one thread to a row walking the entries once, in
// 64-bit offsets. A Plan takes it first, before the finds add theirs.
class GenericCompactify final : public Primitive {
  public:
    static const char* name() { return "GenericCompactify"; }

    // Takes every problem: the constructor has required INT32 of every operand, the only storage the
    // kernel reads.
    static bool isApplicable(const CompactifyProblem& problem);

    explicit GenericCompactify(const CompactifyProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const int* indices_;
    int* output_;
    int* topk_length_;
    uint64_t rows_;
    uint64_t selection_width_;
};

}  // namespace dsa
}  // namespace ftrain

#endif
