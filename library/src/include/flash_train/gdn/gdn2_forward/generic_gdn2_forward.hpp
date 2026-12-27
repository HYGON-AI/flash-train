// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_GDN_GDN2_FORWARD_GENERIC_GDN2_FORWARD_HPP_
#define FTRAIN_GDN_GDN2_FORWARD_GENERIC_GDN2_FORWARD_HPP_

#include <cstdint>

#include "flash_train/gdn/gdn2_forward.hpp"

namespace ftrain {
namespace gdn {

// What the generic kernel reads of one GDN2 forward call.
struct GenericGdn2ForwardCall final {
    const void* q;
    const void* k;
    const void* v;
    const void* g;
    const void* b;
    const void* w;
    void* out;
    // Of each port in the Problem's order.
    FTrainDataType types[7];
    std::uint64_t batch, sequence, heads, value_heads, key, value;
    // The rows of the state each thread holds.
    std::uint32_t rows;
    float scale;
};

// The GDN2 forward for any problem its kernel can hold: a block per (b, hv) and four columns of the state,
// the sequence swept once with the state in its threads' registers, each thread holding its rows of the
// columns. The row sums the prediction and the output need are reduced over the block in a fixed tree, in
// FP32 whatever the operands' dtypes. A Plan takes it first, before the finds add theirs.
class GenericGdn2Forward final : public Primitive {
  public:
    static const char* name() { return "GenericGdn2Forward"; }

    // Whether every port is in FP32, FP16 or BF16 and K is at most 16384.
    static bool isApplicable(const Gdn2ForwardProblem& problem);

    explicit GenericGdn2Forward(const Gdn2ForwardProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    GenericGdn2ForwardCall call_;
};

}  // namespace gdn
}  // namespace ftrain

#endif
