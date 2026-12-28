// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_GDN_GDN2_BACKWARD_GENERIC_GDN2_BACKWARD_HPP_
#define FTRAIN_GDN_GDN2_BACKWARD_GENERIC_GDN2_BACKWARD_HPP_

#include <cstdint>

#include "flash_train/gdn/gdn2_backward.hpp"

namespace ftrain {
namespace gdn {

// What the generic kernels read of one GDN2 backward call, and the workspace its buffers come out of.
struct GenericGdn2BackwardCall final {
    const void* q;
    const void* k;
    const void* v;
    const void* g;
    const void* b;
    const void* w;
    const void* grad_output;
    void* dq;
    void* dk;
    void* dv;
    void* dg;
    void* db;
    void* dw;
    // Of each port in the Problem's order.
    FTrainDataType types[13];
    std::uint64_t batch, sequence, heads, value_heads, key, value;
    // The rows of the state each thread holds.
    std::uint32_t rows;
    float scale;
    std::uint64_t tiles;
    // The chunk length of the kept states, and how many a (b, hv) keeps.
    std::uint64_t stride;
    std::uint64_t chunks;
    // The workspace: the kept states [b * HV + hv][tile][chunk][K][4], then the tiles' partials of the
    // gradients that sum over the columns, dq, dk, dg and db each [b * HV + hv][tile][t][K].
    float* states;
    float* dq_partial;
    float* dk_partial;
    float* dg_partial;
    float* db_partial;
};

// The GDN2 backward for any problem its kernel can hold, the adjoint of the generic forward over the same
// column tiles: a block per (b, hv) and four columns sweeps the forward once more, keeping every stride-th
// state in the workspace, then the sequence backwards, replaying each step's state from the kept one before
// it; the gradient of the state travels back with it. The gradients that sum over the columns, dq, dk, dg
// and db, come out of the tiles as partials, which a second kernel sums in tile order; dv and dw are each
// column's own. All sums are trees of a fixed order, in FP32 whatever the operands' dtypes. A Plan takes it
// first, before the finds add theirs.
class GenericGdn2Backward final : public Primitive {
  public:
    static const char* name() { return "GenericGdn2Backward"; }

    // Whether every port is in FP32, FP16 or BF16 and K is at most 16384.
    static bool isApplicable(const Gdn2BackwardProblem& problem);

    explicit GenericGdn2Backward(const Gdn2BackwardProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return workspace_bytes_; }

    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    GenericGdn2BackwardCall call_;
    // The buffers' bytes, and 16 more to align the workspace with.
    uint64_t workspace_bytes_ = 0;
};

}  // namespace gdn
}  // namespace ftrain

#endif
