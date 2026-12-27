// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_KDA_KDA_FORWARD_GENERIC_KDA_FORWARD_HPP_
#define FTRAIN_KDA_KDA_FORWARD_GENERIC_KDA_FORWARD_HPP_

#include <cstdint>

#include "flash_train/kda/kda_forward.hpp"

namespace ftrain {
namespace kda {

// What the generic kernels read of one KDA forward call. matrix_state is where the transition matrix of
// cp_phase 2 and 6 goes: final_state's second half with phase 6.
struct GenericKdaForwardCall final {
    const void* q;
    const void* k;
    const void* v;
    const void* g;
    const void* beta;
    const float* a_log;
    const float* dt_bias;
    const int* cu_seqlens;
    void* o;
    void* q_rstd;
    void* k_rstd;
    void* aqk;
    void* akk;
    void* qn;
    void* kn;
    void* h;
    void* state;
    const float* initial_state;
    float* final_state;
    float* matrix_state;
    // Of each port in the Problem's order.
    FTrainDataType types[19];
    std::uint64_t tokens, heads, key, value;
    int seqs;
    // The rows of the state each thread holds.
    std::uint32_t rows;
    float scale;
    float lower_bound;
    bool l2norm;
    bool gate;
    bool has_cu;
    // cp_phase: 0 and 3 the whole call, 1 without o, 2 the transition matrix alone, 4 the preprocessing
    // alone, 6 phase 1 with the matrix.
    int cp_phase;
    // ftrainKdaChunks(tokens, seqs, has_cu): the chunks h and state are laid out over.
    std::uint64_t chunks;
};

// The KDA forward for any problem its kernel can hold: the l2 factors and the normalized q and k in one
// kernel, the chunk scores aqk and akk in another, then the recurrence, a block per (sequence, head) and
// four columns of the state sweeping the sequence once with the state in its threads' registers, each thread
// holding its rows of the columns. The chunk-start states go to h, with the per-token updates and outputs
// to state, in this implementation's own opaque layout. The row sums the prediction and the output need
// are reduced over the block in a fixed tree, in FP32 whatever the operands' dtypes. The context-parallel
// phases are computed from scratch each: the transition matrix of phases 2 and 6 is the recurrence with
// the value term zeroed, from the initial state the caller passes, the identity for the matrix. A Plan takes
// it first, before the finds add theirs.
class GenericKdaForward final : public Primitive {
  public:
    static const char* name() { return "GenericKdaForward"; }

    // Whether every port is in FP32, FP16 or BF16, cu_seqlens in int32, and K is at most 16384.
    static bool isApplicable(const KdaForwardProblem& problem);

    explicit GenericKdaForward(const KdaForwardProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    GenericKdaForwardCall call_;
};

}  // namespace kda
}  // namespace ftrain

#endif
