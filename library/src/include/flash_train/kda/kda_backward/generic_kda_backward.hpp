// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_KDA_KDA_BACKWARD_GENERIC_KDA_BACKWARD_HPP_
#define FTRAIN_KDA_KDA_BACKWARD_GENERIC_KDA_BACKWARD_HPP_

#include <cstdint>

#include "flash_train/kda/kda_backward.hpp"

namespace ftrain {
namespace kda {

// What the generic kernels read of one KDA backward call, and the workspace its buffers come out of. With
// use_qn the forward saved the normalized q and k and q and k are absent: qn and kn are the rows then.
struct GenericKdaBackwardCall final {
    const void* q;
    const void* k;
    const void* v;
    const void* g;
    const void* beta;
    const void* grad_output;
    const float* a_log;
    const float* dt_bias;
    const int* cu_seqlens;
    const void* q_rstd;
    const void* k_rstd;
    const void* qn;
    const void* kn;
    void* dq;
    void* dk;
    void* dv;
    void* dg;
    void* dbeta;
    float* da_log;
    float* ddt_bias;
    const float* initial_state;
    const float* dht;
    float* dh0;
    // Of each port in the Problem's order.
    FTrainDataType types[27];
    std::uint64_t tokens, heads, key, value;
    int seqs;
    // The rows of the state each thread holds.
    std::uint32_t rows;
    float scale;
    float lower_bound;
    bool l2norm;
    bool gate;
    bool has_cu;
    bool use_qn;
    // cp_phase: 0 and 3 the whole call, 1 dh0 alone, 4 nothing.
    int cp_phase;
    std::uint64_t tiles;
    // The chunk length of the kept states, and the kept chunks a sequence takes at the most.
    std::uint64_t stride;
    std::uint64_t bound;
    // The workspace: the chunk tables [seqs + 1] (the kept chunk each sequence's states start at), then the
    // kept states [head][tile][bound][K][4], then the tiles' partials of the gradients that sum over the
    // columns, dq, dk and dg [head][tile][t][K] and dbeta [head][tile][t], then with the gate the raw gate
    // gradients [head][t][K], in FP32 where dg carries them in g's dtype.
    int* tables;
    float* states;
    float* dq_partial;
    float* dk_partial;
    float* dg_partial;
    float* dbeta_partial;
    float* gate_partial;
};

// The KDA backward for any problem its kernel can hold, the adjoint of the generic forward over the same
// column tiles: a block per (sequence, head) and four columns sweeps the forward once more, keeping every
// stride-th state in the workspace, then the sequence backwards, replaying each step's state from the kept
// one before it; the gradient of the state travels back with it. The gradients that sum over the columns,
// dq, dk, dg and dbeta, come out of the tiles as partials, which a second kernel sums in tile order, then
// takes the l2 normalization's and the gate's adjoints; the gate's parameter gradients, which sum over the
// tokens, come out of a third kernel. dv is each column's own. The forward's optional saved tensors qn, kn,
// h and state spare the l2 normalization or nothing at all: the recurrence is recomputed regardless. All
// sums are trees of a fixed order, in FP32 whatever the operands' dtypes. A Plan takes it first, before the
// finds add theirs.
class GenericKdaBackward final : public Primitive {
  public:
    static const char* name() { return "GenericKdaBackward"; }

    // Whether every port is in FP32, FP16 or BF16, cu_seqlens in int32, K is at most 16384, and the gate
    // parameters, the l2 factors and the states in FP32.
    static bool isApplicable(const KdaBackwardProblem& problem);

    explicit GenericKdaBackward(const KdaBackwardProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return workspace_bytes_; }

    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    GenericKdaBackwardCall call_;
    // The buffers' bytes, and 16 more to align the workspace with.
    uint64_t workspace_bytes_ = 0;
};

}  // namespace kda
}  // namespace ftrain

#endif
