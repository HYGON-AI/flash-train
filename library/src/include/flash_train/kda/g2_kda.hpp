// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_KDA_G2_KDA_HPP_
#define FTRAIN_KDA_G2_KDA_HPP_

#include <cstdint>

#include "flash_train/kda/g2_runner.hpp"
#include "flash_train/kda/problem.hpp"
#include "flash_train/primitive.hpp"

namespace ftrain {
namespace kda {

// The G2 KDA Primitives: handwritten gfx936 kernels (chunk 64, K = V = 128), validated
// against an FP64 reference with cuDNN-frontend PR #556 tolerances. Supported values:
//   - device architecture gfx936, and gfx938 through its native MMAC builtins when the build provides
//     them;
//   - K = V = 128; bf16 q, k, v, o (d_o, dq, dk, dv); fp32 post-activation beta (dbeta);
//     g bf16 with gate_in_kernel (fp32 a_log [H], dt_bias [H*K], lower_bound in [-5, 0)),
//     fp32 per-token log decay without it -- the decay must then stay >= -5 per token
//     (the chunk algorithm's safe-gate range; caller precondition, not checked);
//   - int32 cu_seqlens (any lengths, zero-length sequences allowed); fp32 q_rstd/k_rstd,
//     bf16 aqk/akk;
//   - port alignment matching each port's widest G2 access (4 B for scalar ports, 8 B for
//     v4bh / float2 ports, 16 B for h / state / dg); T * H * 128 < 2^31.
// Deterministic: fixed-order reductions only, no atomics.
class G2KdaForward final : public Primitive {
  public:
    static const char* name() noexcept { return "G2KdaForward"; }

    static bool isApplicable(const KdaForwardProblem& problem);

    explicit G2KdaForward(const KdaForwardProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const noexcept override { return kda_g2::forwardWorkspaceBytes(shape_); }

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t, hipStream_t stream) const override {
        kda_g2::forward(shape_, args_, workspace, stream);
    }

    kda_g2::Shape shape_{};
    kda_g2::ForwardArgs args_{};
};

class G2KdaBackward final : public Primitive {
  public:
    static const char* name() noexcept { return "G2KdaBackward"; }

    static bool isApplicable(const KdaBackwardProblem& problem);

    explicit G2KdaBackward(const KdaBackwardProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const noexcept override { return kda_g2::backwardWorkspaceBytes(shape_); }

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t, hipStream_t stream) const override {
        kda_g2::backward(shape_, args_, workspace, stream);
    }

    kda_g2::Shape shape_{};
    kda_g2::BackwardArgs args_{};
};

}  // namespace kda
}  // namespace ftrain

#endif
