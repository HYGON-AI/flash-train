// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_SINKHORN_FWD_BF16_SINKHORN_FWD_HPP_
#define FTRAIN_MHC_SINKHORN_FWD_BF16_SINKHORN_FWD_HPP_

#include <cstdint>

#include "flash_train/mhc/sinkhorn_fwd.hpp"

namespace ftrain {
namespace mhc {

using Bf16SinkhornFwdLaunch = bool (*)(hipStream_t stream, const void* logits, void* output, float* m_init, int batch,
                                       int size, int num_iterations, float eps);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<class Implementation, int SIZE, int ITERATIONS>
bool launchBf16SinkhornFwd(hipStream_t stream, const void* logits, void* output, float* m_init, int batch, int size,
                           int num_iterations, float eps);

// One dtype chain of the SinkhornFwd family: the ported Sinkhorn-Knopp
// projection, whose single launch also produces the FP32 backward state.
template<class Implementation>
class Bf16SinkhornFwdBase : public Primitive {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr bool kCta  = false;
    static constexpr bool kWave = false;

    static const char* name() noexcept { return Implementation::kName; }

    static bool isApplicable(const SinkhornFwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Bf16SinkhornFwdBase(const SinkhornFwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    Bf16SinkhornFwdLaunch launch_ = nullptr;

    const void* logits_ = nullptr;
    void* output_       = nullptr;
    float* m_init_      = nullptr;
    int batch_          = 0;
    int matrix_size_    = 0;
    int num_iterations_ = 0;
    float eps_          = 0.0F;
};

class Bf16SinkhornFwd final : public Bf16SinkhornFwdBase<Bf16SinkhornFwd> {
  public:
    using Bf16SinkhornFwdBase<Bf16SinkhornFwd>::Bf16SinkhornFwdBase;
    static constexpr const char* kName = "Bf16SinkhornFwd";
    static constexpr bool kCta         = true;
};

class Bf16SinkhornFwdWave final : public Bf16SinkhornFwdBase<Bf16SinkhornFwdWave> {
  public:
    using Bf16SinkhornFwdBase<Bf16SinkhornFwdWave>::Bf16SinkhornFwdBase;
    static constexpr const char* kName = "Bf16SinkhornFwdWave";
    static constexpr bool kWave        = true;
};

}  // namespace mhc
}  // namespace ftrain

#endif
