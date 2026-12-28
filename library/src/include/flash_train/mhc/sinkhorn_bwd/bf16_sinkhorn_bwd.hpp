// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_SINKHORN_BWD_BF16_SINKHORN_BWD_HPP_
#define FTRAIN_MHC_SINKHORN_BWD_BF16_SINKHORN_BWD_HPP_

#include <cstdint>

#include "flash_train/mhc/sinkhorn_bwd.hpp"

namespace ftrain {
namespace mhc {

using Bf16SinkhornBwdLaunch = bool (*)(hipStream_t stream, const void* grad_output, const float* m_init,
                                       void* grad_logits, int batch, int size, int num_iterations, float eps);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<class Implementation, int SIZE, int ITERATIONS>
bool launchBf16SinkhornBwd(hipStream_t stream, const void* grad_output, const float* m_init, void* grad_logits,
                           int batch, int size, int num_iterations, float eps);

// One dtype chain of the SinkhornBwd family. The backward kernel stages the
// whole iteration history in shared memory, so applicability also asks
// whether that footprint fits the device.
template<class Implementation>
class Bf16SinkhornBwdBase : public Primitive {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr bool kCta  = false;
    static constexpr bool kWave = false;

    static const char* name() noexcept { return Implementation::kName; }

    static bool isApplicable(const SinkhornBwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Bf16SinkhornBwdBase(const SinkhornBwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    Bf16SinkhornBwdLaunch launch_ = nullptr;

    const void* grad_output_ = nullptr;
    const float* m_init_     = nullptr;
    void* grad_logits_       = nullptr;
    int batch_               = 0;
    int matrix_size_         = 0;
    int num_iterations_      = 0;
    float eps_               = 0.0F;
};

class Bf16SinkhornBwd final : public Bf16SinkhornBwdBase<Bf16SinkhornBwd> {
  public:
    using Bf16SinkhornBwdBase<Bf16SinkhornBwd>::Bf16SinkhornBwdBase;
    static constexpr const char* kName = "Bf16SinkhornBwd";
    static constexpr bool kCta         = true;
};

class Bf16SinkhornBwdWave final : public Bf16SinkhornBwdBase<Bf16SinkhornBwdWave> {
  public:
    using Bf16SinkhornBwdBase<Bf16SinkhornBwdWave>::Bf16SinkhornBwdBase;
    static constexpr const char* kName = "Bf16SinkhornBwdWave";
    static constexpr bool kWave        = true;
};

}  // namespace mhc
}  // namespace ftrain

#endif
