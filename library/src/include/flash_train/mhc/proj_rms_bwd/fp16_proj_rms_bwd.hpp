// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_PROJ_RMS_BWD_FP16_PROJ_RMS_BWD_HPP_
#define FTRAIN_MHC_PROJ_RMS_BWD_FP16_PROJ_RMS_BWD_HPP_

#include <cstdint>

#include "flash_train/mhc/proj_rms_bwd.hpp"

namespace ftrain {
namespace mhc {

// Defined in fp16_proj_rms_bwd.hip.
template<class Implementation>
bool launchFp16ProjRmsBwd(hipStream_t stream, const void* grad_proj, const void* grad_r, const void* x,
                          const void* weight, const void* r, void* grad_x, void* grad_weight, int rows, int outputs,
                          int reduction, float eps);

// One dtype chain of the ProjRmsBwd family: the ported backward that produces
// both the input and the weight gradient in one launch, no workspace.
template<class Implementation>
class Fp16ProjRmsBwdBase : public Primitive {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr bool kPortable = false;
    static constexpr bool kMmac     = false;

    static const char* name() noexcept { return Implementation::kName; }

    static bool isApplicable(const ProjRmsBwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Fp16ProjRmsBwdBase(const ProjRmsBwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;

    const void* grad_proj_ = nullptr;
    const void* grad_r_    = nullptr;
    const void* x_         = nullptr;
    const void* weight_    = nullptr;
    const void* r_         = nullptr;
    void* grad_x_          = nullptr;
    void* grad_weight_     = nullptr;
    int rows_              = 0;
    int outputs_           = 0;
    int reduction_         = 0;
    float eps_             = 0.0F;
};

class Fp16ProjRmsBwd final : public Fp16ProjRmsBwdBase<Fp16ProjRmsBwd> {
  public:
    using Fp16ProjRmsBwdBase<Fp16ProjRmsBwd>::Fp16ProjRmsBwdBase;
    static constexpr const char* kName = "Fp16ProjRmsBwd";
    static constexpr bool kPortable    = true;
};

class Fp16ProjRmsBwdMmac final : public Fp16ProjRmsBwdBase<Fp16ProjRmsBwdMmac> {
  public:
    using Fp16ProjRmsBwdBase<Fp16ProjRmsBwdMmac>::Fp16ProjRmsBwdBase;
    static constexpr const char* kName = "Fp16ProjRmsBwdMmac";
    static constexpr bool kMmac        = true;
};

}  // namespace mhc
}  // namespace ftrain

#endif
