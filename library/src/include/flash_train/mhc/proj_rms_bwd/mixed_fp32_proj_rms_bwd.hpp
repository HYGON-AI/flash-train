// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_PROJ_RMS_BWD_MIXED_FP32_PROJ_RMS_BWD_HPP_
#define FTRAIN_MHC_PROJ_RMS_BWD_MIXED_FP32_PROJ_RMS_BWD_HPP_

#include <cstdint>

#include "flash_train/mhc/proj_rms_bwd.hpp"

namespace ftrain {
namespace mhc {

using MixedFp32ProjRmsBwdLaunch = bool (*)(hipStream_t stream, const void* grad_proj, const void* grad_r, const void* x,
                                           const void* weight, const void* r, void* grad_x, void* grad_weight, int rows,
                                           int outputs, int reduction, float eps, FTrainDataType x_type,
                                           FTrainDataType weight_type);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<class Implementation, FTrainDataType X_TYPE, FTrainDataType W_TYPE>
bool launchMixedFp32ProjRmsBwd(hipStream_t stream, const void* grad_proj, const void* grad_r, const void* x,
                               const void* weight, const void* r, void* grad_x, void* grad_weight, int rows,
                               int outputs, int reduction, float eps, FTrainDataType x_type,
                               FTrainDataType weight_type);

// One dtype chain of the ProjRmsBwd family: the ported backward that produces
// both the input and the weight gradient in one launch, no workspace.
template<class Implementation>
class MixedFp32ProjRmsBwdBase : public Primitive {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr bool kPortable = false;
    static constexpr bool kMmac     = false;

    static const char* name() noexcept { return Implementation::kName; }

    static bool isApplicable(const ProjRmsBwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit MixedFp32ProjRmsBwdBase(const ProjRmsBwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    FTrainDataType x_type_      = FTRAIN_DATA_TYPE_INVALID;
    FTrainDataType weight_type_ = FTRAIN_DATA_TYPE_INVALID;

    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    MixedFp32ProjRmsBwdLaunch launch_ = nullptr;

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

class MixedFp32ProjRmsBwd final : public MixedFp32ProjRmsBwdBase<MixedFp32ProjRmsBwd> {
  public:
    using MixedFp32ProjRmsBwdBase<MixedFp32ProjRmsBwd>::MixedFp32ProjRmsBwdBase;
    static constexpr const char* kName = "MixedFp32ProjRmsBwd";
    static constexpr bool kPortable    = true;
};

class MixedFp32ProjRmsBwdMmac final : public MixedFp32ProjRmsBwdBase<MixedFp32ProjRmsBwdMmac> {
  public:
    using MixedFp32ProjRmsBwdBase<MixedFp32ProjRmsBwdMmac>::MixedFp32ProjRmsBwdBase;
    static constexpr const char* kName = "MixedFp32ProjRmsBwdMmac";
    static constexpr bool kMmac        = true;
};

}  // namespace mhc
}  // namespace ftrain

#endif
