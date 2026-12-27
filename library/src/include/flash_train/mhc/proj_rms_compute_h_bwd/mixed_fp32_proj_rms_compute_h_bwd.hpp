// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_PROJ_RMS_COMPUTE_H_BWD_MIXED_FP32_PROJ_RMS_COMPUTE_H_BWD_HPP_
#define FTRAIN_MHC_PROJ_RMS_COMPUTE_H_BWD_MIXED_FP32_PROJ_RMS_COMPUTE_H_BWD_HPP_

#include <cstdint>

#include "flash_train/mhc/proj_rms_compute_h_bwd.hpp"

namespace ftrain {
namespace mhc {

template<class Implementation>
std::uint64_t mixedFp32ProjRmsComputeHBwdWorkspaceFloats(int rows, int outputs, int reduction, bool bf16_fp32);
void mixedFp32ProjRmsComputeHBwdZeroMemory(hipStream_t stream, void* memory, std::uint64_t bytes);
using MixedFp32ProjRmsComputeHBwdLaunch = bool (*)(
    hipStream_t stream, const void* grad_h_pre, const void* grad_h_post, const void* grad_h_res, const void* grad_r,
    const void* h_pre, const void* h_post, const void* proj, const void* r, const void* x, const void* weight,
    const float* alpha_pre, const float* alpha_post, const float* alpha_res, void* grad_x, void* grad_weight,
    float* grad_alpha, float* grad_bias, float* workspace, int rows, int outputs, int num_streams, int reduction,
    float eps, float compute_h_eps, bool ordered, FTrainDataType x_type, FTrainDataType weight_type);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<class Implementation, FTrainDataType X_TYPE, FTrainDataType W_TYPE, bool FP32_STATE = false>
bool launchMixedFp32ProjRmsComputeHBwd(hipStream_t stream, const void* grad_h_pre, const void* grad_h_post,
                                       const void* grad_h_res, const void* grad_r, const void* h_pre,
                                       const void* h_post, const void* proj, const void* r, const void* x,
                                       const void* weight, const float* alpha_pre, const float* alpha_post,
                                       const float* alpha_res, void* grad_x, void* grad_weight, float* grad_alpha,
                                       float* grad_bias, float* workspace, int rows, int outputs, int num_streams,
                                       int reduction, float eps, float compute_h_eps, bool ordered,
                                       FTrainDataType x_type, FTrainDataType weight_type);

// One dtype chain of the ProjRmsComputeHBwd family: the ported backward, whose
// gradient preparation needs a caller-owned float scratch the kernel sizes
// from the problem, so the Primitive reserves it here.
template<class Implementation>
class MixedFp32ProjRmsComputeHBwdBase : public Primitive {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr bool kPortable  = false;
    static constexpr bool kMmac      = false;
    static constexpr bool kMmacGradX = false;

    static const char* name() noexcept { return Implementation::kName; }

    static bool isApplicable(const ProjRmsComputeHBwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit MixedFp32ProjRmsComputeHBwdBase(const ProjRmsComputeHBwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    FTrainDataType x_type_      = FTRAIN_DATA_TYPE_INVALID;
    FTrainDataType weight_type_ = FTRAIN_DATA_TYPE_INVALID;

    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    MixedFp32ProjRmsComputeHBwdLaunch launch_ = nullptr;

    const void* grad_h_pre_        = nullptr;
    const void* grad_h_post_       = nullptr;
    const void* grad_h_res_        = nullptr;
    const void* grad_r_            = nullptr;
    const void* h_pre_             = nullptr;
    const void* h_post_            = nullptr;
    const void* proj_              = nullptr;
    const void* r_                 = nullptr;
    const void* x_                 = nullptr;
    const void* weight_            = nullptr;
    const float* alpha_pre_        = nullptr;
    const float* alpha_post_       = nullptr;
    const float* alpha_res_        = nullptr;
    void* grad_x_                  = nullptr;
    void* grad_weight_             = nullptr;
    float* grad_alpha_             = nullptr;
    float* grad_bias_              = nullptr;
    int rows_                      = 0;
    int outputs_                   = 0;
    int num_streams_               = 0;
    int reduction_                 = 0;
    float eps_                     = 0.0F;
    bool ordered_                  = false;
    float compute_h_eps_           = 0.0F;
    std::uint64_t workspace_bytes_ = 0;
};

class MixedFp32ProjRmsComputeHBwdMmacGradX final
    : public MixedFp32ProjRmsComputeHBwdBase<MixedFp32ProjRmsComputeHBwdMmacGradX> {
  public:
    using MixedFp32ProjRmsComputeHBwdBase<MixedFp32ProjRmsComputeHBwdMmacGradX>::MixedFp32ProjRmsComputeHBwdBase;
    static constexpr const char* kName = "MixedFp32ProjRmsComputeHBwdMmacGradX";
    static constexpr bool kMmacGradX   = true;
};

class MixedFp32ProjRmsComputeHBwd final : public MixedFp32ProjRmsComputeHBwdBase<MixedFp32ProjRmsComputeHBwd> {
  public:
    using MixedFp32ProjRmsComputeHBwdBase<MixedFp32ProjRmsComputeHBwd>::MixedFp32ProjRmsComputeHBwdBase;
    static constexpr const char* kName = "MixedFp32ProjRmsComputeHBwd";
    static constexpr bool kPortable    = true;
};

class MixedFp32ProjRmsComputeHBwdMmac final : public MixedFp32ProjRmsComputeHBwdBase<MixedFp32ProjRmsComputeHBwdMmac> {
  public:
    using MixedFp32ProjRmsComputeHBwdBase<MixedFp32ProjRmsComputeHBwdMmac>::MixedFp32ProjRmsComputeHBwdBase;
    static constexpr const char* kName = "MixedFp32ProjRmsComputeHBwdMmac";
    static constexpr bool kMmac        = true;
};

}  // namespace mhc
}  // namespace ftrain

#endif
