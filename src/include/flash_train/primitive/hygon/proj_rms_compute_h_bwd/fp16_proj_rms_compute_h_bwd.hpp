// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_PRIMITIVE_HYGON_PROJ_RMS_COMPUTE_H_BWD_FP16_PROJ_RMS_COMPUTE_H_BWD_HPP_
#define FTRAIN_PRIMITIVE_HYGON_PROJ_RMS_COMPUTE_H_BWD_FP16_PROJ_RMS_COMPUTE_H_BWD_HPP_

#include <cstdint>
#include <memory>

#include "flash_train/common.h"

#include "flash_train/family/proj_rms_compute_h_bwd/problem.hpp"
#include "flash_train/primitive.hpp"

namespace ftrain {

// Defined in fp16_proj_rms_compute_h_bwd.hip.
template<class Implementation>
std::uint64_t fp16ProjRmsComputeHBwdWorkspaceFloats(int rows, int outputs, int reduction);
void fp16ProjRmsComputeHBwdZeroMemory(FTrainStream stream, void* memory, std::uint64_t bytes);
template<class Implementation>
bool launchFp16ProjRmsComputeHBwd(FTrainStream stream, const void* grad_h_pre, const void* grad_h_post,
                                  const void* grad_h_res, const void* grad_r, const void* h_pre, const void* h_post,
                                  const void* proj, const void* r, const void* x, const void* weight,
                                  const float* alpha_pre, const float* alpha_post, const float* alpha_res, void* grad_x,
                                  void* grad_weight, float* grad_alpha, float* grad_bias, float* workspace, int rows,
                                  int outputs, int num_streams, int reduction, float eps, float compute_h_eps, bool ordered, bool fp32_projection);

// One dtype chain of the ProjRmsComputeHBwd family: the ported backward, whose
// gradient preparation needs a caller-owned float scratch the kernel sizes
// from the problem, so the Primitive reserves it here.
template<class Implementation>
class Fp16ProjRmsComputeHBwdBase : public Primitive<ProjRmsComputeHBwdProblem> {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr bool kPortable  = false;
    static constexpr bool kMmac      = false;
    static constexpr bool kMmacGradX = false;

    const char* getName() const noexcept override;
    std::unique_ptr<PrimitiveBase> clone() const override;
    Result isApplicable(const ProjRmsComputeHBwdProblem& problem, const Constraints& constraints) const override;
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;
    void configure(const ProjRmsComputeHBwdProblem& problem) override;

  protected:
    Fp16ProjRmsComputeHBwdBase()                                  = default;
    Fp16ProjRmsComputeHBwdBase(const Fp16ProjRmsComputeHBwdBase&) = default;

  private:
    void executeImpl(const Resources& resources) override;

    const void* grad_h_pre_        = nullptr;
    const void* grad_h_post_       = nullptr;
    const void* grad_h_res_        = nullptr;
    const void* grad_r_            = nullptr;
    const void* h_pre_             = nullptr;
    const void* h_post_            = nullptr;
    const void* proj_              = nullptr;
    bool fp32_projection_ = false;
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

class Fp16ProjRmsComputeHBwdMmacGradX final : public Fp16ProjRmsComputeHBwdBase<Fp16ProjRmsComputeHBwdMmacGradX> {
  public:
    static constexpr const char* kName = "Fp16ProjRmsComputeHBwdMmacGradX";
    static constexpr bool kMmacGradX   = true;
};

class Fp16ProjRmsComputeHBwd final : public Fp16ProjRmsComputeHBwdBase<Fp16ProjRmsComputeHBwd> {
  public:
    static constexpr const char* kName = "Fp16ProjRmsComputeHBwd";
    static constexpr bool kPortable    = true;
};

class Fp16ProjRmsComputeHBwdMmac final : public Fp16ProjRmsComputeHBwdBase<Fp16ProjRmsComputeHBwdMmac> {
  public:
    static constexpr const char* kName = "Fp16ProjRmsComputeHBwdMmac";
    static constexpr bool kMmac        = true;
};

}  // namespace ftrain

#endif
