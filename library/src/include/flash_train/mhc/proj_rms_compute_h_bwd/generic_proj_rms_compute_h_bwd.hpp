// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_PROJ_RMS_COMPUTE_H_BWD_GENERIC_PROJ_RMS_COMPUTE_H_BWD_HPP_
#define FTRAIN_MHC_PROJ_RMS_COMPUTE_H_BWD_GENERIC_PROJ_RMS_COMPUTE_H_BWD_HPP_

#include <cstdint>

#include "flash_train/mhc/proj_rms_compute_h_bwd.hpp"

namespace ftrain {
namespace mhc {

// The projection RMS and compute-H backward for any problem whose ports it can read: the pre-activation
// gradients off the saved activations, then a thread per weight element, a block per row of grad_x and
// one block for the bias and alpha gradients, in FP32 and 64-bit offsets. A Plan takes it first, before
// the finds add theirs.
class GenericProjRmsComputeHBwd final : public Primitive {
  public:
    static const char* name() { return "GenericProjRmsComputeHBwd"; }

    // Whether grad_h_pre, grad_h_post, grad_h_res, grad_r, h_pre, h_post, proj, r, x, weight, grad_x
    // and grad_weight are each in FP32, FP16 or BF16.
    static bool isApplicable(const ProjRmsComputeHBwdProblem& problem);

    explicit GenericProjRmsComputeHBwd(const ProjRmsComputeHBwdProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const void* grad_h_pre_;
    const void* grad_h_post_;
    const void* grad_h_res_;
    const void* grad_r_;
    const void* h_pre_;
    const void* h_post_;
    const void* proj_;
    const void* r_;
    const void* x_;
    const void* weight_;
    const float* alpha_pre_;
    const float* alpha_post_;
    const float* alpha_res_;
    void* grad_x_;
    void* grad_weight_;
    float* grad_bias_;
    float* grad_alpha_;
    FTrainDataType grad_h_pre_type_;
    FTrainDataType grad_h_post_type_;
    FTrainDataType grad_h_res_type_;
    FTrainDataType grad_r_type_;
    FTrainDataType h_pre_type_;
    FTrainDataType h_post_type_;
    FTrainDataType proj_type_;
    FTrainDataType r_type_;
    FTrainDataType x_type_;
    FTrainDataType weight_type_;
    FTrainDataType grad_x_type_;
    FTrainDataType grad_weight_type_;
    std::uint64_t rows_;
    std::uint64_t outputs_;
    std::uint64_t streams_;
    std::uint64_t reduction_;
    float eps_;
    float compute_h_eps_;
};

}  // namespace mhc
}  // namespace ftrain

#endif
