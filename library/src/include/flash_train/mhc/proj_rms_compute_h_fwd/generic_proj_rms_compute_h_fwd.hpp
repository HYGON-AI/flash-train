// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_PROJ_RMS_COMPUTE_H_FWD_GENERIC_PROJ_RMS_COMPUTE_H_FWD_HPP_
#define FTRAIN_MHC_PROJ_RMS_COMPUTE_H_FWD_GENERIC_PROJ_RMS_COMPUTE_H_FWD_HPP_

#include <cstdint>

#include "flash_train/mhc/proj_rms_compute_h_fwd.hpp"

namespace ftrain {
namespace mhc {

// The projection RMS and compute-H forward for any problem whose ports it can read: a block per row
// with the row's norm by the block's sum, then a thread per column with its projection and activation,
// in FP32 and 64-bit offsets. A Plan takes it first, before the finds add theirs.
class GenericProjRmsComputeHFwd final : public Primitive {
  public:
    static const char* name() { return "GenericProjRmsComputeHFwd"; }

    // Whether x, weight, proj, r, h_pre, h_post and h_res are each in FP32, FP16 or BF16.
    static bool isApplicable(const ProjRmsComputeHFwdProblem& problem);

    explicit GenericProjRmsComputeHFwd(const ProjRmsComputeHFwdProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const void* x_;
    const void* weight_;
    const float* alpha_pre_;
    const float* alpha_post_;
    const float* alpha_res_;
    const float* bias_;
    void* proj_;
    void* r_;
    void* h_pre_;
    void* h_post_;
    void* h_res_;
    FTrainDataType x_type_;
    FTrainDataType weight_type_;
    FTrainDataType proj_type_;
    FTrainDataType r_type_;
    FTrainDataType h_pre_type_;
    FTrainDataType h_post_type_;
    FTrainDataType h_res_type_;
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
