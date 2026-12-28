// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_PROJ_RMS_BWD_GENERIC_PROJ_RMS_BWD_HPP_
#define FTRAIN_MHC_PROJ_RMS_BWD_GENERIC_PROJ_RMS_BWD_HPP_

#include <cstdint>

#include "flash_train/mhc/proj_rms_bwd.hpp"

namespace ftrain {
namespace mhc {

// The projection RMS backward for any problem whose ports it can read: a thread per weight element with
// the rows' sum, and a thread per x element with the projection gradient's product plus the r
// gradient's term off the saved r, in FP32 and 64-bit offsets. A Plan takes it first, before the finds
// add theirs.
class GenericProjRmsBwd final : public Primitive {
  public:
    static const char* name() { return "GenericProjRmsBwd"; }

    // Whether grad_proj, grad_r, x, weight, r, grad_x and grad_weight are each in FP32, FP16 or BF16.
    static bool isApplicable(const ProjRmsBwdProblem& problem);

    explicit GenericProjRmsBwd(const ProjRmsBwdProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const void* grad_proj_;
    const void* grad_r_;
    const void* x_;
    const void* weight_;
    const void* r_;
    void* grad_x_;
    void* grad_weight_;
    FTrainDataType grad_proj_type_;
    FTrainDataType grad_r_type_;
    FTrainDataType x_type_;
    FTrainDataType weight_type_;
    FTrainDataType r_type_;
    FTrainDataType grad_x_type_;
    FTrainDataType grad_weight_type_;
    std::uint64_t rows_;
    std::uint64_t outputs_;
    std::uint64_t reduction_;
    float eps_;
};

}  // namespace mhc
}  // namespace ftrain

#endif
