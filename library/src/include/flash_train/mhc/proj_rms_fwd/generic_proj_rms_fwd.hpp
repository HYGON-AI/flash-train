// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_PROJ_RMS_FWD_GENERIC_PROJ_RMS_FWD_HPP_
#define FTRAIN_MHC_PROJ_RMS_FWD_GENERIC_PROJ_RMS_FWD_HPP_

#include <cstdint>

#include "flash_train/mhc/proj_rms_fwd.hpp"

namespace ftrain {
namespace mhc {

// The projection RMS forward for any problem whose x, weight, proj and r it can read: a thread per
// projection element with its dot product, and a thread per row with the norm, in FP32 and 64-bit
// offsets. A Plan takes it first, before the finds add theirs.
class GenericProjRmsFwd final : public Primitive {
  public:
    static const char* name() { return "GenericProjRmsFwd"; }

    // Whether x, weight, proj and r are each in FP32, FP16 or BF16.
    static bool isApplicable(const ProjRmsFwdProblem& problem);

    explicit GenericProjRmsFwd(const ProjRmsFwdProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const void* x_;
    const void* weight_;
    void* proj_;
    void* r_;
    FTrainDataType x_type_;
    FTrainDataType weight_type_;
    FTrainDataType proj_type_;
    FTrainDataType r_type_;
    std::uint64_t rows_;
    std::uint64_t outputs_;
    std::uint64_t reduction_;
    float eps_;
};

}  // namespace mhc
}  // namespace ftrain

#endif
