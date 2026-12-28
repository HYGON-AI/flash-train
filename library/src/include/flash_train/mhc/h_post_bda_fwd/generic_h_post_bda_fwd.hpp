// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_H_POST_BDA_FWD_GENERIC_H_POST_BDA_FWD_HPP_
#define FTRAIN_MHC_H_POST_BDA_FWD_GENERIC_H_POST_BDA_FWD_HPP_

#include <cstdint>

#include "flash_train/mhc/h_post_bda_fwd.hpp"

namespace ftrain {
namespace mhc {

// The H-post BDA forward for any problem whose ports it can read: a thread per output element with the
// stream's product with h_res' row and its scaled channel values, in FP32 and 64-bit offsets. A Plan
// takes it first, before the finds add theirs.
class GenericHPostBdaFwd final : public Primitive {
  public:
    static const char* name() { return "GenericHPostBdaFwd"; }

    // Whether h_res, residual, h_post, x and output are each in FP32, FP16 or BF16.
    static bool isApplicable(const HPostBdaFwdProblem& problem);

    explicit GenericHPostBdaFwd(const HPostBdaFwdProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const void* h_res_;
    const void* residual_;
    const void* h_post_;
    const void* x_;
    const float* bias_;
    void* output_;
    FTrainDataType h_res_type_;
    FTrainDataType residual_type_;
    FTrainDataType h_post_type_;
    FTrainDataType x_type_;
    FTrainDataType output_type_;
    std::uint64_t rows_;
    std::uint64_t streams_;
    std::uint64_t channels_;
};

}  // namespace mhc
}  // namespace ftrain

#endif
