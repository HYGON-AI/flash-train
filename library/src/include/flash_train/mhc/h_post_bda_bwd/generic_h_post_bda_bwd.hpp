// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_H_POST_BDA_BWD_GENERIC_H_POST_BDA_BWD_HPP_
#define FTRAIN_MHC_H_POST_BDA_BWD_GENERIC_H_POST_BDA_BWD_HPP_

#include <cstdint>

#include "flash_train/mhc/h_post_bda_bwd.hpp"

namespace ftrain {
namespace mhc {

// The H-post BDA backward for any problem whose ports it can read: a thread per gradient element with
// its product of the forward's operands, the bias gradient summed over the rows, in FP32 and 64-bit
// offsets; a null grad_bias is left alone. A Plan takes it first, before the finds add theirs.
class GenericHPostBdaBwd final : public Primitive {
  public:
    static const char* name() { return "GenericHPostBdaBwd"; }

    // Whether grad_output, residual, x, h_res, h_post, grad_residual, grad_x, grad_h_res, grad_h_post
    // and grad_bias are each in FP32, FP16 or BF16.
    static bool isApplicable(const HPostBdaBwdProblem& problem);

    explicit GenericHPostBdaBwd(const HPostBdaBwdProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const void* grad_output_;
    const void* residual_;
    const void* x_;
    const float* bias_;
    const void* h_res_;
    const void* h_post_;
    void* grad_residual_;
    void* grad_x_;
    void* grad_h_res_;
    void* grad_h_post_;
    void* grad_bias_;
    FTrainDataType grad_output_type_;
    FTrainDataType residual_type_;
    FTrainDataType x_type_;
    FTrainDataType h_res_type_;
    FTrainDataType h_post_type_;
    FTrainDataType grad_residual_type_;
    FTrainDataType grad_x_type_;
    FTrainDataType grad_h_res_type_;
    FTrainDataType grad_h_post_type_;
    FTrainDataType grad_bias_type_;
    std::uint64_t rows_;
    std::uint64_t streams_;
    std::uint64_t channels_;
};

}  // namespace mhc
}  // namespace ftrain

#endif
