// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_H_POST_BDA_FWD_FP32_H_POST_BDA_FWD_HPP_
#define FTRAIN_MHC_H_POST_BDA_FWD_FP32_H_POST_BDA_FWD_HPP_

#include <cstdint>

#include "flash_train/mhc/h_post_bda_fwd.hpp"

namespace ftrain {
namespace mhc {

using Fp32HPostBdaFwdLaunch = bool (*)(hipStream_t stream, const void* h_res, const void* residual, const void* h_post,
                                       const void* x, const float* bias, void* output, int batch_rows, int num_streams,
                                       int channels, bool has_bias);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<class Implementation, int STREAMS>
bool launchFp32HPostBdaFwd(hipStream_t stream, const void* h_res, const void* residual, const void* h_post,
                           const void* x, const float* bias, void* output, int batch_rows, int num_streams,
                           int channels, bool has_bias);

// One dtype chain of the HPostBdaFwd family: the ported residual-mixing and
// expansion forward, no workspace.
template<class Implementation>
class Fp32HPostBdaFwdBase : public Primitive {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr bool kTiled      = false;
    static constexpr bool kGeneric    = false;
    static constexpr bool kVectorized = false;

    static const char* name() noexcept { return Implementation::kName; }

    static bool isApplicable(const HPostBdaFwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Fp32HPostBdaFwdBase(const HPostBdaFwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    Fp32HPostBdaFwdLaunch launch_ = nullptr;

    const void* h_res_    = nullptr;
    const void* residual_ = nullptr;
    const void* h_post_   = nullptr;
    const void* x_        = nullptr;
    const float* bias_    = nullptr;
    void* output_         = nullptr;
    int batch_stride_     = 0;
    int num_streams_      = 0;
    int channels_         = 0;
    bool has_bias_        = false;
};

class Fp32HPostBdaFwd final : public Fp32HPostBdaFwdBase<Fp32HPostBdaFwd> {
  public:
    using Fp32HPostBdaFwdBase<Fp32HPostBdaFwd>::Fp32HPostBdaFwdBase;
    static constexpr const char* kName = "Fp32HPostBdaFwd";
    static constexpr bool kTiled       = true;
};

class Fp32HPostBdaFwdVectorized final : public Fp32HPostBdaFwdBase<Fp32HPostBdaFwdVectorized> {
  public:
    using Fp32HPostBdaFwdBase<Fp32HPostBdaFwdVectorized>::Fp32HPostBdaFwdBase;
    static constexpr const char* kName = "Fp32HPostBdaFwdVectorized";
    static constexpr bool kVectorized  = true;
};

class Fp32HPostBdaFwdGeneric final : public Fp32HPostBdaFwdBase<Fp32HPostBdaFwdGeneric> {
  public:
    using Fp32HPostBdaFwdBase<Fp32HPostBdaFwdGeneric>::Fp32HPostBdaFwdBase;
    static constexpr const char* kName = "Fp32HPostBdaFwdGeneric";
    static constexpr bool kGeneric     = true;
};

}  // namespace mhc
}  // namespace ftrain

#endif
