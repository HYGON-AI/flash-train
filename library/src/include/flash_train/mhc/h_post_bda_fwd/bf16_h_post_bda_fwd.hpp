// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_H_POST_BDA_FWD_BF16_H_POST_BDA_FWD_HPP_
#define FTRAIN_MHC_H_POST_BDA_FWD_BF16_H_POST_BDA_FWD_HPP_

#include <cstdint>

#include "flash_train/mhc/h_post_bda_fwd.hpp"

namespace ftrain {
namespace mhc {

using Bf16HPostBdaFwdLaunch = bool (*)(hipStream_t stream, const void* h_res, const void* residual, const void* h_post,
                                       const void* x, const float* bias, void* output, int batch_rows, int num_streams,
                                       int channels, bool has_bias);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<class Implementation, int STREAMS, bool FP32_MAPPING = false>
bool launchBf16HPostBdaFwd(hipStream_t stream, const void* h_res, const void* residual, const void* h_post,
                           const void* x, const float* bias, void* output, int batch_rows, int num_streams,
                           int channels, bool has_bias);

// One dtype chain of the HPostBdaFwd family: the ported residual-mixing and
// expansion forward, no workspace.
template<class Implementation>
class Bf16HPostBdaFwdBase : public Primitive {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr bool kTiled      = false;
    static constexpr bool kGeneric    = false;
    static constexpr bool kVectorized = false;

    static const char* name() noexcept { return Implementation::kName; }

    static bool isApplicable(const HPostBdaFwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Bf16HPostBdaFwdBase(const HPostBdaFwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    Bf16HPostBdaFwdLaunch launch_ = nullptr;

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

class Bf16HPostBdaFwd final : public Bf16HPostBdaFwdBase<Bf16HPostBdaFwd> {
  public:
    using Bf16HPostBdaFwdBase<Bf16HPostBdaFwd>::Bf16HPostBdaFwdBase;
    static constexpr const char* kName = "Bf16HPostBdaFwd";
    static constexpr bool kTiled       = true;
};

class Bf16HPostBdaFwdVectorized final : public Bf16HPostBdaFwdBase<Bf16HPostBdaFwdVectorized> {
  public:
    using Bf16HPostBdaFwdBase<Bf16HPostBdaFwdVectorized>::Bf16HPostBdaFwdBase;
    static constexpr const char* kName = "Bf16HPostBdaFwdVectorized";
    static constexpr bool kVectorized  = true;
};

class Bf16HPostBdaFwdGeneric final : public Bf16HPostBdaFwdBase<Bf16HPostBdaFwdGeneric> {
  public:
    using Bf16HPostBdaFwdBase<Bf16HPostBdaFwdGeneric>::Bf16HPostBdaFwdBase;
    static constexpr const char* kName = "Bf16HPostBdaFwdGeneric";
    static constexpr bool kGeneric     = true;
};

}  // namespace mhc
}  // namespace ftrain

#endif
