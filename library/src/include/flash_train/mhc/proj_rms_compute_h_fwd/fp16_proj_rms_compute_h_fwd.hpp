// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_PROJ_RMS_COMPUTE_H_FWD_FP16_PROJ_RMS_COMPUTE_H_FWD_HPP_
#define FTRAIN_MHC_PROJ_RMS_COMPUTE_H_FWD_FP16_PROJ_RMS_COMPUTE_H_FWD_HPP_

#include <cstdint>

#include "flash_train/mhc/proj_rms_compute_h_fwd.hpp"

namespace ftrain {
namespace mhc {

template<class Implementation>
std::uint64_t fp16ProjRmsComputeHFwdWorkspaceBytes(int rows, int outputs, int reduction, bool compute_h);
template<class Implementation>
bool launchFp16ProjRmsComputeHFwd(hipStream_t stream, const void* x, const void* weight, void* proj, void* r,
                                  const float* alpha_pre, const float* alpha_post, const float* alpha_res,
                                  const float* bias, void* h_pre, void* h_post, void* h_res, int rows, int outputs,
                                  int num_streams, int reduction, float eps, float compute_h_eps, void* workspace,
                                  bool fp32_projection);

// One dtype chain of the ProjRmsComputeHFwd family: the ported single launch
// that produces the projection, the RMS factor, and the activation split.
template<class Implementation>
class Fp16ProjRmsComputeHFwdBase : public Primitive {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr int kSplit                = 1;
    static constexpr bool kSplit1              = false;
    static constexpr bool kSplit2              = false;
    static constexpr bool kSplit4              = false;
    static constexpr bool kSplit8              = false;
    static constexpr bool kV2                  = false;
    static constexpr bool kV2ConflictFree      = false;
    static constexpr bool kV2FullK             = false;
    static constexpr bool kV2ConflictFreeFullK = false;

    static const char* name() noexcept { return Implementation::kName; }

    static bool isApplicable(const ProjRmsComputeHFwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Fp16ProjRmsComputeHFwdBase(const ProjRmsComputeHFwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;

    std::uint64_t workspace_bytes_ = 0;
    const void* x_                 = nullptr;
    const void* weight_            = nullptr;
    const float* alpha_pre_        = nullptr;
    const float* alpha_post_       = nullptr;
    const float* alpha_res_        = nullptr;
    const float* bias_             = nullptr;
    void* h_pre_                   = nullptr;
    void* h_post_                  = nullptr;
    void* h_res_                   = nullptr;
    void* r_                       = nullptr;
    void* proj_                    = nullptr;
    bool fp32_projection_          = false;
    int rows_                      = 0;
    int outputs_                   = 0;
    int num_streams_               = 0;
    int reduction_                 = 0;
    float eps_                     = 0.0F;
    float compute_h_eps_           = 0.0F;
};

class Fp16ProjRmsComputeHFwdV2FullK final : public Fp16ProjRmsComputeHFwdBase<Fp16ProjRmsComputeHFwdV2FullK> {
  public:
    using Fp16ProjRmsComputeHFwdBase<Fp16ProjRmsComputeHFwdV2FullK>::Fp16ProjRmsComputeHFwdBase;
    static constexpr const char* kName = "Fp16ProjRmsComputeHFwdV2FullK";
    static constexpr bool kV2FullK     = true;
};

class Fp16ProjRmsComputeHFwdV2ConflictFreeFullK final
    : public Fp16ProjRmsComputeHFwdBase<Fp16ProjRmsComputeHFwdV2ConflictFreeFullK> {
  public:
    using Fp16ProjRmsComputeHFwdBase<Fp16ProjRmsComputeHFwdV2ConflictFreeFullK>::Fp16ProjRmsComputeHFwdBase;
    static constexpr const char* kName         = "Fp16ProjRmsComputeHFwdV2ConflictFreeFullK";
    static constexpr bool kV2ConflictFreeFullK = true;
};

class Fp16ProjRmsComputeHFwd final : public Fp16ProjRmsComputeHFwdBase<Fp16ProjRmsComputeHFwd> {
  public:
    using Fp16ProjRmsComputeHFwdBase<Fp16ProjRmsComputeHFwd>::Fp16ProjRmsComputeHFwdBase;
    static constexpr const char* kName = "Fp16ProjRmsComputeHFwd";
    static constexpr bool kSplit1      = true;
};

class Fp16ProjRmsComputeHFwdSplit2 final : public Fp16ProjRmsComputeHFwdBase<Fp16ProjRmsComputeHFwdSplit2> {
  public:
    using Fp16ProjRmsComputeHFwdBase<Fp16ProjRmsComputeHFwdSplit2>::Fp16ProjRmsComputeHFwdBase;
    static constexpr const char* kName = "Fp16ProjRmsComputeHFwdSplit2";
    static constexpr bool kSplit2      = true;
    static constexpr int kSplit        = 2;
};

class Fp16ProjRmsComputeHFwdSplit4 final : public Fp16ProjRmsComputeHFwdBase<Fp16ProjRmsComputeHFwdSplit4> {
  public:
    using Fp16ProjRmsComputeHFwdBase<Fp16ProjRmsComputeHFwdSplit4>::Fp16ProjRmsComputeHFwdBase;
    static constexpr const char* kName = "Fp16ProjRmsComputeHFwdSplit4";
    static constexpr bool kSplit4      = true;
    static constexpr int kSplit        = 4;
};

class Fp16ProjRmsComputeHFwdSplit8 final : public Fp16ProjRmsComputeHFwdBase<Fp16ProjRmsComputeHFwdSplit8> {
  public:
    using Fp16ProjRmsComputeHFwdBase<Fp16ProjRmsComputeHFwdSplit8>::Fp16ProjRmsComputeHFwdBase;
    static constexpr const char* kName = "Fp16ProjRmsComputeHFwdSplit8";
    static constexpr bool kSplit8      = true;
    static constexpr int kSplit        = 8;
};

class Fp16ProjRmsComputeHFwdV2 final : public Fp16ProjRmsComputeHFwdBase<Fp16ProjRmsComputeHFwdV2> {
  public:
    using Fp16ProjRmsComputeHFwdBase<Fp16ProjRmsComputeHFwdV2>::Fp16ProjRmsComputeHFwdBase;
    static constexpr const char* kName = "Fp16ProjRmsComputeHFwdV2";
    static constexpr bool kV2          = true;
};

class Fp16ProjRmsComputeHFwdV2ConflictFree final
    : public Fp16ProjRmsComputeHFwdBase<Fp16ProjRmsComputeHFwdV2ConflictFree> {
  public:
    using Fp16ProjRmsComputeHFwdBase<Fp16ProjRmsComputeHFwdV2ConflictFree>::Fp16ProjRmsComputeHFwdBase;
    static constexpr const char* kName    = "Fp16ProjRmsComputeHFwdV2ConflictFree";
    static constexpr bool kV2ConflictFree = true;
};

}  // namespace mhc
}  // namespace ftrain

#endif
