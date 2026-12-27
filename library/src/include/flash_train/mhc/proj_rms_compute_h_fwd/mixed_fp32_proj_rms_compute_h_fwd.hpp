// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_PROJ_RMS_COMPUTE_H_FWD_MIXED_FP32_PROJ_RMS_COMPUTE_H_FWD_HPP_
#define FTRAIN_MHC_PROJ_RMS_COMPUTE_H_FWD_MIXED_FP32_PROJ_RMS_COMPUTE_H_FWD_HPP_

#include <cstdint>

#include "flash_train/mhc/proj_rms_compute_h_fwd.hpp"

namespace ftrain {
namespace mhc {

template<class Implementation>
std::uint64_t mixedFp32ProjRmsComputeHFwdWorkspaceBytes(int rows, int outputs, int reduction, bool compute_h);
using MixedFp32ProjRmsComputeHFwdLaunch = bool (*)(hipStream_t stream, const void* x, const void* weight, void* proj,
                                                   void* r, const float* alpha_pre, const float* alpha_post,
                                                   const float* alpha_res, const float* bias, void* h_pre, void* h_post,
                                                   void* h_res, int rows, int outputs, int num_streams, int reduction,
                                                   float eps, float compute_h_eps, void* workspace,
                                                   FTrainDataType x_type, FTrainDataType weight_type);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<class Implementation, FTrainDataType X_TYPE, FTrainDataType W_TYPE, bool FP32_STATE = false>
bool launchMixedFp32ProjRmsComputeHFwd(hipStream_t stream, const void* x, const void* weight, void* proj, void* r,
                                       const float* alpha_pre, const float* alpha_post, const float* alpha_res,
                                       const float* bias, void* h_pre, void* h_post, void* h_res, int rows, int outputs,
                                       int num_streams, int reduction, float eps, float compute_h_eps, void* workspace,
                                       FTrainDataType x_type, FTrainDataType weight_type);

// One dtype chain of the ProjRmsComputeHFwd family: the ported single launch
// that produces the projection, the RMS factor, and the activation split.
template<class Implementation>
class MixedFp32ProjRmsComputeHFwdBase : public Primitive {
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
    static constexpr bool kAllOutputSplit      = false;

    static const char* name() noexcept { return Implementation::kName; }

    static bool isApplicable(const ProjRmsComputeHFwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit MixedFp32ProjRmsComputeHFwdBase(const ProjRmsComputeHFwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    FTrainDataType x_type_      = FTRAIN_DATA_TYPE_INVALID;
    FTrainDataType weight_type_ = FTRAIN_DATA_TYPE_INVALID;

    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    MixedFp32ProjRmsComputeHFwdLaunch launch_ = nullptr;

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
    int rows_                      = 0;
    int outputs_                   = 0;
    int num_streams_               = 0;
    int reduction_                 = 0;
    float eps_                     = 0.0F;
    float compute_h_eps_           = 0.0F;
};

class MixedFp32ProjRmsComputeHFwdAllOutputSplit2 final
    : public MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdAllOutputSplit2> {
  public:
    using MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdAllOutputSplit2>::MixedFp32ProjRmsComputeHFwdBase;
    static constexpr const char* kName    = "MixedFp32ProjRmsComputeHFwdAllOutputSplit2";
    static constexpr int kSplit           = 2;
    static constexpr bool kAllOutputSplit = true;
};

class MixedFp32ProjRmsComputeHFwdAllOutputSplit4 final
    : public MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdAllOutputSplit4> {
  public:
    using MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdAllOutputSplit4>::MixedFp32ProjRmsComputeHFwdBase;
    static constexpr const char* kName    = "MixedFp32ProjRmsComputeHFwdAllOutputSplit4";
    static constexpr int kSplit           = 4;
    static constexpr bool kAllOutputSplit = true;
};

class MixedFp32ProjRmsComputeHFwdAllOutputSplit8 final
    : public MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdAllOutputSplit8> {
  public:
    using MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdAllOutputSplit8>::MixedFp32ProjRmsComputeHFwdBase;
    static constexpr const char* kName    = "MixedFp32ProjRmsComputeHFwdAllOutputSplit8";
    static constexpr int kSplit           = 8;
    static constexpr bool kAllOutputSplit = true;
};

class MixedFp32ProjRmsComputeHFwdAllOutputSplit16 final
    : public MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdAllOutputSplit16> {
  public:
    using MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdAllOutputSplit16>::MixedFp32ProjRmsComputeHFwdBase;
    static constexpr const char* kName    = "MixedFp32ProjRmsComputeHFwdAllOutputSplit16";
    static constexpr int kSplit           = 16;
    static constexpr bool kAllOutputSplit = true;
};

class MixedFp32ProjRmsComputeHFwdV2FullK final
    : public MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdV2FullK> {
  public:
    using MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdV2FullK>::MixedFp32ProjRmsComputeHFwdBase;
    static constexpr const char* kName = "MixedFp32ProjRmsComputeHFwdV2FullK";
    static constexpr bool kV2FullK     = true;
};

class MixedFp32ProjRmsComputeHFwdV2ConflictFreeFullK final
    : public MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdV2ConflictFreeFullK> {
  public:
    using MixedFp32ProjRmsComputeHFwdBase<
        MixedFp32ProjRmsComputeHFwdV2ConflictFreeFullK>::MixedFp32ProjRmsComputeHFwdBase;
    static constexpr const char* kName         = "MixedFp32ProjRmsComputeHFwdV2ConflictFreeFullK";
    static constexpr bool kV2ConflictFreeFullK = true;
};

class MixedFp32ProjRmsComputeHFwd final : public MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwd> {
  public:
    using MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwd>::MixedFp32ProjRmsComputeHFwdBase;
    static constexpr const char* kName = "MixedFp32ProjRmsComputeHFwd";
    static constexpr bool kSplit1      = true;
};

class MixedFp32ProjRmsComputeHFwdSplit2 final
    : public MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdSplit2> {
  public:
    using MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdSplit2>::MixedFp32ProjRmsComputeHFwdBase;
    static constexpr const char* kName = "MixedFp32ProjRmsComputeHFwdSplit2";
    static constexpr bool kSplit2      = true;
    static constexpr int kSplit        = 2;
};

class MixedFp32ProjRmsComputeHFwdSplit4 final
    : public MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdSplit4> {
  public:
    using MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdSplit4>::MixedFp32ProjRmsComputeHFwdBase;
    static constexpr const char* kName = "MixedFp32ProjRmsComputeHFwdSplit4";
    static constexpr bool kSplit4      = true;
    static constexpr int kSplit        = 4;
};

class MixedFp32ProjRmsComputeHFwdSplit8 final
    : public MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdSplit8> {
  public:
    using MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdSplit8>::MixedFp32ProjRmsComputeHFwdBase;
    static constexpr const char* kName = "MixedFp32ProjRmsComputeHFwdSplit8";
    static constexpr bool kSplit8      = true;
    static constexpr int kSplit        = 8;
};

class MixedFp32ProjRmsComputeHFwdV2 final : public MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdV2> {
  public:
    using MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdV2>::MixedFp32ProjRmsComputeHFwdBase;
    static constexpr const char* kName = "MixedFp32ProjRmsComputeHFwdV2";
    static constexpr bool kV2          = true;
};

class MixedFp32ProjRmsComputeHFwdV2ConflictFree final
    : public MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdV2ConflictFree> {
  public:
    using MixedFp32ProjRmsComputeHFwdBase<MixedFp32ProjRmsComputeHFwdV2ConflictFree>::MixedFp32ProjRmsComputeHFwdBase;
    static constexpr const char* kName    = "MixedFp32ProjRmsComputeHFwdV2ConflictFree";
    static constexpr bool kV2ConflictFree = true;
};

}  // namespace mhc
}  // namespace ftrain

#endif
