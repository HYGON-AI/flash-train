// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_PROJ_RMS_FWD_FP32_PROJ_RMS_FWD_HPP_
#define FTRAIN_MHC_PROJ_RMS_FWD_FP32_PROJ_RMS_FWD_HPP_

#include <cstdint>

#include "flash_train/mhc/proj_rms_fwd.hpp"

namespace ftrain {
namespace mhc {

template<class Implementation>
std::uint64_t fp32ProjRmsFwdWorkspaceBytes(int rows, int outputs, int reduction, bool compute_h);
template<class Implementation>
bool launchFp32ProjRmsFwd(hipStream_t stream, const void* x, const void* weight, void* proj, void* r, int rows,
                          int outputs, int reduction, float eps, void* workspace);

// One dtype chain of the ProjRmsFwd family: the ported fused projection plus
// RMS factor, with caller-owned scratch for split-K.
template<class Implementation>
class Fp32ProjRmsFwdBase : public Primitive {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr bool kMaskedSplit = false;
    static constexpr int kSplit        = 1;
    static constexpr bool kSplit1      = false;
    static constexpr bool kSplit2      = false;
    static constexpr bool kSplit4      = false;
    static constexpr bool kSplit8      = false;

    static const char* name() noexcept { return Implementation::kName; }

    static bool isApplicable(const ProjRmsFwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Fp32ProjRmsFwdBase(const ProjRmsFwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;

    std::uint64_t workspace_bytes_ = 0;
    const void* x_                 = nullptr;
    const void* weight_            = nullptr;
    void* proj_                    = nullptr;
    void* r_                       = nullptr;
    int rows_                      = 0;
    int outputs_                   = 0;
    int reduction_                 = 0;
    float eps_                     = 0.0F;
};

class Fp32ProjRmsFwd final : public Fp32ProjRmsFwdBase<Fp32ProjRmsFwd> {
  public:
    using Fp32ProjRmsFwdBase<Fp32ProjRmsFwd>::Fp32ProjRmsFwdBase;
    static constexpr const char* kName = "Fp32ProjRmsFwd";
    static constexpr bool kSplit1      = true;
};

class Fp32ProjRmsFwdSplit2 final : public Fp32ProjRmsFwdBase<Fp32ProjRmsFwdSplit2> {
  public:
    using Fp32ProjRmsFwdBase<Fp32ProjRmsFwdSplit2>::Fp32ProjRmsFwdBase;
    static constexpr const char* kName = "Fp32ProjRmsFwdSplit2";
    static constexpr bool kSplit2      = true;
    static constexpr int kSplit        = 2;
};

class Fp32ProjRmsFwdSplit4 final : public Fp32ProjRmsFwdBase<Fp32ProjRmsFwdSplit4> {
  public:
    using Fp32ProjRmsFwdBase<Fp32ProjRmsFwdSplit4>::Fp32ProjRmsFwdBase;
    static constexpr const char* kName = "Fp32ProjRmsFwdSplit4";
    static constexpr bool kSplit4      = true;
    static constexpr int kSplit        = 4;
};

class Fp32ProjRmsFwdSplit8 final : public Fp32ProjRmsFwdBase<Fp32ProjRmsFwdSplit8> {
  public:
    using Fp32ProjRmsFwdBase<Fp32ProjRmsFwdSplit8>::Fp32ProjRmsFwdBase;
    static constexpr const char* kName = "Fp32ProjRmsFwdSplit8";
    static constexpr bool kSplit8      = true;
    static constexpr int kSplit        = 8;
};

template<int Parts>
class Fp32ProjRmsFwdMaskedSplit final : public Fp32ProjRmsFwdBase<Fp32ProjRmsFwdMaskedSplit<Parts>> {
  public:
    using Fp32ProjRmsFwdBase<Fp32ProjRmsFwdMaskedSplit<Parts>>::Fp32ProjRmsFwdBase;
    static_assert(Parts == 4 || Parts == 8 || Parts == 16);
    static constexpr const char* kName = Parts == 4   ? "Fp32ProjRmsFwdMaskedSplit4"
                                         : Parts == 8 ? "Fp32ProjRmsFwdMaskedSplit8"
                                                      : "Fp32ProjRmsFwdMaskedSplit16";
    static constexpr bool kMaskedSplit = true;
    static constexpr int kSplit        = Parts;
};

}  // namespace mhc
}  // namespace ftrain

#endif
