// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_PROJ_RMS_FWD_BF16_PROJ_RMS_FWD_HPP_
#define FTRAIN_MHC_PROJ_RMS_FWD_BF16_PROJ_RMS_FWD_HPP_

#include <cstdint>

#include "flash_train/mhc/proj_rms_fwd.hpp"

namespace ftrain {
namespace mhc {

template<class Implementation>
std::uint64_t bf16ProjRmsFwdWorkspaceBytes(int rows, int outputs, int reduction, bool compute_h);
template<class Implementation>
bool launchBf16ProjRmsFwd(hipStream_t stream, const void* x, const void* weight, void* proj, void* r, int rows,
                          int outputs, int reduction, float eps, void* workspace);

// One dtype chain of the ProjRmsFwd family: the ported fused projection plus
// RMS factor, with caller-owned scratch for split-K.
template<class Implementation>
class Bf16ProjRmsFwdBase : public Primitive {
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

    explicit Bf16ProjRmsFwdBase(const ProjRmsFwdProblem& problem);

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

class Bf16ProjRmsFwd final : public Bf16ProjRmsFwdBase<Bf16ProjRmsFwd> {
  public:
    using Bf16ProjRmsFwdBase<Bf16ProjRmsFwd>::Bf16ProjRmsFwdBase;
    static constexpr const char* kName = "Bf16ProjRmsFwd";
    static constexpr bool kSplit1      = true;
};

class Bf16ProjRmsFwdSplit2 final : public Bf16ProjRmsFwdBase<Bf16ProjRmsFwdSplit2> {
  public:
    using Bf16ProjRmsFwdBase<Bf16ProjRmsFwdSplit2>::Bf16ProjRmsFwdBase;
    static constexpr const char* kName = "Bf16ProjRmsFwdSplit2";
    static constexpr bool kSplit2      = true;
    static constexpr int kSplit        = 2;
};

class Bf16ProjRmsFwdSplit4 final : public Bf16ProjRmsFwdBase<Bf16ProjRmsFwdSplit4> {
  public:
    using Bf16ProjRmsFwdBase<Bf16ProjRmsFwdSplit4>::Bf16ProjRmsFwdBase;
    static constexpr const char* kName = "Bf16ProjRmsFwdSplit4";
    static constexpr bool kSplit4      = true;
    static constexpr int kSplit        = 4;
};

class Bf16ProjRmsFwdSplit8 final : public Bf16ProjRmsFwdBase<Bf16ProjRmsFwdSplit8> {
  public:
    using Bf16ProjRmsFwdBase<Bf16ProjRmsFwdSplit8>::Bf16ProjRmsFwdBase;
    static constexpr const char* kName = "Bf16ProjRmsFwdSplit8";
    static constexpr bool kSplit8      = true;
    static constexpr int kSplit        = 8;
};

template<int Parts>
class Bf16ProjRmsFwdMaskedSplit final : public Bf16ProjRmsFwdBase<Bf16ProjRmsFwdMaskedSplit<Parts>> {
  public:
    using Bf16ProjRmsFwdBase<Bf16ProjRmsFwdMaskedSplit<Parts>>::Bf16ProjRmsFwdBase;
    static_assert(Parts == 4 || Parts == 8 || Parts == 16);
    static constexpr const char* kName = Parts == 4   ? "Bf16ProjRmsFwdMaskedSplit4"
                                         : Parts == 8 ? "Bf16ProjRmsFwdMaskedSplit8"
                                                      : "Bf16ProjRmsFwdMaskedSplit16";
    static constexpr bool kMaskedSplit = true;
    static constexpr int kSplit        = Parts;
};

}  // namespace mhc
}  // namespace ftrain

#endif
