// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_H_AGGREGATE_BWD_FP32_H_AGGREGATE_BWD_HPP_
#define FTRAIN_MHC_H_AGGREGATE_BWD_FP32_H_AGGREGATE_BWD_HPP_

#include <cstdint>

#include "flash_train/mhc/h_aggregate_bwd.hpp"

namespace ftrain {
namespace mhc {

// Defined in fp32_h_aggregate_bwd.hip.
template<class Implementation>
bool launchFp32HAggregateBwd(hipStream_t stream, const void* grad_aggregated, const void* x, const float* h_pre,
                             void* grad_x, float* grad_h_pre, int batch_stride, int num_streams, int channels,
                             float* partials);

// One dtype chain of the HAggregateBwd family: the ported aggregation
// backward. Large vectorized shapes store FP32 tile partials in workspace.
template<class Implementation>
class Fp32HAggregateBwdBase : public Primitive {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr bool kTiled      = false;
    static constexpr bool kVectorized = false;

    static const char* name() noexcept { return Implementation::kName; }

    static bool isApplicable(const HAggregateBwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Fp32HAggregateBwdBase(const HAggregateBwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;

    const void* grad_aggregated_   = nullptr;
    const void* x_                 = nullptr;
    const float* h_pre_            = nullptr;
    void* grad_x_                  = nullptr;
    float* grad_h_pre_             = nullptr;
    int batch_stride_              = 0;
    int num_streams_               = 0;
    int channels_                  = 0;
    std::uint64_t workspace_bytes_ = 0;
};

class Fp32HAggregateBwd final : public Fp32HAggregateBwdBase<Fp32HAggregateBwd> {
  public:
    using Fp32HAggregateBwdBase<Fp32HAggregateBwd>::Fp32HAggregateBwdBase;
    static constexpr const char* kName = "Fp32HAggregateBwd";
    static constexpr bool kTiled       = true;
};

class Fp32HAggregateBwdVectorized final : public Fp32HAggregateBwdBase<Fp32HAggregateBwdVectorized> {
  public:
    using Fp32HAggregateBwdBase<Fp32HAggregateBwdVectorized>::Fp32HAggregateBwdBase;
    static constexpr const char* kName = "Fp32HAggregateBwdVectorized";
    static constexpr bool kVectorized  = true;
};

}  // namespace mhc
}  // namespace ftrain

#endif
