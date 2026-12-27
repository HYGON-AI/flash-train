// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_H_AGGREGATE_FWD_FP32_H_AGGREGATE_FWD_HPP_
#define FTRAIN_MHC_H_AGGREGATE_FWD_FP32_H_AGGREGATE_FWD_HPP_

#include <cstdint>

#include "flash_train/mhc/h_aggregate_fwd.hpp"

namespace ftrain {
namespace mhc {

// Defined in fp32_h_aggregate_fwd.hip.
template<class Implementation>
bool launchFp32HAggregateFwd(hipStream_t stream, const void* x, const float* h_pre, void* aggregated, int batch_stride,
                             int num_streams, int channels);

// One dtype chain of the HAggregateFwd family: the ported weighted
// aggregation, no workspace.
template<class Implementation>
class Fp32HAggregateFwdBase : public Primitive {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr bool kTiled      = false;
    static constexpr bool kVectorized = false;

    static const char* name() noexcept { return Implementation::kName; }

    static bool isApplicable(const HAggregateFwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Fp32HAggregateFwdBase(const HAggregateFwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;

    const void* x_      = nullptr;
    const float* h_pre_ = nullptr;
    void* aggregated_   = nullptr;
    int batch_stride_   = 0;
    int num_streams_    = 0;
    int channels_       = 0;
};

class Fp32HAggregateFwd final : public Fp32HAggregateFwdBase<Fp32HAggregateFwd> {
  public:
    using Fp32HAggregateFwdBase<Fp32HAggregateFwd>::Fp32HAggregateFwdBase;
    static constexpr const char* kName = "Fp32HAggregateFwd";
    static constexpr bool kTiled       = true;
};

class Fp32HAggregateFwdVectorized final : public Fp32HAggregateFwdBase<Fp32HAggregateFwdVectorized> {
  public:
    using Fp32HAggregateFwdBase<Fp32HAggregateFwdVectorized>::Fp32HAggregateFwdBase;
    static constexpr const char* kName = "Fp32HAggregateFwdVectorized";
    static constexpr bool kVectorized  = true;
};

}  // namespace mhc
}  // namespace ftrain

#endif
