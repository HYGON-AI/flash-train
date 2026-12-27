// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_H_AGGREGATE_FWD_MIXED_FP32_H_AGGREGATE_FWD_HPP_
#define FTRAIN_MHC_H_AGGREGATE_FWD_MIXED_FP32_H_AGGREGATE_FWD_HPP_

#include <cstdint>

#include "flash_train/mhc/h_aggregate_fwd.hpp"

namespace ftrain {
namespace mhc {

using MixedFp32HAggregateFwdLaunch = bool (*)(hipStream_t stream, const void* x, const void* h_pre, void* aggregated,
                                              int batch_stride, int num_streams, int channels, FTrainDataType h_type);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<class Implementation, FTrainDataType X_TYPE>
bool launchMixedFp32HAggregateFwd(hipStream_t stream, const void* x, const void* h_pre, void* aggregated,
                                  int batch_stride, int num_streams, int channels, FTrainDataType h_type);

// One dtype chain of the HAggregateFwd family: the ported weighted
// aggregation, no workspace.
template<class Implementation>
class MixedFp32HAggregateFwdBase : public Primitive {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr bool kTiled      = false;
    static constexpr bool kVectorized = false;

    static const char* name() noexcept { return Implementation::kName; }

    static bool isApplicable(const HAggregateFwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit MixedFp32HAggregateFwdBase(const HAggregateFwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    FTrainDataType h_type_ = FTRAIN_DATA_TYPE_INVALID;

    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    MixedFp32HAggregateFwdLaunch launch_ = nullptr;

    const void* x_     = nullptr;
    const void* h_pre_ = nullptr;
    void* aggregated_  = nullptr;
    int batch_stride_  = 0;
    int num_streams_   = 0;
    int channels_      = 0;
};

class MixedFp32HAggregateFwd final : public MixedFp32HAggregateFwdBase<MixedFp32HAggregateFwd> {
  public:
    using MixedFp32HAggregateFwdBase<MixedFp32HAggregateFwd>::MixedFp32HAggregateFwdBase;
    static constexpr const char* kName = "MixedFp32HAggregateFwd";
    static constexpr bool kTiled       = true;
};

class MixedFp32HAggregateFwdVectorized final : public MixedFp32HAggregateFwdBase<MixedFp32HAggregateFwdVectorized> {
  public:
    using MixedFp32HAggregateFwdBase<MixedFp32HAggregateFwdVectorized>::MixedFp32HAggregateFwdBase;
    static constexpr const char* kName = "MixedFp32HAggregateFwdVectorized";
    static constexpr bool kVectorized  = true;
};

}  // namespace mhc
}  // namespace ftrain

#endif
