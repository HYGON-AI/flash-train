// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_H_AGGREGATE_BWD_MIXED_FP32_H_AGGREGATE_BWD_HPP_
#define FTRAIN_MHC_H_AGGREGATE_BWD_MIXED_FP32_H_AGGREGATE_BWD_HPP_

#include <cstdint>

#include "flash_train/mhc/h_aggregate_bwd.hpp"

namespace ftrain {
namespace mhc {

using MixedFp32HAggregateBwdLaunch = bool (*)(hipStream_t stream, const void* grad_aggregated, const void* x,
                                              const void* h_pre, void* grad_x, void* grad_h_pre, int batch_stride,
                                              int num_streams, int channels, FTrainDataType h_type, float* partials);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<class Implementation, FTrainDataType X_TYPE>
bool launchMixedFp32HAggregateBwd(hipStream_t stream, const void* grad_aggregated, const void* x, const void* h_pre,
                                  void* grad_x, void* grad_h_pre, int batch_stride, int num_streams, int channels,
                                  FTrainDataType h_type, float* partials);

// One dtype chain of the HAggregateBwd family: the ported aggregation
// backward. Large BF16 tiles use FP32 partials in plan-owned workspace.
template<class Implementation>
class MixedFp32HAggregateBwdBase : public Primitive {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr bool kTiled      = false;
    static constexpr bool kVectorized = false;

    static const char* name() noexcept { return Implementation::kName; }

    static bool isApplicable(const HAggregateBwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit MixedFp32HAggregateBwdBase(const HAggregateBwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    std::uint64_t workspace_bytes_ = 0;
    FTrainDataType h_type_         = FTRAIN_DATA_TYPE_INVALID;
    FTrainDataType x_type_         = FTRAIN_DATA_TYPE_INVALID;

    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    MixedFp32HAggregateBwdLaunch launch_ = nullptr;

    const void* grad_aggregated_ = nullptr;
    const void* x_               = nullptr;
    const void* h_pre_           = nullptr;
    void* grad_x_                = nullptr;
    void* grad_h_pre_            = nullptr;
    int batch_stride_            = 0;
    int num_streams_             = 0;
    int channels_                = 0;
};

class MixedFp32HAggregateBwd final : public MixedFp32HAggregateBwdBase<MixedFp32HAggregateBwd> {
  public:
    using MixedFp32HAggregateBwdBase<MixedFp32HAggregateBwd>::MixedFp32HAggregateBwdBase;
    static constexpr const char* kName = "MixedFp32HAggregateBwd";
    static constexpr bool kTiled       = true;
};

class MixedFp32HAggregateBwdVectorized final : public MixedFp32HAggregateBwdBase<MixedFp32HAggregateBwdVectorized> {
  public:
    using MixedFp32HAggregateBwdBase<MixedFp32HAggregateBwdVectorized>::MixedFp32HAggregateBwdBase;
    static constexpr const char* kName = "MixedFp32HAggregateBwdVectorized";
    static constexpr bool kVectorized  = true;
};

}  // namespace mhc
}  // namespace ftrain

#endif
