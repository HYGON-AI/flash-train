// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_H_AGGREGATE_BWD_GENERIC_H_AGGREGATE_BWD_HPP_
#define FTRAIN_MHC_H_AGGREGATE_BWD_GENERIC_H_AGGREGATE_BWD_HPP_

#include <cstdint>

#include "flash_train/mhc/h_aggregate_bwd.hpp"

namespace ftrain {
namespace mhc {

// The H-aggregate backward for any problem whose ports it can read: a thread per x element scaling the
// aggregated gradient by its mapping, and a thread per mapping element with the aggregated gradient's
// dot product, in FP32 and 64-bit offsets. A Plan takes it first, before the finds add theirs.
class GenericHAggregateBwd final : public Primitive {
  public:
    static const char* name() { return "GenericHAggregateBwd"; }

    // Whether grad_aggregated, x, h_pre, grad_x and grad_h_pre are each in FP32, FP16 or BF16.
    static bool isApplicable(const HAggregateBwdProblem& problem);

    explicit GenericHAggregateBwd(const HAggregateBwdProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const void* grad_aggregated_;
    const void* x_;
    const void* h_pre_;
    void* grad_x_;
    void* grad_h_pre_;
    FTrainDataType grad_aggregated_type_;
    FTrainDataType x_type_;
    FTrainDataType h_pre_type_;
    FTrainDataType grad_x_type_;
    FTrainDataType grad_h_pre_type_;
    std::uint64_t rows_;
    std::uint64_t streams_;
    std::uint64_t channels_;
};

}  // namespace mhc
}  // namespace ftrain

#endif
