// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_H_AGGREGATE_FWD_GENERIC_H_AGGREGATE_FWD_HPP_
#define FTRAIN_MHC_H_AGGREGATE_FWD_GENERIC_H_AGGREGATE_FWD_HPP_

#include <cstdint>

#include "flash_train/mhc/h_aggregate_fwd.hpp"

namespace ftrain {
namespace mhc {

// The H-aggregate forward for any problem whose x, h_pre and aggregated it can read: a thread per
// aggregated element summing the streams' weighted values, in FP32 and 64-bit offsets. A Plan takes it
// first, before the finds add theirs.
class GenericHAggregateFwd final : public Primitive {
  public:
    static const char* name() { return "GenericHAggregateFwd"; }

    // Whether x, h_pre and aggregated are each in FP32, FP16 or BF16.
    static bool isApplicable(const HAggregateFwdProblem& problem);

    explicit GenericHAggregateFwd(const HAggregateFwdProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const void* x_;
    const void* h_pre_;
    void* aggregated_;
    FTrainDataType x_type_;
    FTrainDataType h_pre_type_;
    FTrainDataType aggregated_type_;
    std::uint64_t rows_;
    std::uint64_t streams_;
    std::uint64_t channels_;
};

}  // namespace mhc
}  // namespace ftrain

#endif
