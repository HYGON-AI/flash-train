// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_PRIMITIVE_HYGON_BF16_THD_COMPRESSOR_COMPACT_BWD_HPP_
#define FTRAIN_PRIMITIVE_HYGON_BF16_THD_COMPRESSOR_COMPACT_BWD_HPP_

#include <optional>

#include "flash_train/family/thd_compressor_compact_bwd/problem.hpp"
#include "flash_train/primitive.hpp"

namespace ftrain {

struct ThdCompressorCompactBwdLaunchArgs {
    explicit ThdCompressorCompactBwdLaunchArgs(const ThdCompressorCompactBwdProblem& problem);

    const void* grad_compact;
    const int32_t* cu_seqlens;
    void* grad_hidden;
    void* grad_halo;
    int num_sequences;
    std::int64_t global_start;
    int local_rows;
    int ratio;
    int compressor_halo;
    int halo_rows;
    int capacity;
    int64_t row_bytes;
};

void launchBf16ThdCompressorCompactBwd(const ThdCompressorCompactBwdLaunchArgs& args, FTrainStream stream);

class Bf16ThdCompressorCompactBwd final : public Primitive<ThdCompressorCompactBwdProblem> {
  public:
    const char* getName() const noexcept override;
    std::unique_ptr<PrimitiveBase> clone() const override;
    Result isApplicable(const ThdCompressorCompactBwdProblem& problem, const Constraints& constraints) const override;
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;
    void configure(const ThdCompressorCompactBwdProblem& problem) override;

  private:
    void executeImpl(const Resources& resources) override;
    std::optional<ThdCompressorCompactBwdLaunchArgs> args_;
};

}  // namespace ftrain

#endif
