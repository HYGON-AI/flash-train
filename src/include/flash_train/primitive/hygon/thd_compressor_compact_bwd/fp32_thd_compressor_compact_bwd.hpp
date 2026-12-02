// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_PRIMITIVE_HYGON_FP32_THD_COMPRESSOR_COMPACT_BWD_HPP_
#define FTRAIN_PRIMITIVE_HYGON_FP32_THD_COMPRESSOR_COMPACT_BWD_HPP_

#include <optional>

#include "flash_train/primitive/hygon/thd_compressor_compact_bwd/bf16_thd_compressor_compact_bwd.hpp"
#include "flash_train/primitive.hpp"

namespace ftrain {

void launchFp32ThdCompressorCompactBwd(const ThdCompressorCompactBwdLaunchArgs& args, FTrainStream stream);

class Fp32ThdCompressorCompactBwd final : public Primitive<ThdCompressorCompactBwdProblem> {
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
