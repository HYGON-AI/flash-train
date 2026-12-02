// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_PRIMITIVE_HYGON_FP16_THD_COMPRESSOR_COMPACT_FWD_HPP_
#define FTRAIN_PRIMITIVE_HYGON_FP16_THD_COMPRESSOR_COMPACT_FWD_HPP_

#include <optional>

#include "flash_train/primitive/hygon/thd_compressor_compact_fwd/bf16_thd_compressor_compact_fwd.hpp"
#include "flash_train/primitive.hpp"

namespace ftrain {

void launchFp16ThdCompressorCompactFwd(const ThdCompressorCompactFwdLaunchArgs& args, FTrainStream stream);

class Fp16ThdCompressorCompactFwd final : public Primitive<ThdCompressorCompactFwdProblem> {
  public:
    const char* getName() const noexcept override;
    std::unique_ptr<PrimitiveBase> clone() const override;
    Result isApplicable(const ThdCompressorCompactFwdProblem& problem, const Constraints& constraints) const override;
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;
    void configure(const ThdCompressorCompactFwdProblem& problem) override;

  private:
    void executeImpl(const Resources& resources) override;
    std::optional<ThdCompressorCompactFwdLaunchArgs> args_;
};

}  // namespace ftrain

#endif
