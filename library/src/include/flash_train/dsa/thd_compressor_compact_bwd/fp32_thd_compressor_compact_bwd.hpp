// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_FP32_THD_COMPRESSOR_COMPACT_BWD_HPP_
#define FTRAIN_DSA_FP32_THD_COMPRESSOR_COMPACT_BWD_HPP_

#include <optional>

#include "flash_train/dsa/thd_compressor_compact_bwd.hpp"
#include "flash_train/dsa/thd_compressor_compact_bwd/bf16_thd_compressor_compact_bwd.hpp"

namespace ftrain {
namespace dsa {

void launchFp32ThdCompressorCompactBwd(const ThdCompressorCompactBwdLaunchArgs& args, hipStream_t stream);

class Fp32ThdCompressorCompactBwd final : public Primitive {
  public:
    static const char* name() noexcept { return "Fp32ThdCompressorCompactBwd"; }

    static bool isApplicable(const ThdCompressorCompactBwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Fp32ThdCompressorCompactBwd(const ThdCompressorCompactBwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    std::optional<ThdCompressorCompactBwdLaunchArgs> args_;
};

}  // namespace dsa
}  // namespace ftrain

#endif
