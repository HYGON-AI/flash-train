// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_FP32_THD_COMPRESSOR_COMPACT_FWD_HPP_
#define FTRAIN_DSA_FP32_THD_COMPRESSOR_COMPACT_FWD_HPP_

#include <optional>

#include "flash_train/dsa/thd_compressor_compact_fwd.hpp"
#include "flash_train/dsa/thd_compressor_compact_fwd/bf16_thd_compressor_compact_fwd.hpp"

namespace ftrain {
namespace dsa {

void launchFp32ThdCompressorCompactFwd(const ThdCompressorCompactFwdLaunchArgs& args, hipStream_t stream);

class Fp32ThdCompressorCompactFwd final : public Primitive {
  public:
    static const char* name() noexcept { return "Fp32ThdCompressorCompactFwd"; }

    static bool isApplicable(const ThdCompressorCompactFwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Fp32ThdCompressorCompactFwd(const ThdCompressorCompactFwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    std::optional<ThdCompressorCompactFwdLaunchArgs> args_;
};

}  // namespace dsa
}  // namespace ftrain

#endif
