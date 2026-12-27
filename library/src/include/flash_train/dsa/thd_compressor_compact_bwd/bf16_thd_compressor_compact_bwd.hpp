// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_BF16_THD_COMPRESSOR_COMPACT_BWD_HPP_
#define FTRAIN_DSA_BF16_THD_COMPRESSOR_COMPACT_BWD_HPP_

#include <optional>

#include "flash_train/dsa/thd_compressor_compact_bwd.hpp"

namespace ftrain {
namespace dsa {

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

void launchBf16ThdCompressorCompactBwd(const ThdCompressorCompactBwdLaunchArgs& args, hipStream_t stream);

class Bf16ThdCompressorCompactBwd final : public Primitive {
  public:
    static const char* name() noexcept { return "Bf16ThdCompressorCompactBwd"; }

    static bool isApplicable(const ThdCompressorCompactBwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Bf16ThdCompressorCompactBwd(const ThdCompressorCompactBwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    std::optional<ThdCompressorCompactBwdLaunchArgs> args_;
};

}  // namespace dsa
}  // namespace ftrain

#endif
