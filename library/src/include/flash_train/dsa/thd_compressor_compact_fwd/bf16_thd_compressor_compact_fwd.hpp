// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_BF16_THD_COMPRESSOR_COMPACT_FWD_HPP_
#define FTRAIN_DSA_BF16_THD_COMPRESSOR_COMPACT_FWD_HPP_

#include <optional>

#include "flash_train/dsa/thd_compressor_compact_fwd.hpp"

namespace ftrain {
namespace dsa {

struct ThdCompressorCompactFwdLaunchArgs {
    explicit ThdCompressorCompactFwdLaunchArgs(const ThdCompressorCompactFwdProblem& problem);

    const void* hidden;
    const void* halo;
    const int32_t* cu_seqlens;
    void* compact;
    int32_t* group_ids;
    int32_t* positions;
    int32_t* local_cu;
    int32_t* local_cu_comp;
    int32_t* global_cu_comp;
    int num_sequences;
    std::int64_t global_start;
    int local_rows;
    int ratio;
    int compressor_halo;
    int halo_rows;
    int capacity;
    int64_t row_bytes;
};

void launchBf16ThdCompressorCompactFwd(const ThdCompressorCompactFwdLaunchArgs& args, hipStream_t stream);

class Bf16ThdCompressorCompactFwd final : public Primitive {
  public:
    static const char* name() noexcept { return "Bf16ThdCompressorCompactFwd"; }

    static bool isApplicable(const ThdCompressorCompactFwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Bf16ThdCompressorCompactFwd(const ThdCompressorCompactFwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    std::optional<ThdCompressorCompactFwdLaunchArgs> args_;
};

}  // namespace dsa
}  // namespace ftrain

#endif
