// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_PRIMITIVE_HYGON_BF16_THD_COMPRESSOR_COMPACT_FWD_HPP_
#define FTRAIN_PRIMITIVE_HYGON_BF16_THD_COMPRESSOR_COMPACT_FWD_HPP_

#include <optional>

#include "flash_train/family/thd_compressor_compact_fwd/problem.hpp"
#include "flash_train/primitive.hpp"

namespace ftrain {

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

void launchBf16ThdCompressorCompactFwd(const ThdCompressorCompactFwdLaunchArgs& args, FTrainStream stream);

class Bf16ThdCompressorCompactFwd final : public Primitive<ThdCompressorCompactFwdProblem> {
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
