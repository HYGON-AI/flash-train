// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_PRIMITIVE_HYGON_INT32_THD_COMPRESSOR_RANK_ROW_HPP_
#define FTRAIN_PRIMITIVE_HYGON_INT32_THD_COMPRESSOR_RANK_ROW_HPP_

#include <optional>

#include "flash_train/family/thd_compressor_rank_row/problem.hpp"
#include "flash_train/primitive.hpp"

namespace ftrain {

struct ThdCompressorRankRowLaunchArgs {
    explicit ThdCompressorRankRowLaunchArgs(const ThdCompressorRankRowProblem& problem);

    const int32_t* cu_seqlens;
    const int32_t* cu_seqlens_comp;
    int32_t* rank_rows;
    int num_sequences;
    int local_rows;
    int cp_size;
    int ratio;
    int compressor_halo;
    int capacity;
    int mapped_rows;
};

void launchThdCompressorRankRow(const ThdCompressorRankRowLaunchArgs& args, FTrainStream stream);

class Int32ThdCompressorRankRow final : public Primitive<ThdCompressorRankRowProblem> {
  public:
    const char* getName() const noexcept override;
    std::unique_ptr<PrimitiveBase> clone() const override;
    Result isApplicable(const ThdCompressorRankRowProblem& problem, const Constraints& constraints) const override;
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;
    void configure(const ThdCompressorRankRowProblem& problem) override;

  private:
    void executeImpl(const Resources& resources) override;
    std::optional<ThdCompressorRankRowLaunchArgs> args_;
};

}  // namespace ftrain

#endif
