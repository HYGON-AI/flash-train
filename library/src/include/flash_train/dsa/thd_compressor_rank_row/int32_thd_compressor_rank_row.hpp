// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_INT32_THD_COMPRESSOR_RANK_ROW_HPP_
#define FTRAIN_DSA_INT32_THD_COMPRESSOR_RANK_ROW_HPP_

#include <optional>

#include "flash_train/dsa/thd_compressor_rank_row.hpp"

namespace ftrain {
namespace dsa {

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

void launchThdCompressorRankRow(const ThdCompressorRankRowLaunchArgs& args, hipStream_t stream);

class Int32ThdCompressorRankRow final : public Primitive {
  public:
    static const char* name() noexcept { return "Int32ThdCompressorRankRow"; }

    static bool isApplicable(const ThdCompressorRankRowProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Int32ThdCompressorRankRow(const ThdCompressorRankRowProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    std::optional<ThdCompressorRankRowLaunchArgs> args_;
};

}  // namespace dsa
}  // namespace ftrain

#endif
