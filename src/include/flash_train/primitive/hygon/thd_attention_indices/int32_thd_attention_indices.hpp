// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_PRIMITIVE_HYGON_INT32_THD_ATTENTION_INDICES_HPP_
#define FTRAIN_PRIMITIVE_HYGON_INT32_THD_ATTENTION_INDICES_HPP_

#include <optional>

#include "flash_train/family/thd_attention_indices/problem.hpp"
#include "flash_train/primitive.hpp"

namespace ftrain {

struct AttentionIndicesArgs {
    const void* cu;
    const void* cu_unpadded;
    const void* cu_compressed;
    const int32_t* compressed_topk;
    const int32_t* seq_to_rank_row;
    int32_t* indices;
    int32_t* topk_length;
    int32_t* indexer_physical_rows;
    bool* q_padding_mask;
    int32_t* window_indices_out;
    int num_sequences;
    int64_t global_start;
    int d_window;
    int window_size;
    int ratio;
    int compressed_width;
    int seq_major_rows;
    int compressed_rows;
    int compressed_base;
    int total_width;
    bool compressed_is_sequence_major;
    bool compressed_topk_is_physical;
    bool mask_padding_rows;
};

struct ThdAttentionIndicesLaunchArgs {
    explicit ThdAttentionIndicesLaunchArgs(const ThdAttentionIndicesProblem& problem);

    AttentionIndicesArgs indices;
    int local_rows;
    bool for_indexer_loss;
};

void launchInt32ThdAttentionIndices(const ThdAttentionIndicesLaunchArgs& args, FTrainStream stream);

class Int32ThdAttentionIndices final : public Primitive<ThdAttentionIndicesProblem> {
  public:
    const char* getName() const noexcept override;
    std::unique_ptr<PrimitiveBase> clone() const override;
    Result isApplicable(const ThdAttentionIndicesProblem& problem, const Constraints& constraints) const override;
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;
    void configure(const ThdAttentionIndicesProblem& problem) override;

  private:
    void executeImpl(const Resources& resources) override;
    std::optional<ThdAttentionIndicesLaunchArgs> args_;
};

}  // namespace ftrain

#endif
