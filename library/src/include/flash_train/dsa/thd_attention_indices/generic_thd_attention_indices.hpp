// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_THD_ATTENTION_INDICES_GENERIC_THD_ATTENTION_INDICES_HPP_
#define FTRAIN_DSA_THD_ATTENTION_INDICES_GENERIC_THD_ATTENTION_INDICES_HPP_

#include <cstdint>

#include "flash_train/dsa/thd_attention_indices.hpp"

namespace ftrain {
namespace dsa {

// The THD attention indices for any problem the constructor takes: a plain kernel with one thread to a
// row, which finds the row's sequence in a binary search and lists the row's window and compressed keys
// as develop's kernel does, a wave to a row. A Plan takes it first, before the finds add theirs.
class GenericThdAttentionIndices final : public Primitive {
  public:
    static const char* name() { return "GenericThdAttentionIndices"; }

    // Whether the problem is any the constructor takes: the prefixes in INT32 or INT64, as cu_seqlens
    // comes.
    static bool isApplicable(const ThdAttentionIndicesProblem& problem);

    explicit GenericThdAttentionIndices(const ThdAttentionIndicesProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const void* cu_;
    const void* cu_unpadded_;
    const void* cu_compressed_;
    const int32_t* compressed_topk_;
    const int32_t* seq_to_rank_row_;
    int32_t* indices_;
    int32_t* topk_length_;
    int32_t* physical_rows_;
    bool* padding_mask_;
    int num_sequences_;
    int64_t global_start_;
    int window_halo_;
    int window_size_;
    int ratio_;
    int compressed_width_;
    int seq_major_rows_;
    int compressed_rows_;
    int compressed_base_;
    int total_width_;
    int local_rows_;
    bool compressed_is_sequence_major_;
    bool for_indexer_loss_;
    bool int64_prefix_;
};

}  // namespace dsa
}  // namespace ftrain

#endif
