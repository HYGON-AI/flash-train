// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_INDEXER_BWD_SPARSE_GENERIC_INDEXER_BWD_SPARSE_HPP_
#define FTRAIN_DSA_INDEXER_BWD_SPARSE_GENERIC_INDEXER_BWD_SPARSE_HPP_

#include <cstdint>

#include "flash_train/dsa/indexer_bwd_sparse.hpp"

namespace ftrain {
namespace dsa {

// The sparse indexer backward for any problem the constructor takes: a block a query row writes the
// row's score gradient in place and, a wave a head, dq and dw of the row; a second kernel, a wave four
// keys, gathers dk over the rows whose selection names the key, in a fixed order, so the sums are
// bitwise reproducible. A Plan takes it first, before the finds add theirs.
class GenericIndexerBwdSparse final : public Primitive {
  public:
    static const char* name() { return "GenericIndexerBwdSparse"; }

    // Whether index_q, weights and index_k are each in FP32, FP16 or BF16. grad_loss is in BF16 or
    // FP32; dq is in index_q's dtype, dw in weights' and dk in index_k's; the gradient goes over the
    // targets in place; the head dimension is at most the columns a wave's lanes accumulate: 512.
    static bool isApplicable(const IndexerBwdSparseProblem& problem);

    explicit GenericIndexerBwdSparse(const IndexerBwdSparseProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const void* index_q_;
    const void* weights_;
    const void* index_k_;
    float* target_;
    const float* predict_;
    const int* topk_indices_;
    void* dq_;
    void* dw_;
    void* dk_;
    const void* grad_loss_;
    FTrainDataType grad_loss_type_;
    float sm_scale_;
    float loss_coeff_;
    bool topk_indices_global_;
    uint64_t batch_;
    uint64_t rows_;
    uint64_t query_length_;
    uint64_t key_length_;
    uint64_t heads_;
    uint64_t head_dim_;
    uint64_t selection_width_;
    FTrainDataType indexq_type_;
    FTrainDataType weights_type_;
    FTrainDataType indexk_type_;
};

}  // namespace dsa
}  // namespace ftrain

#endif
