// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_SPARSE_INDEXER_PREDICT_FP16_SPARSE_INDEXER_PREDICT_HPP_
#define FTRAIN_DSA_SPARSE_INDEXER_PREDICT_FP16_SPARSE_INDEXER_PREDICT_HPP_

#include <cstdint>

#include "flash_train/dsa/sparse_indexer_predict.hpp"

namespace ftrain {
namespace dsa {

bool fp16SparseIndexerPredictSparseMmacSupported();
bool fp16SparseIndexerPredictSparseMmacShmFits(int query_heads, int head_dim, int selection_width);
void fp16SparseIndexerPredictZeroWorkspace(hipStream_t stream, void* memory, std::uint64_t bytes);
bool launchFp16SparseIndexerPredict(hipStream_t stream, const void* q, const void* k, const void* w,
                                    const int* topk_indices, float* predict, int* row_count, int batch,
                                    int query_length, int key_length, int query_heads, int head_dim,
                                    int selection_width, float sm_scale, bool topk_indices_global);

// One dtype chain of the SparseIndexerPredict family. The kernel reports the
// number of rows it wrote through a per-row counter array, which this
// Primitive owns as workspace: the counter region is reserved, zeroed on the
// stream, and handed to the launch.
class Fp16SparseIndexerPredict final : public Primitive {
  public:
    static const char* name() noexcept { return "Fp16SparseIndexerPredict"; }

    static bool isApplicable(const SparseIndexerPredictProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Fp16SparseIndexerPredict(const SparseIndexerPredictProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;

    const void* q_                  = nullptr;
    const void* k_                  = nullptr;
    const void* w_                  = nullptr;
    const int* topk_indices_        = nullptr;
    float* predict_                 = nullptr;
    int batch_                      = 0;
    int query_length_               = 0;
    int key_length_                 = 0;
    int query_heads_                = 0;
    int head_dim_                   = 0;
    int selection_width_            = 0;
    float sm_scale_                 = 0.0F;
    bool topk_indices_global_       = false;
    std::uint64_t workspace_bytes_  = 0;
    std::uint64_t row_count_offset_ = 0;
};

}  // namespace dsa
}  // namespace ftrain

#endif
