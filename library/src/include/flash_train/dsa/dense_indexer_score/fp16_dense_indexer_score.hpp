// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_DENSE_INDEXER_SCORE_FP16_DENSE_INDEXER_SCORE_HPP_
#define FTRAIN_DSA_DENSE_INDEXER_SCORE_FP16_DENSE_INDEXER_SCORE_HPP_

#include <cstdint>

#include "flash_train/dsa/dense_indexer_score.hpp"

namespace ftrain {
namespace dsa {

bool fp16DenseIndexerScoreLaunchFits(int heads, int width, int keys);

bool fp16DenseIndexerScoreDenseMmacSupported();
bool launchFp16DenseIndexerScore(hipStream_t stream, const void* q, const void* k, const void* w, float* out,
                                 float* denom, int batch, int query_length, int key_length, int query_heads,
                                 int kv_heads, int head_dim, int ratio, float sm_scale);

// One dtype chain of the DenseIndexerScore family: the ported MMAC dense
// indexer-score kernel, no workspace.
class Fp16DenseIndexerScore final : public Primitive {
  public:
    static const char* name() noexcept { return "Fp16DenseIndexerScore"; }

    static bool isApplicable(const DenseIndexerScoreProblem& problem);

    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Fp16DenseIndexerScore(const DenseIndexerScoreProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;

    const void* q_    = nullptr;
    const void* k_    = nullptr;
    const void* w_    = nullptr;
    float* out_       = nullptr;
    float* denom_     = nullptr;
    int batch_        = 0;
    int query_length_ = 0;
    int key_length_   = 0;
    int query_heads_  = 0;
    int head_dim_     = 0;
    int ratio_        = 0;
    float sm_scale_   = 0.0F;
};

}  // namespace dsa
}  // namespace ftrain

#endif
