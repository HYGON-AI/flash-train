// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_DENSE_INDEXER_SCORE_FP32_DENSE_INDEXER_SCORE_HPP_
#define FTRAIN_DSA_DENSE_INDEXER_SCORE_FP32_DENSE_INDEXER_SCORE_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "flash_train/dsa/dense_indexer_score.hpp"

namespace ftrain {
namespace dsa {

bool fp32DenseIndexerScoreLaunchFits(int heads, int width, int keys);

bool fp32DenseIndexerScoreDenseMmacSupported();
bool launchFp32DenseIndexerScore(hipStream_t stream, const void* q, const void* k, const void* w, float* out,
                                 float* denom, int batch, int query_length, int key_length, int query_heads,
                                 int kv_heads, int head_dim, int ratio, float sm_scale);

// One dtype chain of the DenseIndexerScore family: the ported MMAC dense
// indexer-score kernel, no workspace.
class Fp32DenseIndexerScore final : public Primitive {
  public:
    static const char* name() noexcept { return "Fp32DenseIndexerScore"; }

    static bool isApplicable(const DenseIndexerScoreProblem& problem);

    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Fp32DenseIndexerScore(const DenseIndexerScoreProblem& problem);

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

enum class DenseTypedScoreMode { Indexer = 0, IndexerWithLse = 1, AttentionWithMass = 2 };

inline constexpr int kDenseScoreTileColumns = 1024;

constexpr std::size_t denseTypedScoreLdsBytes(FTrainDataType type, int columns) {
    const std::size_t staging = type == FTRAIN_DATA_TYPE_FP32 ? 96 * 74 * 4 : 96 * 130 * 2;
    return staging + (static_cast<std::size_t>(columns) + 256) * sizeof(float);
}

inline int denseTypedScoreTileColumns(FTrainDataType type, int width, std::size_t lds_limit) {
    if (width <= 0) return 0;
    if (denseTypedScoreLdsBytes(type, width) <= lds_limit) return width;
    const int tile = std::min(width, kDenseScoreTileColumns);
    return denseTypedScoreLdsBytes(type, tile) <= lds_limit ? tile : 0;
}

bool useWideDenseTypedScore(std::size_t narrow_lds_bytes);

void launchWideDenseTypedScore(hipStream_t stream, DenseTypedScoreMode mode, FTrainDataType type, const void* q,
                               const void* k, const void* w, const float* lse, float* out, float* denom,
                               const int* cu_q, const int* cu_kv, const int* causal_offsets, int rows, int query_extent,
                               int key_extent, int heads, int head_dim, int sequences, int ratio, float scale,
                               int score_stride);

void launchDenseTypedScoreThdNormalizer(hipStream_t stream, DenseTypedScoreMode mode, const float* out, float* denom,
                                        const int* cu_q, const int* cu_kv, const int* causal_offsets, int rows,
                                        int total_k, int width, int sequences, int ratio);

}  // namespace dsa
}  // namespace ftrain

#endif
