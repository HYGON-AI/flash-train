// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_DENSE_SCORE_BF16_HPP_
#define FTRAIN_DSA_DENSE_SCORE_BF16_HPP_

#include <cstddef>

#include "flash_train/common.h"

namespace ftrain {
namespace dsa {

// What one scoring of the Indexer forward takes: q (batch, queries, heads, head_dim), k (batch, keys, head_dim),
// w (rows, heads) and scores (rows, keys) in FP32, and the ratio and scale; the launchers say which storage q, k
// and w are in. A key past (position + 1) / ratio of its row scores -INFINITY.
struct Bf16IndexScoreCall final {
    const void* q;
    const void* k;
    const void* w;
    float* scores;
    int batch;
    int queries;
    int keys;
    int heads;
    int head_dim;
    int ratio;
    float scale;
};

// Enqueues on stream the scores of call by the transposed kernel, which takes the call as it is with w in FP32: 32
// heads of head dimension 128 and a ratio of 4. batch is at most 65535, the grid's second dimension. Throws
// Exception with FTRAIN_STATUS_INTERNAL_ERROR when a HIP call fails.
void launchBf16QkFp32WeightScore(hipStream_t stream, const Bf16IndexScoreCall& call);

// The shared memory one block of the multi-query and the transposed index score kernels takes: four 64-key BF16 K
// tiles.
constexpr std::size_t kBf16IndexScoreSharedBytes = 4 * 2048 * 2;

// The shared memory one block of the staged kernel takes for a query row of heads heads of head dimension head_dim
// and keys keys: the K tile, the row's scores, the staged Q row and the reduction.
constexpr std::size_t denseMmacSharedBytes(int heads, int head_dim, int keys) noexcept {
    const int padded = (heads + 15) & ~15;
    const int dd     = head_dim < 128 ? head_dim : 128;
    return 32 * (dd + 8) * 2 + static_cast<std::size_t>(keys) * 4 + padded * (dd + 8) * 2 + 256 * 4;
}

// The shared memory one block of the LargeD kernel takes for a query row of heads heads of head dimension head_dim
// and keys keys: 64 query rows, or the padded heads when there are more.
constexpr std::size_t denseMmacLargeDSharedBytes(int heads, int head_dim, int keys) noexcept {
    const int padded = (heads + 15) & ~15;
    const int dd     = (head_dim < 128 ? head_dim : 128) + 8;
    const int rows   = padded > 64 ? padded : 64;
    return static_cast<std::size_t>(keys) * 4 + 256 * 4 + static_cast<std::size_t>(rows) * dd * 2;
}

// The shared memory one block of the hoisted and the prefetch kernels takes for a query row of head dimension
// head_dim and keys keys.
constexpr std::size_t denseMmacV2SharedBytes(int head_dim, int keys) noexcept {
    return 32 * (head_dim + 8) * 2 + static_cast<std::size_t>(keys) * 4 + 256 * 4;
}

// The shared memory one block of the prefetch kernel takes when it retires each 32-key score tile at once.
constexpr std::size_t densePrefetchRingSharedBytes(int head_dim) noexcept {
    return 32 * (head_dim + 8) * 2 + 32 * sizeof(float) + 4 * 32 * sizeof(float);
}

// The scores of call, with q, k and w in BF16, by one kernel each: the multi-query and the transposed index score
// kernel, the staged, the LargeD, the hoisted, the prefetch and the score ring kernel. The shapes each takes are in
// its implementation's isApplicable. The staged and the LargeD kernel hand a row whose own block needs more shared
// memory than the current device has to the tiled kernel. Throws Exception with FTRAIN_STATUS_INTERNAL_ERROR when
// a HIP call fails, and with FTRAIN_STATUS_UNSUPPORTED when such a row has more keys than the tiled kernel takes.
void launchBf16MultiQueryScore(hipStream_t stream, const Bf16IndexScoreCall& call);
void launchBf16TransposedScore(hipStream_t stream, const Bf16IndexScoreCall& call);
void launchBf16StagedScore(hipStream_t stream, const Bf16IndexScoreCall& call);
void launchBf16LargeDScore(hipStream_t stream, const Bf16IndexScoreCall& call);
void launchBf16HoistedScore(hipStream_t stream, const Bf16IndexScoreCall& call);
void launchBf16PrefetchScore(hipStream_t stream, const Bf16IndexScoreCall& call);
void launchBf16ScoreRingScore(hipStream_t stream, const Bf16IndexScoreCall& call);

}  // namespace dsa
}  // namespace ftrain

#endif
