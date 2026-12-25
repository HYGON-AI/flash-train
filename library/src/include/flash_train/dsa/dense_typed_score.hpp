// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_DENSE_TYPED_SCORE_HPP_
#define FTRAIN_DSA_DENSE_TYPED_SCORE_HPP_

#include <cstddef>
#include <cstdint>
#include <string_view>

#include "flash_train/common.h"
#include "flash_train/dsa/mmac_device.hpp"

namespace ftrain {
namespace dsa {

// What a query row's scores hold, for each of its keys and heads h:
//   Indexer:           ReLU((q . k) * scale) * w[h], summed over the heads;
//   IndexerWithLse:    the same scores, and the row's log-sum-exp of them in denom;
//   AttentionWithMass: exp((q . k) * scale - lse[h]), summed over the heads, and the row's sum in denom.
enum class DenseTypedScoreMode { Indexer = 0, IndexerWithLse = 1, AttentionWithMass = 2 };

// The key columns one block of the tiled kernel scores at once.
constexpr int kDenseScoreTileColumns = 1024;

// The bytes of the vectors the kernels read q and k in.
constexpr std::uintptr_t kDenseScoreVectorBytes = 16;

// The kernels' score tile is MQA and reads whole 16-element head fragments: head_dim is at most kDenseScoreMaxHeadDim
// and a multiple of kDenseScoreHeadDimMultiple.
constexpr std::uint32_t kDenseScoreMaxHeadDim      = 512;
constexpr std::uint32_t kDenseScoreHeadDimMultiple = 16;

// Whether arch, a gcnArchName up to its first ':', is one these kernels run on.
bool supportsArchitecture(std::string_view arch) noexcept;

// The shared memory one block takes to score columns keys of a call whose q, k and w are in type.
std::size_t denseTypedScoreLdsBytes(FTrainDataType type, int columns) noexcept;

// The key columns one block scores at once for width keys in type given lds_limit bytes of shared memory: all
// of them when they fit, else kDenseScoreTileColumns, else none, as 0.
int denseTypedScoreTileColumns(FTrainDataType type, int width, std::size_t lds_limit) noexcept;

// What one scoring of rows takes, in the layout both kernels read: q (rows, heads, head_dim), k (rows / query_extent,
// key_extent, head_dim), w (rows, heads), out (rows, key_extent) and denom (rows), the last two in FP32. The
// launcher's type is the storage of q, k and w.
struct DenseTypedScoreCall final {
    const void* q;
    const void* k;
    const void* w;
    const float* lse;
    float* out;
    float* denom;
    int rows;
    int query_extent;
    int key_extent;
    int heads;
    int head_dim;
    int ratio;
    float scale;
};

// Enqueues on stream the scores of call, in mode, by the row kernel, one block per query row, with q, k and w in
// type. A key past (position + 1) / ratio of its row scores -INFINITY. lse is read by AttentionWithMass only, and
// denom is written by the other two modes only. A block takes denseTypedScoreLdsBytes(type, call.key_extent) bytes
// of shared memory. Throws Exception with FTRAIN_STATUS_UNSUPPORTED when type is not FP32, FP16 or BF16, and with
// FTRAIN_STATUS_INTERNAL_ERROR when a HIP call fails.
void launchDenseTypedScore(hipStream_t stream, DenseTypedScoreMode mode, FTrainDataType type,
                           const DenseTypedScoreCall& call);

// The same scores by the tiled kernel, a block per tile of a row's keys: for the rows whose scores take more shared
// memory than the current device has. Throws Exception with FTRAIN_STATUS_UNSUPPORTED when type is not FP32, FP16 or
// BF16 or when not even kDenseScoreTileColumns keys fit the shared memory, and with FTRAIN_STATUS_INTERNAL_ERROR
// when a HIP call fails.
void launchTiledDenseTypedScore(hipStream_t stream, DenseTypedScoreMode mode, FTrainDataType type,
                                const DenseTypedScoreCall& call);

}  // namespace dsa
}  // namespace ftrain

#endif
