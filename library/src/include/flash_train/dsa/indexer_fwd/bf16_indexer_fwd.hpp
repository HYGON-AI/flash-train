// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_INDEXER_FWD_BF16_INDEXER_FWD_HPP_
#define FTRAIN_DSA_INDEXER_FWD_BF16_INDEXER_FWD_HPP_

#include <cstdint>

#include "flash_train/dsa/dense_score_bf16.hpp"
#include "flash_train/dsa/dense_typed_score.hpp"
#include "flash_train/dsa/indexer_fwd.hpp"

namespace ftrain {
namespace dsa {

// The kernel a BF16 Indexer forward scores a query row by.
enum class Bf16IndexerFwdKernel { MultiQuery, Transposed, Staged, LargeD, Hoisted, Prefetch, ScoreRing };

// Each kernel's implementation in the registry.
constexpr const char* bf16IndexerFwdName(Bf16IndexerFwdKernel kernel) noexcept {
    switch (kernel) {
        case Bf16IndexerFwdKernel::MultiQuery: return "Bf16IndexerFwdMultiQuery";
        case Bf16IndexerFwdKernel::Transposed: return "Bf16IndexerFwdTransposed";
        case Bf16IndexerFwdKernel::Staged: return "Bf16IndexerFwd";
        case Bf16IndexerFwdKernel::LargeD: return "Bf16IndexerFwdLargeD";
        case Bf16IndexerFwdKernel::Hoisted: return "Bf16IndexerFwdHoisted";
        case Bf16IndexerFwdKernel::Prefetch: return "Bf16IndexerFwdPrefetch";
        case Bf16IndexerFwdKernel::ScoreRing: return "Bf16IndexerFwdScoreRing";
    }
    return nullptr;
}

// Whether the kernel adds the warps' partial scores to a row's by atomics, in whatever order they arrive.
constexpr bool bf16IndexerFwdAddsAtomically(Bf16IndexerFwdKernel kernel) noexcept {
    return kernel == Bf16IndexerFwdKernel::Staged || kernel == Bf16IndexerFwdKernel::LargeD ||
           kernel == Bf16IndexerFwdKernel::Hoisted || kernel == Bf16IndexerFwdKernel::Prefetch;
}

// The problem's operands as the BF16 kernels' call takes them.
inline Bf16IndexScoreCall bf16IndexerFwdCall(const IndexerFwdProblem& problem) {
    return {problem.getQueryMemory(),
            problem.getKeyMemory(),
            problem.getWeightsMemory(),
            static_cast<float*>(problem.getScoresMemory()),
            static_cast<int>(problem.getBatch()),
            static_cast<int>(problem.getQueryLength()),
            static_cast<int>(problem.getKeyLength()),
            static_cast<int>(problem.getQueryHeads()),
            static_cast<int>(problem.getHeadDim()),
            static_cast<int>(problem.getRatio()),
            problem.getSmScale()};
}

// The Indexer forward for q, k and w in BF16 by Kernel, a block per query row or per four of them. A kernel that
// adds by atomics is not an option under FTRAIN_FORCE_DETERMINISTIC.
template<Bf16IndexerFwdKernel Kernel>
class Bf16IndexerFwdBase : public Primitive {
  public:
    static const char* name() noexcept { return bf16IndexerFwdName(Kernel); }

    static bool isApplicable(const IndexerFwdProblem& problem) {
        // What every kernel needs: q, k and w in BF16, staged in whole 8-byte vectors; a row of whole 16-element head
        // fragments to score; 32-bit indexing; and a device with the MMAC path.
        const std::uintptr_t q      = reinterpret_cast<std::uintptr_t>(problem.getQueryMemory());
        const std::uintptr_t k      = reinterpret_cast<std::uintptr_t>(problem.getKeyMemory());
        const std::uintptr_t w      = reinterpret_cast<std::uintptr_t>(problem.getWeightsMemory());
        const std::uintptr_t scores = reinterpret_cast<std::uintptr_t>(problem.getScoresMemory());
        if (problem.getQueryDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getKeyDataType() != FTRAIN_DATA_TYPE_BF16 ||
            problem.getWeightsDataType() != FTRAIN_DATA_TYPE_BF16) {
            return false;
        }
        if ((q | k) % 8 != 0 || w % alignof(std::uint16_t) != 0 || scores % alignof(float) != 0) { return false; }
        if (problem.getBatch() == 0 || problem.getQueryHeads() == 0 || problem.getKeyLength() == 0 ||
            problem.getQueryLength() == 0) {
            return false;
        }
        if (!problem.hasInt32Indexing() || problem.getQueryHeads() > 128 ||
            !supportsArchitecture(problem.getDevice().arch)) {
            return false;
        }
        if (bf16IndexerFwdAddsAtomically(Kernel) && problem.getRestrictions().force_deterministic) { return false; }
        const std::uint32_t dim = problem.getHeadDim();
        if (dim == 0 || dim > kDenseScoreMaxHeadDim || dim % kDenseScoreHeadDimMultiple != 0) { return false; }
        const std::uint32_t heads = problem.getQueryHeads();
        const std::size_t shared  = problem.getDevice().shared_memory;
        const int keys            = static_cast<int>(problem.getKeyLength());
        const int width           = static_cast<int>(dim);
        const int count           = static_cast<int>(heads);
        // What each kernel needs on top.
        switch (Kernel) {
            case Bf16IndexerFwdKernel::MultiQuery:
                // 16, 32 or 64 heads of 128, operands 16 bytes apart, and the batch on the grid's second dimension.
                return dim == 128 && (heads == 16 || heads == 32 || heads == 64) && (q | k | w) % 16 == 0 &&
                       problem.getBatch() <= 65535 && shared >= kBf16IndexScoreSharedBytes;
            case Bf16IndexerFwdKernel::Transposed:
                // 32 or 64 heads of 128, operands 16 bytes apart, and the batch on the grid's second dimension.
                return dim == 128 && (heads == 32 || heads == 64) && (q | k | w) % 16 == 0 &&
                       problem.getBatch() <= 65535 && shared >= kBf16IndexScoreSharedBytes;
            case Bf16IndexerFwdKernel::Staged:
                // Any head count up to 64 and head dimension up to 128. A row too big for the shared memory goes
                // to the tiled kernel, which reads q and k in 16-byte vectors.
                return heads <= 64 && dim <= 128 &&
                       (denseMmacSharedBytes(count, width, keys) <= shared ||
                        ((q | k) % 16 == 0 && denseTypedScoreTileColumns(FTRAIN_DATA_TYPE_BF16, keys, shared) != 0));
            case Bf16IndexerFwdKernel::LargeD:
                // Any head count, in the widths the kernel is instantiated for. A row too big for the shared
                // memory goes to the tiled kernel, which reads q and k in 16-byte vectors.
                return (dim <= 128 || dim == 256 || dim == 448 || dim == 512) &&
                       (denseMmacLargeDSharedBytes(count, width, keys) <= shared ||
                        ((q | k) % 16 == 0 && denseTypedScoreTileColumns(FTRAIN_DATA_TYPE_BF16, keys, shared) != 0));
            case Bf16IndexerFwdKernel::Hoisted:
                // A multiple of 16 heads up to 64, head dimension 64 or 128.
                return heads <= 64 && heads % 16 == 0 && (dim == 64 || dim == 128) &&
                       shared >= denseMmacV2SharedBytes(width, keys);
            case Bf16IndexerFwdKernel::Prefetch:
                // The hoisted kernel's shape, with k read in 16-byte vectors.
                return heads <= 64 && heads % 16 == 0 && (dim == 64 || dim == 128) && k % 16 == 0 &&
                       shared >= denseMmacV2SharedBytes(width, keys);
            case Bf16IndexerFwdKernel::ScoreRing:
                // 64 heads of 128, with k read in 16-byte vectors.
                return heads == 64 && dim == 128 && k % 16 == 0 && shared >= densePrefetchRingSharedBytes(width);
        }
        return false;
    }

    explicit Bf16IndexerFwdBase(const IndexerFwdProblem& problem) : call_(bf16IndexerFwdCall(problem)) {}

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override {
        switch (Kernel) {
            case Bf16IndexerFwdKernel::MultiQuery: launchBf16MultiQueryScore(stream, call_); return;
            case Bf16IndexerFwdKernel::Transposed: launchBf16TransposedScore(stream, call_); return;
            case Bf16IndexerFwdKernel::Staged: launchBf16StagedScore(stream, call_); return;
            case Bf16IndexerFwdKernel::LargeD: launchBf16LargeDScore(stream, call_); return;
            case Bf16IndexerFwdKernel::Hoisted: launchBf16HoistedScore(stream, call_); return;
            case Bf16IndexerFwdKernel::Prefetch: launchBf16PrefetchScore(stream, call_); return;
            case Bf16IndexerFwdKernel::ScoreRing: launchBf16ScoreRingScore(stream, call_);
        }
    }

    const char* getName() const noexcept override { return name(); }

  private:
    const Bf16IndexScoreCall call_;
};

// Four query rows share one 64-key K tile, one query a wave: 16, 32 or 64 heads of head dimension 128.
using Bf16IndexerFwdMultiQuery = Bf16IndexerFwdBase<Bf16IndexerFwdKernel::MultiQuery>;
// Four query waves share one K tile, each keeping its own Q: 32 or 64 heads of head dimension 128.
using Bf16IndexerFwdTransposed = Bf16IndexerFwdBase<Bf16IndexerFwdKernel::Transposed>;
// The row's Q staged in shared memory: any head count up to 64 and head dimension up to 128.
using Bf16IndexerFwd = Bf16IndexerFwdBase<Bf16IndexerFwdKernel::Staged>;
// The heads in passes of 64, their fragments hoisted into registers: any head count, and the wide head dimensions.
using Bf16IndexerFwdLargeD = Bf16IndexerFwdBase<Bf16IndexerFwdKernel::LargeD>;
// The row's fragments hoisted straight from global memory: a multiple of 16 heads up to 64, head dimension 64 or 128.
using Bf16IndexerFwdHoisted = Bf16IndexerFwdBase<Bf16IndexerFwdKernel::Hoisted>;
// The hoisted kernel, reading the next K chunk while it scores the current one: the same shapes.
using Bf16IndexerFwdPrefetch = Bf16IndexerFwdBase<Bf16IndexerFwdKernel::Prefetch>;
// The prefetch kernel retiring each 32-key score tile at once, with no atomics: 64 heads of head dimension 128.
using Bf16IndexerFwdScoreRing = Bf16IndexerFwdBase<Bf16IndexerFwdKernel::ScoreRing>;

// The Indexer forward for q and k in BF16 with w in FP32: the transposed kernel, which takes the call as it is
// in one shape: 32 heads of 128, ratio 4, at least 512 queries, 512 to 8192 keys and at most 65535 batches.
class Bf16QkFp32WeightIndexerFwd final : public Primitive {
  public:
    static const char* name() { return "Bf16QkFp32WeightIndexerFwd"; }

    static bool isApplicable(const IndexerFwdProblem& problem) {
        if (problem.getQueryDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getKeyDataType() != FTRAIN_DATA_TYPE_BF16 ||
            problem.getWeightsDataType() != FTRAIN_DATA_TYPE_FP32) {
            return false;
        }
        if (problem.getBatch() == 0 || problem.getQueryHeads() == 0) { return false; }
        if (!problem.hasInt32Indexing()) { return false; }
        if (reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) % kDenseScoreVectorBytes != 0 ||
            reinterpret_cast<std::uintptr_t>(problem.getKeyMemory()) % kDenseScoreVectorBytes != 0) {
            return false;
        }
        if (reinterpret_cast<std::uintptr_t>(problem.getWeightsMemory()) % alignof(float) != 0 ||
            reinterpret_cast<std::uintptr_t>(problem.getScoresMemory()) % alignof(float) != 0) {
            return false;
        }
        if (problem.getQueryHeads() != 32 || problem.getHeadDim() != 128 || problem.getRatio() != 4 ||
            problem.getQueryLength() < 512 || problem.getKeyLength() < 512 || problem.getKeyLength() > 8192 ||
            problem.getBatch() > 65535) {
            return false;
        }
        return supportsArchitecture(problem.getDevice().arch);
    }

    explicit Bf16QkFp32WeightIndexerFwd(const IndexerFwdProblem& problem) : call_(bf16IndexerFwdCall(problem)) {}

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override { launchBf16QkFp32WeightScore(stream, call_); }

    const char* getName() const noexcept override { return name(); }

  private:
    const Bf16IndexScoreCall call_;
};

}  // namespace dsa
}  // namespace ftrain

#endif
