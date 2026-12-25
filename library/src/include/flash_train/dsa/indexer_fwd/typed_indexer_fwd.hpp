// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_INDEXER_FWD_TYPED_INDEXER_FWD_HPP_
#define FTRAIN_DSA_INDEXER_FWD_TYPED_INDEXER_FWD_HPP_

#include <cstdint>

#include "flash_train/common.hpp"
#include "flash_train/dsa/dense_typed_score.hpp"
#include "flash_train/dsa/indexer_fwd.hpp"

namespace ftrain {
namespace dsa {

// The problem's operands as the typed kernels' call takes them: rows is the batches' query rows.
inline DenseTypedScoreCall typedIndexerFwdCall(const IndexerFwdProblem& problem) {
    return {problem.getQueryMemory(),
            problem.getKeyMemory(),
            problem.getWeightsMemory(),
            nullptr,
            static_cast<float*>(problem.getScoresMemory()),
            nullptr,
            static_cast<int>(problem.getBatch()) * static_cast<int>(problem.getQueryLength()),
            static_cast<int>(problem.getQueryLength()),
            static_cast<int>(problem.getKeyLength()),
            static_cast<int>(problem.getQueryHeads()),
            static_cast<int>(problem.getHeadDim()),
            static_cast<int>(problem.getRatio()),
            problem.getSmScale()};
}

// The Indexer forward for q, k and w in kStorage by one kernel: the row kernel, one block per query row, or, with
// kTiled, the kernel in key tiles of a row. The row kernel adds the waves' partial scores in whatever order they
// arrive; the tiled kernel scores the same from run to run.
template<FTrainDataType kStorage, bool kTiled>
class TypedIndexerFwdBase : public Primitive {
  public:
    // The implementation's name in the registry: the row kernel's, or the tiled kernel's.
    static const char* name() noexcept {
        switch (kStorage) {
            case FTRAIN_DATA_TYPE_FP32: return kTiled ? "Fp32IndexerFwdTiled" : "Fp32IndexerFwd";
            case FTRAIN_DATA_TYPE_FP16: return kTiled ? "Fp16IndexerFwdTiled" : "Fp16IndexerFwd";
            default: return nullptr;
        }
    }

    static bool isApplicable(const IndexerFwdProblem& problem) {
        const std::uintptr_t q = reinterpret_cast<std::uintptr_t>(problem.getQueryMemory());
        const std::uintptr_t k = reinterpret_cast<std::uintptr_t>(problem.getKeyMemory());
        // dsa_copy_as stages complete vectors, not just individual elements.
        if ((q | k) % kDenseScoreVectorBytes != 0) { return false; }
        if (problem.getBatch() == 0 || problem.getQueryHeads() == 0) { return false; }
        if (!problem.hasInt32Indexing()) { return false; }
        if (!kTiled && problem.getRestrictions().force_deterministic) { return false; }
        if (problem.getQueryDataType() != kStorage || problem.getKeyDataType() != kStorage ||
            problem.getWeightsDataType() != kStorage) {
            return false;
        }
        if (reinterpret_cast<std::uintptr_t>(problem.getWeightsMemory()) % elementBytes(kStorage) != 0 ||
            reinterpret_cast<std::uintptr_t>(problem.getScoresMemory()) % alignof(float) != 0) {
            return false;
        }
        if (problem.getKeyLength() == 0 || problem.getQueryLength() == 0) { return false; }
        const std::uint32_t head_dim = problem.getHeadDim();
        if (head_dim == 0 || head_dim > kDenseScoreMaxHeadDim || head_dim % kDenseScoreHeadDimMultiple != 0) {
            return false;
        }
        if (!supportsArchitecture(problem.getDevice().arch) || problem.getQueryHeads() > 128) { return false; }
        const int keys = static_cast<int>(problem.getKeyLength());
        if constexpr (kTiled) {
            return denseTypedScoreTileColumns(kStorage, keys, problem.getDevice().shared_memory) != 0;
        } else {
            return denseTypedScoreLdsBytes(kStorage, keys) <= problem.getDevice().shared_memory;
        }
    }

    explicit TypedIndexerFwdBase(const IndexerFwdProblem& problem) : call_(typedIndexerFwdCall(problem)) {}

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override {
        if constexpr (kTiled) {
            launchTiledDenseTypedScore(stream, DenseTypedScoreMode::Indexer, kStorage, call_);
            return;
        }
        launchDenseTypedScore(stream, DenseTypedScoreMode::Indexer, kStorage, call_);
    }

    const char* getName() const noexcept override { return name(); }

  private:
    const DenseTypedScoreCall call_;
};

// In FP32 storage: the row kernel, and the kernel in key tiles.
using Fp32IndexerFwd      = TypedIndexerFwdBase<FTRAIN_DATA_TYPE_FP32, false>;
using Fp32IndexerFwdTiled = TypedIndexerFwdBase<FTRAIN_DATA_TYPE_FP32, true>;

// The same in FP16 storage.
using Fp16IndexerFwd      = TypedIndexerFwdBase<FTRAIN_DATA_TYPE_FP16, false>;
using Fp16IndexerFwdTiled = TypedIndexerFwdBase<FTRAIN_DATA_TYPE_FP16, true>;

}  // namespace dsa
}  // namespace ftrain

#endif
