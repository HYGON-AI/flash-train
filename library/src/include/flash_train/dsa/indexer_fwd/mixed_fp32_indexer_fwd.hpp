// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_INDEXER_FWD_MIXED_FP32_INDEXER_FWD_HPP_
#define FTRAIN_DSA_INDEXER_FWD_MIXED_FP32_INDEXER_FWD_HPP_

#include <cstdint>
#include <initializer_list>

#include "flash_train/dsa/dense_typed_score.hpp"
#include "flash_train/dsa/indexer_fwd.hpp"
#include "flash_train/dsa/indexer_fwd/typed_indexer_fwd.hpp"
#include "flash_train/dsa/storage_cast.hpp"

namespace ftrain {
namespace dsa {

// The Indexer forward for q, k and w in differing FP32, FP16 and BF16 storage: every tensor widened to FP32 in
// the workspace the caller provides, then the row kernel, or, with kTiled, the kernel in key tiles of a row. The
// row kernel adds the waves' partial scores in whatever order they arrive.
template<bool kTiled>
class MixedFp32IndexerFwdBase : public Primitive {
  public:
    static const char* name() noexcept { return kTiled ? "MixedFp32IndexerFwdTiled" : "MixedFp32IndexerFwd"; }

    static bool isApplicable(const IndexerFwdProblem& problem) {
        if (problem.getBatch() == 0 || problem.getQueryHeads() == 0) { return false; }
        if (!problem.hasInt32Indexing()) { return false; }
        if (!kTiled && problem.getRestrictions().force_deterministic) { return false; }
        const FTrainDataType types[3] = {
            problem.getQueryDataType(), problem.getKeyDataType(), problem.getWeightsDataType()};
        if (types[0] == types[1] && types[0] == types[2]) { return false; }
        const void* const memories[3] = {problem.getQueryMemory(), problem.getKeyMemory(), problem.getWeightsMemory()};
        for (std::size_t i = 0; i < 3; ++i) {
            const bool fp32 = types[i] == FTRAIN_DATA_TYPE_FP32;
            if (!fp32 && types[i] != FTRAIN_DATA_TYPE_FP16 && types[i] != FTRAIN_DATA_TYPE_BF16) { return false; }
            if (reinterpret_cast<std::uintptr_t>(memories[i]) % (fp32 ? alignof(float) : alignof(std::uint16_t)) != 0) {
                return false;
            }
        }
        if (reinterpret_cast<std::uintptr_t>(problem.getScoresMemory()) % alignof(float) != 0) { return false; }
        // The q and k that stay FP32 go to the kernel's vector reads as they are.
        const std::uintptr_t vectors =
            (types[0] == FTRAIN_DATA_TYPE_FP32 ? reinterpret_cast<std::uintptr_t>(memories[0]) : 0) |
            (types[1] == FTRAIN_DATA_TYPE_FP32 ? reinterpret_cast<std::uintptr_t>(memories[1]) : 0);
        if (vectors % kDenseScoreVectorBytes != 0) { return false; }
        if (problem.getKeyLength() == 0 || problem.getQueryLength() == 0) { return false; }
        const std::uint32_t head_dim = problem.getHeadDim();
        if (head_dim == 0 || head_dim > kDenseScoreMaxHeadDim || head_dim % kDenseScoreHeadDimMultiple != 0) {
            return false;
        }
        if (!supportsArchitecture(problem.getDevice().arch) || problem.getQueryHeads() > 128) { return false; }
        const int keys = static_cast<int>(problem.getKeyLength());
        if constexpr (kTiled) {
            return denseTypedScoreTileColumns(FTRAIN_DATA_TYPE_FP32, keys, problem.getDevice().shared_memory) != 0;
        } else {
            return denseTypedScoreLdsBytes(FTRAIN_DATA_TYPE_FP32, keys) <= problem.getDevice().shared_memory;
        }
    }

    explicit MixedFp32IndexerFwdBase(const IndexerFwdProblem& problem)
        : call_(typedIndexerFwdCall(problem)), q_type_(problem.getQueryDataType()), k_type_(problem.getKeyDataType()),
          w_type_(problem.getWeightsDataType()),
          q_elements_(widenedElements(
              q_type_, {problem.getBatch(), problem.getQueryLength(), problem.getQueryHeads(), problem.getHeadDim()})),
          k_elements_(widenedElements(k_type_, {problem.getBatch(), problem.getKeyLength(), problem.getHeadDim()})),
          w_elements_(
              widenedElements(w_type_, {problem.getBatch(), problem.getQueryLength(), problem.getQueryHeads()})) {}

    uint64_t getRequiredWorkspaceBytes() const override {
        // The widened tensors start at the next 16-byte boundary of the caller's workspace.
        return kDenseScoreVectorBytes + (q_elements_ + k_elements_ + w_elements_) * sizeof(float);
    }

    void execute(void* workspace, uint64_t, hipStream_t stream) const override {
        auto* next = reinterpret_cast<unsigned char*>(
            (reinterpret_cast<std::uintptr_t>(workspace) + kDenseScoreVectorBytes - 1) & ~(kDenseScoreVectorBytes - 1));
        const void* const sources[3]    = {call_.q, call_.k, call_.w};
        const FTrainDataType types[3]   = {q_type_, k_type_, w_type_};
        const std::uint64_t elements[3] = {q_elements_, k_elements_, w_elements_};
        const void* widened[3]          = {sources[0], sources[1], sources[2]};
        for (std::size_t i = 0; i < 3; ++i) {
            if (elements[i] != 0) {
                castToFp32(stream, sources[i], types[i], next, elements[i]);
                widened[i]  = next;
                next       += elements[i] * sizeof(float);
            }
        }
        DenseTypedScoreCall call = call_;
        call.q                   = widened[0];
        call.k                   = widened[1];
        call.w                   = widened[2];
        if constexpr (kTiled) {
            launchTiledDenseTypedScore(stream, DenseTypedScoreMode::Indexer, FTRAIN_DATA_TYPE_FP32, call);
            return;
        }
        launchDenseTypedScore(stream, DenseTypedScoreMode::Indexer, FTRAIN_DATA_TYPE_FP32, call);
    }

    const char* getName() const noexcept override { return name(); }

  private:
    // The elements of a tensor of dims to widen to FP32: none when it already is in FP32.
    static std::uint64_t widenedElements(FTrainDataType type, std::initializer_list<std::uint64_t> dims) {
        if (type == FTRAIN_DATA_TYPE_FP32) { return 0; }
        std::uint64_t elements = 1;
        for (const std::uint64_t dim : dims) { elements *= dim; }
        return elements;
    }

    const DenseTypedScoreCall call_;
    FTrainDataType q_type_;
    FTrainDataType k_type_;
    FTrainDataType w_type_;
    // The elements to widen to FP32; none for a tensor that already is in FP32.
    std::uint64_t q_elements_;
    std::uint64_t k_elements_;
    std::uint64_t w_elements_;
};

// For differing storage: the row kernel on the widened tensors.
using MixedFp32IndexerFwd = MixedFp32IndexerFwdBase<false>;

// For differing storage: the kernel in key tiles on the widened tensors.
using MixedFp32IndexerFwdTiled = MixedFp32IndexerFwdBase<true>;

}  // namespace dsa
}  // namespace ftrain

#endif
