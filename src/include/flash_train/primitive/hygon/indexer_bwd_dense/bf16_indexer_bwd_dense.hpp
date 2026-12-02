// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_PRIMITIVE_HYGON_INDEXER_BWD_DENSE_BF16_INDEXER_BWD_DENSE_HPP_
#define FTRAIN_PRIMITIVE_HYGON_INDEXER_BWD_DENSE_BF16_INDEXER_BWD_DENSE_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>

#include "flash_train/common.h"

#include "flash_train/family/indexer_bwd_dense/problem.hpp"
#include "flash_train/family/indexer_bwd_dense_thd/problem.hpp"
#include "flash_train/primitive.hpp"

namespace ftrain {

// Copied with the launch argument list. A device scalar is loaded by the
// producer on its stream, including each replay of a captured graph.
struct DenseIndexerGradLoss {
    const float* device = nullptr;
    float host = 0.0f;
};

bool bf16IndexerBwdDenseLaunchFits(int heads, int width, int columns, int queries);

bool bf16IndexerBwdDenseDenseMmacSupported();
void bf16IndexerBwdDenseZeroWorkspace(FTrainStream stream, void* memory, std::uint64_t bytes);
using Bf16IndexerBwdDenseLaunch = bool (*)(FTrainStream stream, const void* index_q, const void* weights,
                                           const void* index_k, const float* attn_score, const float* attn_l1norm,
                                           float* index_score, const float* index_lse, void* dq, void* dw, void* dk,
                                           float* dk_float, int* done_count, int batch, int query_length,
                                           int key_length, int heads, int head_dim, int ratio, float sm_scale,
                                           float loss_coeff, DenseIndexerGradLoss grad_loss);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<class Implementation, int WIDTH, bool HAS_PAIR, bool HAS_PROOF>
bool launchBf16IndexerBwdDense(FTrainStream stream, const void* index_q, const void* weights, const void* index_k,
                               const float* attn_score, const float* attn_l1norm, float* index_score,
                               const float* index_lse, void* dq, void* dw, void* dk, float* dk_float, int* done_count,
                               int batch, int query_length, int key_length, int heads, int head_dim, int ratio,
                               float sm_scale, float loss_coeff, DenseIndexerGradLoss grad_loss);

// One dtype chain of the IndexerBwdDense family: the ported dense indexer
// backward with its FP32 dk accumulator and completion counter.
template<class Implementation>
class Bf16IndexerBwdDenseBase : public Primitive<IndexerBwdDenseProblem> {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr bool kFused   = false;
    static constexpr bool kPair    = false;
    static constexpr bool kProof   = false;
    static constexpr bool kOrdered = false;
    static constexpr bool kTwoWave = false;

    const char* getName() const noexcept override;
    std::unique_ptr<PrimitiveBase> clone() const override;
    Result isApplicable(const IndexerBwdDenseProblem& problem, const Constraints& constraints) const override;
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;
    void configure(const IndexerBwdDenseProblem& problem) override;

  protected:
    Bf16IndexerBwdDenseBase()                               = default;
    Bf16IndexerBwdDenseBase(const Bf16IndexerBwdDenseBase&) = default;

  private:
    void executeImpl(const Resources& resources) override;
    Bf16IndexerBwdDenseLaunch launch_ = nullptr;

    const void* index_q_             = nullptr;
    const void* weights_             = nullptr;
    const void* index_k_             = nullptr;
    const float* attn_score_         = nullptr;
    const float* attn_l1norm_        = nullptr;
    const float* index_lse_          = nullptr;
    float* score_gradient_           = nullptr;
    void* dq_                        = nullptr;
    void* dw_                        = nullptr;
    void* dk_                        = nullptr;
    int batch_                       = 0;
    int query_length_                = 0;
    int key_length_                  = 0;
    int heads_                       = 0;
    int head_dim_                    = 0;
    int ratio_                       = 0;
    float sm_scale_                  = 0.0F;
    float loss_coeff_                = 0.0F;
    DenseIndexerGradLoss grad_loss_;
    std::uint64_t workspace_bytes_   = 0;
    std::uint64_t dk_float_offset_   = 0;
    std::uint64_t done_count_offset_ = 0;
};

class Bf16IndexerBwdDense final : public Bf16IndexerBwdDenseBase<Bf16IndexerBwdDense> {
  public:
    static constexpr const char* kName = "Bf16IndexerBwdDense";
    static constexpr bool kFused       = true;
};

constexpr int kBf16IndexerBwdDenseOrderedQueryChunk = 128;

class Bf16IndexerBwdDenseOrdered final : public Bf16IndexerBwdDenseBase<Bf16IndexerBwdDenseOrdered> {
  public:
    static constexpr const char* kName = "Bf16IndexerBwdDenseOrdered";
    static constexpr bool kOrdered = true;
    static constexpr bool kFused = true;
};

class Bf16IndexerBwdDenseTwoWave final : public Bf16IndexerBwdDenseBase<Bf16IndexerBwdDenseTwoWave> {
  public:
    static constexpr const char* kName = "Bf16IndexerBwdDenseTwoWave";
    static constexpr bool kTwoWave     = true;
};

class Bf16IndexerBwdDenseTwoWavePair final : public Bf16IndexerBwdDenseBase<Bf16IndexerBwdDenseTwoWavePair> {
  public:
    static constexpr const char* kName = "Bf16IndexerBwdDenseTwoWavePair";
    static constexpr bool kTwoWave     = true;
    static constexpr bool kPair        = true;
};

class Bf16IndexerBwdDenseTwoWaveProof final : public Bf16IndexerBwdDenseBase<Bf16IndexerBwdDenseTwoWaveProof> {
  public:
    static constexpr const char* kName = "Bf16IndexerBwdDenseTwoWaveProof";
    static constexpr bool kTwoWave     = true;
    static constexpr bool kProof       = true;
};

struct DenseIndexerWideArgs {
    const void* q = nullptr;
    const void* weights = nullptr;
    const void* k = nullptr;
    const float* target = nullptr;
    const float* norm = nullptr;
    const float* lse = nullptr;
    float* signal = nullptr;
    void* dq = nullptr;
    void* dw = nullptr;
    void* dk = nullptr;
    const int* cuq = nullptr;
    const int* cuk = nullptr;
    const int* offsets = nullptr;
    int sequences = 0;
    int rows = 0;
    int sq = 0;
    int width = 0;
    int keys = 0;
    int heads = 0;
    int ratio = 0;
    float scale = 0.0f;
    float loss = 0.0f;
    DenseIndexerGradLoss grad;
};

using DenseIndexerWideLaunch = void (*)(FTrainStream, const DenseIndexerWideArgs&, void*, int, std::size_t);
DenseIndexerWideLaunch bindDenseIndexerWide(FTrainNumericType dtype, int dim, bool ordered);

template<class Problem, bool Ordered>
class IndexerBwdDenseWideBase : public Primitive<Problem> {
  public:
    Result isApplicable(const Problem& problem, const Constraints& constraints) const override;
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;
    void configure(const Problem& problem) override;

  protected:
    IndexerBwdDenseWideBase(FTrainNumericType compute, bool mixed) : compute_(compute), mixed_(mixed) {}

  private:
    void executeImpl(const Resources& resources) override;

    struct Cast {
        FTrainNumericType type = FTRAIN_NUMERIC_TYPE_FP32;
        std::uint64_t elements = 0;
        std::uint64_t in_offset = 0;
        std::uint64_t out_offset = 0;
    };

    DenseIndexerWideArgs args_;
    std::array<Cast, 3> casts_{};
    FTrainNumericType compute_;
    bool mixed_;
    DenseIndexerWideLaunch launch_ = nullptr;
    std::size_t shared_bytes_ = 0;
    std::uint64_t workspace_bytes_ = 0;
    int batch_rows_ = 0;
};

template<class Implementation, class Problem, FTrainNumericType Compute, bool Ordered, bool Mixed = false>
class TypedIndexerBwdDenseWide : public IndexerBwdDenseWideBase<Problem, Ordered> {
  public:
    const char* getName() const noexcept override { return Implementation::kName; }
    std::unique_ptr<PrimitiveBase> clone() const override {
        return std::make_unique<Implementation>(static_cast<const Implementation&>(*this));
    }

  protected:
    TypedIndexerBwdDenseWide() : IndexerBwdDenseWideBase<Problem, Ordered>(Compute, Mixed) {}
    TypedIndexerBwdDenseWide(const TypedIndexerBwdDenseWide&) = default;
};

class Bf16IndexerBwdDenseWide final
    : public TypedIndexerBwdDenseWide<Bf16IndexerBwdDenseWide, IndexerBwdDenseProblem,
                                      FTRAIN_NUMERIC_TYPE_BF16, false> {
  public:
    static constexpr const char* kName = "Bf16IndexerBwdDenseWide";
};

class Bf16IndexerBwdDenseWideOrdered final
    : public TypedIndexerBwdDenseWide<Bf16IndexerBwdDenseWideOrdered, IndexerBwdDenseProblem,
                                      FTRAIN_NUMERIC_TYPE_BF16, true> {
  public:
    static constexpr const char* kName = "Bf16IndexerBwdDenseWideOrdered";
};

}  // namespace ftrain

#endif
