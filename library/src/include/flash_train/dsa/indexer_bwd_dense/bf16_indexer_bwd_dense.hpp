// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_INDEXER_BWD_DENSE_BF16_INDEXER_BWD_DENSE_HPP_
#define FTRAIN_DSA_INDEXER_BWD_DENSE_BF16_INDEXER_BWD_DENSE_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "flash_train/dsa/indexer_bwd_dense.hpp"
#include "flash_train/dsa/indexer_bwd_dense_thd.hpp"

namespace ftrain {
namespace dsa {

// Copied with the launch argument list. A device scalar is loaded by the
// producer on its stream, including each replay of a captured graph.
struct DenseIndexerGradLoss {
    const float* device = nullptr;
    float host          = 0.0f;
};

bool bf16IndexerBwdDenseLaunchFits(int heads, int width, int columns, int queries);

bool bf16IndexerBwdDenseDenseMmacSupported();
void bf16IndexerBwdDenseZeroWorkspace(hipStream_t stream, void* memory, std::uint64_t bytes);
using Bf16IndexerBwdDenseLaunch = bool (*)(hipStream_t stream, const void* index_q, const void* weights,
                                           const void* index_k, const float* attn_score, const float* attn_l1norm,
                                           float* index_score, const float* index_lse, void* dq, void* dw, void* dk,
                                           float* dk_float, int* done_count, int batch, int query_length,
                                           int key_length, int heads, int head_dim, int ratio, float sm_scale,
                                           float loss_coeff, DenseIndexerGradLoss grad_loss);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<class Implementation, int WIDTH, bool HAS_PAIR, bool HAS_PROOF>
bool launchBf16IndexerBwdDense(hipStream_t stream, const void* index_q, const void* weights, const void* index_k,
                               const float* attn_score, const float* attn_l1norm, float* index_score,
                               const float* index_lse, void* dq, void* dw, void* dk, float* dk_float, int* done_count,
                               int batch, int query_length, int key_length, int heads, int head_dim, int ratio,
                               float sm_scale, float loss_coeff, DenseIndexerGradLoss grad_loss);

// One dtype chain of the IndexerBwdDense family: the ported dense indexer
// backward with its FP32 dk accumulator and completion counter.
template<class Implementation>
class Bf16IndexerBwdDenseBase : public Primitive {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr bool kFused   = false;
    static constexpr bool kPair    = false;
    static constexpr bool kProof   = false;
    static constexpr bool kOrdered = false;
    static constexpr bool kTwoWave = false;

    static const char* name() noexcept { return Implementation::kName; }

    static bool isApplicable(const IndexerBwdDenseProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Bf16IndexerBwdDenseBase(const IndexerBwdDenseProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    Bf16IndexerBwdDenseLaunch launch_ = nullptr;

    const void* index_q_      = nullptr;
    const void* weights_      = nullptr;
    const void* index_k_      = nullptr;
    const float* attn_score_  = nullptr;
    const float* attn_l1norm_ = nullptr;
    const float* index_lse_   = nullptr;
    float* score_gradient_    = nullptr;
    void* dq_                 = nullptr;
    void* dw_                 = nullptr;
    void* dk_                 = nullptr;
    int batch_                = 0;
    int query_length_         = 0;
    int key_length_           = 0;
    int heads_                = 0;
    int head_dim_             = 0;
    int ratio_                = 0;
    float sm_scale_           = 0.0F;
    float loss_coeff_         = 0.0F;
    DenseIndexerGradLoss grad_loss_;
    std::uint64_t workspace_bytes_   = 0;
    std::uint64_t dk_float_offset_   = 0;
    std::uint64_t done_count_offset_ = 0;
};

class Bf16IndexerBwdDense final : public Bf16IndexerBwdDenseBase<Bf16IndexerBwdDense> {
  public:
    using Bf16IndexerBwdDenseBase<Bf16IndexerBwdDense>::Bf16IndexerBwdDenseBase;
    static constexpr const char* kName = "Bf16IndexerBwdDense";
    static constexpr bool kFused       = true;
};

constexpr int kBf16IndexerBwdDenseOrderedQueryChunk = 128;

class Bf16IndexerBwdDenseOrdered final : public Bf16IndexerBwdDenseBase<Bf16IndexerBwdDenseOrdered> {
  public:
    using Bf16IndexerBwdDenseBase<Bf16IndexerBwdDenseOrdered>::Bf16IndexerBwdDenseBase;
    static constexpr const char* kName = "Bf16IndexerBwdDenseOrdered";
    static constexpr bool kOrdered     = true;
    static constexpr bool kFused       = true;
};

class Bf16IndexerBwdDenseTwoWave final : public Bf16IndexerBwdDenseBase<Bf16IndexerBwdDenseTwoWave> {
  public:
    using Bf16IndexerBwdDenseBase<Bf16IndexerBwdDenseTwoWave>::Bf16IndexerBwdDenseBase;
    static constexpr const char* kName = "Bf16IndexerBwdDenseTwoWave";
    static constexpr bool kTwoWave     = true;
};

class Bf16IndexerBwdDenseTwoWavePair final : public Bf16IndexerBwdDenseBase<Bf16IndexerBwdDenseTwoWavePair> {
  public:
    using Bf16IndexerBwdDenseBase<Bf16IndexerBwdDenseTwoWavePair>::Bf16IndexerBwdDenseBase;
    static constexpr const char* kName = "Bf16IndexerBwdDenseTwoWavePair";
    static constexpr bool kTwoWave     = true;
    static constexpr bool kPair        = true;
};

class Bf16IndexerBwdDenseTwoWaveProof final : public Bf16IndexerBwdDenseBase<Bf16IndexerBwdDenseTwoWaveProof> {
  public:
    using Bf16IndexerBwdDenseBase<Bf16IndexerBwdDenseTwoWaveProof>::Bf16IndexerBwdDenseBase;
    static constexpr const char* kName = "Bf16IndexerBwdDenseTwoWaveProof";
    static constexpr bool kTwoWave     = true;
    static constexpr bool kProof       = true;
};

struct DenseIndexerWideArgs {
    const void* q       = nullptr;
    const void* weights = nullptr;
    const void* k       = nullptr;
    const float* target = nullptr;
    const float* norm   = nullptr;
    const float* lse    = nullptr;
    float* signal       = nullptr;
    void* dq            = nullptr;
    void* dw            = nullptr;
    void* dk            = nullptr;
    const int* cuq      = nullptr;
    const int* cuk      = nullptr;
    const int* offsets  = nullptr;
    int sequences       = 0;
    int rows            = 0;
    int sq              = 0;
    int width           = 0;
    int keys            = 0;
    int heads           = 0;
    int ratio           = 0;
    float scale         = 0.0f;
    float loss          = 0.0f;
    DenseIndexerGradLoss grad;
};

using DenseIndexerWideLaunch = void (*)(hipStream_t, const DenseIndexerWideArgs&, void*, int, std::size_t);
DenseIndexerWideLaunch bindDenseIndexerWide(FTrainDataType dtype, int dim, bool ordered);

template<class Problem, bool Ordered>
class IndexerBwdDenseWideBase : public Primitive {
  public:
    static bool isApplicable(const Problem& problem, FTrainDataType compute, bool mixed);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit IndexerBwdDenseWideBase(const Problem& problem, FTrainDataType compute, bool mixed);

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;

    struct Cast {
        FTrainDataType type      = FTRAIN_DATA_TYPE_FP32;
        std::uint64_t elements   = 0;
        std::uint64_t in_offset  = 0;
        std::uint64_t out_offset = 0;
    };

    DenseIndexerWideArgs args_;
    std::array<Cast, 3> casts_{};
    FTrainDataType compute_;
    bool mixed_;
    DenseIndexerWideLaunch launch_ = nullptr;
    std::size_t shared_bytes_      = 0;
    std::uint64_t workspace_bytes_ = 0;
    int batch_rows_                = 0;
};

template<class Implementation, class Problem, FTrainDataType Compute, bool Ordered, bool Mixed = false>
class TypedIndexerBwdDenseWide : public IndexerBwdDenseWideBase<Problem, Ordered> {
  public:
    static const char* name() noexcept { return Implementation::kName; }
    const char* getName() const noexcept override { return name(); }

    static bool isApplicable(const Problem& problem) {
        return IndexerBwdDenseWideBase<Problem, Ordered>::isApplicable(problem, Compute, Mixed);
    }

    explicit TypedIndexerBwdDenseWide(const Problem& problem)
        : IndexerBwdDenseWideBase<Problem, Ordered>(problem, Compute, Mixed) {}
};

class Bf16IndexerBwdDenseWide final
    : public TypedIndexerBwdDenseWide<Bf16IndexerBwdDenseWide, IndexerBwdDenseProblem, FTRAIN_DATA_TYPE_BF16, false> {
  public:
    using TypedIndexerBwdDenseWide<Bf16IndexerBwdDenseWide, IndexerBwdDenseProblem, FTRAIN_DATA_TYPE_BF16,
                                   false>::TypedIndexerBwdDenseWide;
    static constexpr const char* kName = "Bf16IndexerBwdDenseWide";
};

class Bf16IndexerBwdDenseWideOrdered final
    : public TypedIndexerBwdDenseWide<Bf16IndexerBwdDenseWideOrdered, IndexerBwdDenseProblem, FTRAIN_DATA_TYPE_BF16,
                                      true> {
  public:
    using TypedIndexerBwdDenseWide<Bf16IndexerBwdDenseWideOrdered, IndexerBwdDenseProblem, FTRAIN_DATA_TYPE_BF16,
                                   true>::TypedIndexerBwdDenseWide;
    static constexpr const char* kName = "Bf16IndexerBwdDenseWideOrdered";
};

}  // namespace dsa
}  // namespace ftrain

#endif
