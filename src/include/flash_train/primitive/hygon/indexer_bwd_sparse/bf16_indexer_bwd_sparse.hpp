// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_PRIMITIVE_HYGON_INDEXER_BWD_SPARSE_BF16_INDEXER_BWD_SPARSE_HPP_
#define FTRAIN_PRIMITIVE_HYGON_INDEXER_BWD_SPARSE_BF16_INDEXER_BWD_SPARSE_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "flash_train/common.h"

#include "flash_train/family/indexer_bwd_sparse/problem.hpp"
#include "flash_train/primitive.hpp"

namespace ftrain {

#if defined(__HIPCC__)
// A selected NaNremains visible to the KL score gradient, as in Torch.
__device__ __forceinline__ float idxb_clamp_min(float value, float minimum) {
    return value < minimum ? minimum : value;
}
#endif

template<class Implementation>
bool bf16IndexerBwdSparseAlgorithmFits(int heads, int width, int columns);

bool bf16IndexerBwdSparseDenseMmacSupported();
constexpr int kIndexerBwdSparseOrderedQueryChunk = 128;
inline constexpr bool bf16IndexerBwdSparseUsesGfx936QueryTiles(int batch, int rows, int keys, int topk) {
    return batch == 1 && rows == 4096 && keys == 1024 && topk == 512;
}
inline constexpr bool bf16IndexerBwdSparseUsesQueryTiles(int batch, int rows, int keys, int topk) {
    return batch == 1 && ((rows >= 2048 && keys == 1024 && topk == 1024) ||
                          (rows == 4096 && keys == 4096 && topk == 2048));
}
void bf16IndexerBwdSparseZeroWorkspace(FTrainStream stream, void* memory, std::uint64_t bytes);
std::uint64_t bf16IndexerBwdSparseCsrWorkspaceBytes(int rows, int keys);
using Bf16IndexerBwdSparseLaunch = bool (*)(FTrainStream stream, const void* index_q, const void* weights,
                                            const void* index_k, float* attn_score, const float* index_score,
                                            const int* topk_indices, void* dq, void* dw, void* dk, float* dk_float,
                                            int* done_count, int batch, int query_length, int key_length, int heads,
                                            int head_dim, int selection_width, float sm_scale, float loss_coeff,
                                            float grad_loss, bool topk_indices_global, const float* grad_loss_device);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<class Implementation, int WIDTH, int NW, bool DEVICE_SCALE>
bool launchBf16IndexerBwdSparse(FTrainStream stream, const void* index_q, const void* weights, const void* index_k,
                                float* attn_score, const float* index_score, const int* topk_indices, void* dq,
                                void* dw, void* dk, float* dk_float, int* done_count, int batch, int query_length,
                                int key_length, int heads, int head_dim, int selection_width, float sm_scale,
                                float loss_coeff, float grad_loss, bool topk_indices_global,
                                const float* grad_loss_device);

// One dtype chain of the IndexerBwdSparse family. dk accumulates in FP32 and
// is cast by the last arriving block, so the Primitive owns the accumulator
// and the completion counter and clears both on the stream.
template<class Implementation>
class Bf16IndexerBwdSparseBase : public Primitive<IndexerBwdSparseProblem> {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr bool kOrdered          = false;
    static constexpr bool kOrderedCsr       = false;
    static constexpr bool kGeneric          = false;
    static constexpr bool kGenericCast      = false;
    static constexpr bool kAligned          = false;
    static constexpr bool kAlignedCast      = false;
    static constexpr bool kCachedScores     = false;
    static constexpr bool kCachedScoresCast = false;
    static constexpr bool kTwoWave          = false;
    static constexpr bool kTwoWaveCast      = false;
    static constexpr bool kPaddedBufferCast = false;
    static constexpr bool kPaddedFlatCast   = false;

    const char* getName() const noexcept override;
    std::unique_ptr<PrimitiveBase> clone() const override;
    Result isApplicable(const IndexerBwdSparseProblem& problem, const Constraints& constraints) const override;
    Result validateOperands(const IndexerBwdSparseProblem& problem, const Constraints& constraints,
                            bool ordered_storage = false) const;
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;
    void configure(const IndexerBwdSparseProblem& problem) override;

  protected:
    Bf16IndexerBwdSparseBase()                                = default;
    Bf16IndexerBwdSparseBase(const Bf16IndexerBwdSparseBase&) = default;

  private:
    void executeImpl(const Resources& resources) override;
    Bf16IndexerBwdSparseLaunch launch_ = nullptr;

    const void* index_q_             = nullptr;
    const void* weights_             = nullptr;
    const void* index_k_             = nullptr;
    const void* index_score_         = nullptr;
    const int* topk_indices_         = nullptr;
    float* score_gradient_           = nullptr;
    void* dq_                        = nullptr;
    void* dw_                        = nullptr;
    void* dk_                        = nullptr;
    int batch_                       = 0;
    int query_length_                = 0;
    int key_length_                  = 0;
    int heads_                       = 0;
    int head_dim_                    = 0;
    int selection_width_             = 0;
    float sm_scale_                  = 0.0F;
    float loss_coeff_                = 0.0F;
    const float* grad_loss_device_   = nullptr;
    float grad_loss_                 = 0.0F;
    bool topk_indices_global_        = false;
    std::uint64_t workspace_bytes_   = 0;
    std::uint64_t dk_float_offset_   = 0;
    std::uint64_t done_count_offset_ = 0;
};

class Bf16IndexerBwdSparseOrdered final : public Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparseOrdered> {
  public:
    static constexpr const char* kName = "Bf16IndexerBwdSparseOrdered";
    static constexpr bool kOrdered = true;
};

class Bf16IndexerBwdSparseOrderedCsr final : public Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparseOrderedCsr> {
  public:
    static constexpr const char* kName = "Bf16IndexerBwdSparseOrderedCsr";
    static constexpr bool kOrderedCsr = true;
};

class Bf16IndexerBwdSparsePaddedBufferCast final
    : public Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparsePaddedBufferCast> {
  public:
    static constexpr const char* kName      = "Bf16IndexerBwdSparsePaddedBufferCast";
    static constexpr bool kPaddedBufferCast = true;
};

class Bf16IndexerBwdSparsePaddedFlatCast final : public Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparsePaddedFlatCast> {
  public:
    static constexpr const char* kName    = "Bf16IndexerBwdSparsePaddedFlatCast";
    static constexpr bool kPaddedFlatCast = true;
};

class Bf16IndexerBwdSparse final : public Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparse> {
  public:
    static constexpr const char* kName = "Bf16IndexerBwdSparse";
    static constexpr bool kGeneric     = true;
};

class Bf16IndexerBwdSparseGenericCast final : public Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparseGenericCast> {
  public:
    static constexpr const char* kName = "Bf16IndexerBwdSparseGenericCast";
    static constexpr bool kGenericCast = true;
};

class Bf16IndexerBwdSparseAligned final : public Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparseAligned> {
  public:
    static constexpr const char* kName = "Bf16IndexerBwdSparseAligned";
    static constexpr bool kAligned     = true;
};

class Bf16IndexerBwdSparseAlignedCast final : public Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparseAlignedCast> {
  public:
    static constexpr const char* kName = "Bf16IndexerBwdSparseAlignedCast";
    static constexpr bool kAlignedCast = true;
};

class Bf16IndexerBwdSparseCachedScores final : public Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparseCachedScores> {
  public:
    static constexpr const char* kName  = "Bf16IndexerBwdSparseCachedScores";
    static constexpr bool kCachedScores = true;
};

class Bf16IndexerBwdSparseCachedScoresCast final
    : public Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparseCachedScoresCast> {
  public:
    static constexpr const char* kName      = "Bf16IndexerBwdSparseCachedScoresCast";
    static constexpr bool kCachedScoresCast = true;
};

class Bf16IndexerBwdSparseTwoWave final : public Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparseTwoWave> {
  public:
    static constexpr const char* kName = "Bf16IndexerBwdSparseTwoWave";
    static constexpr bool kTwoWave     = true;
};

class Bf16IndexerBwdSparseTwoWaveCast final : public Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparseTwoWaveCast> {
  public:
    static constexpr const char* kName = "Bf16IndexerBwdSparseTwoWaveCast";
    static constexpr bool kTwoWaveCast = true;
};

struct SparseIndexerHashArgs {
    const void* q = nullptr;
    const void* w = nullptr;
    const void* k = nullptr;
    float* signal = nullptr;
    const float* probabilities = nullptr;
    const int* indices = nullptr;
    void* dq = nullptr;
    void* dw = nullptr;
    void* dk = nullptr;
    const float* grad_device = nullptr;
    int rows = 0;
    int keys = 0;
    int batches = 0;
    int queries_per_batch = 0;
    int keys_per_batch = 0;
    int heads = 0;
    int dim = 0;
    int width = 0;
    float scale = 0.0f;
    float loss = 0.0f;
    float grad = 0.0f;
    bool global = false;
};

void launchBf16IndexerBwdSparseOrderedSlots(FTrainStream, const SparseIndexerHashArgs&, float*, std::size_t);
void launchFp16IndexerBwdSparseOrderedSlots(FTrainStream, const SparseIndexerHashArgs&, float*, std::size_t);
void launchFp32IndexerBwdSparseOrderedSlots(FTrainStream, const SparseIndexerHashArgs&, float*, std::size_t);

struct SparseIndexerHashWorkspace {
    static constexpr std::uint64_t compact_alignment = 16;
    std::uint64_t partial_elements = 0;
    std::uint64_t hash_elements = 0;
    std::uint64_t bitmap_elements = 0;
    std::uint64_t slots = 0;
    int row_words = 0;
    int groups = 0;
    std::size_t shared_bytes = 0;
    std::size_t sort_bytes = 0;
    bool sorted = false;
    bool compact_partial = false;
};

std::size_t sparseIndexerSortWorkspace(int slots, int keys);
bool useCompactSparseIndexerWorkspace(const SparseIndexerHashArgs&, FTrainNumericType,
                                      const SparseIndexerHashWorkspace&);

void launchSparseIndexerOrderedHash(FTrainStream, const SparseIndexerHashArgs&, FTrainNumericType,
                                    const SparseIndexerHashWorkspace&, void*);

class IndexerBwdSparseOrderedBase : public Primitive<IndexerBwdSparseProblem> {
  public:
    Result isApplicable(const IndexerBwdSparseProblem&, const Constraints&) const override;
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;
    void configure(const IndexerBwdSparseProblem&) override;

  protected:
    IndexerBwdSparseOrderedBase(FTrainNumericType compute, bool mixed, bool sorted)
        : compute_(compute), mixed_(mixed), sorted_(sorted) {}

  private:
    void executeImpl(const Resources&) override;

    struct Conversion {
        FTrainNumericType type = FTRAIN_NUMERIC_TYPE_FP32;
        std::uint64_t elements = 0, input = 0, output = 0;
    };
    SparseIndexerHashArgs args_;
    SparseIndexerHashWorkspace layout_;
    std::array<Conversion, 3> conversions_;
    FTrainNumericType compute_;
    bool mixed_;
    bool sorted_;
    std::uint64_t bytes_ = 0;
};

template<FTrainNumericType Compute, bool Mixed, bool Sorted>
struct IndexerBwdSparseOrderedSpec {
    static constexpr auto compute = Compute;
    static constexpr bool mixed = Mixed;
    static constexpr bool sorted = Sorted;
};

template<typename Spec>
class TypedIndexerBwdSparseOrdered final : public IndexerBwdSparseOrderedBase {
  public:
    TypedIndexerBwdSparseOrdered() : IndexerBwdSparseOrderedBase(Spec::compute, Spec::mixed, Spec::sorted) {}

    const char* getName() const noexcept override { return Spec::name; }
    std::unique_ptr<PrimitiveBase> clone() const override {
        return std::make_unique<TypedIndexerBwdSparseOrdered>(*this);
    }
};

struct Bf16IndexerBwdSparseOrderedHashSpec : IndexerBwdSparseOrderedSpec<FTRAIN_NUMERIC_TYPE_BF16, false, false> {
    static constexpr const char* name = "Bf16IndexerBwdSparseOrderedHash";
};
using Bf16IndexerBwdSparseOrderedHash = TypedIndexerBwdSparseOrdered<Bf16IndexerBwdSparseOrderedHashSpec>;

struct Fp16IndexerBwdSparseOrderedHashSpec : IndexerBwdSparseOrderedSpec<FTRAIN_NUMERIC_TYPE_FP16, false, false> {
    static constexpr const char* name = "Fp16IndexerBwdSparseOrderedHash";
};
using Fp16IndexerBwdSparseOrderedHash = TypedIndexerBwdSparseOrdered<Fp16IndexerBwdSparseOrderedHashSpec>;

struct Fp32IndexerBwdSparseOrderedHashSpec : IndexerBwdSparseOrderedSpec<FTRAIN_NUMERIC_TYPE_FP32, false, false> {
    static constexpr const char* name = "Fp32IndexerBwdSparseOrderedHash";
};
using Fp32IndexerBwdSparseOrderedHash = TypedIndexerBwdSparseOrdered<Fp32IndexerBwdSparseOrderedHashSpec>;

struct MixedFp32IndexerBwdSparseOrderedHashSpec : IndexerBwdSparseOrderedSpec<FTRAIN_NUMERIC_TYPE_FP32, true, false> {
    static constexpr const char* name = "MixedFp32IndexerBwdSparseOrderedHash";
};
using MixedFp32IndexerBwdSparseOrderedHash = TypedIndexerBwdSparseOrdered<MixedFp32IndexerBwdSparseOrderedHashSpec>;

struct Bf16IndexerBwdSparseOrderedSortedSpec : IndexerBwdSparseOrderedSpec<FTRAIN_NUMERIC_TYPE_BF16, false, true> {
    static constexpr const char* name = "Bf16IndexerBwdSparseOrderedSorted";
};
using Bf16IndexerBwdSparseOrderedSorted = TypedIndexerBwdSparseOrdered<Bf16IndexerBwdSparseOrderedSortedSpec>;

struct Fp16IndexerBwdSparseOrderedSortedSpec : IndexerBwdSparseOrderedSpec<FTRAIN_NUMERIC_TYPE_FP16, false, true> {
    static constexpr const char* name = "Fp16IndexerBwdSparseOrderedSorted";
};
using Fp16IndexerBwdSparseOrderedSorted = TypedIndexerBwdSparseOrdered<Fp16IndexerBwdSparseOrderedSortedSpec>;

struct Fp32IndexerBwdSparseOrderedSortedSpec : IndexerBwdSparseOrderedSpec<FTRAIN_NUMERIC_TYPE_FP32, false, true> {
    static constexpr const char* name = "Fp32IndexerBwdSparseOrderedSorted";
};
using Fp32IndexerBwdSparseOrderedSorted = TypedIndexerBwdSparseOrdered<Fp32IndexerBwdSparseOrderedSortedSpec>;

struct MixedFp32IndexerBwdSparseOrderedSortedSpec : IndexerBwdSparseOrderedSpec<FTRAIN_NUMERIC_TYPE_FP32, true, true> {
    static constexpr const char* name = "MixedFp32IndexerBwdSparseOrderedSorted";
};
using MixedFp32IndexerBwdSparseOrderedSorted = TypedIndexerBwdSparseOrdered<MixedFp32IndexerBwdSparseOrderedSortedSpec>;

}  // namespace ftrain

#endif
