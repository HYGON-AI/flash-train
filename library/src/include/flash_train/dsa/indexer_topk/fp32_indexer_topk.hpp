// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_INDEXER_TOPK_FP32_INDEXER_TOPK_HPP_
#define FTRAIN_DSA_INDEXER_TOPK_FP32_INDEXER_TOPK_HPP_

#include <cstdint>

#include "flash_train/dsa/indexer_topk.hpp"

namespace ftrain {
namespace dsa {

using Fp32IndexerTopKLaunch = bool (*)(hipStream_t stream, const float* input_values, const int* seq_lens,
                                       int* out_indices, float* out_values, int num_rows, int num_columns, int top_k,
                                       int batch_size, int next_n, bool order_values, void* workspace,
                                       std::uint64_t workspace_bytes, bool deterministic);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<class Implementation, int SORT_SIZE, int CAPACITY, bool ORDER>
bool launchFp32IndexerTopK(hipStream_t stream, const float* input_values, const int* seq_lens, int* out_indices,
                           float* out_values, int num_rows, int num_columns, int top_k, int batch_size, int next_n,
                           bool order_values, void* workspace, std::uint64_t workspace_bytes, bool deterministic);

void launchOrderedIndexerTopKBshd(hipStream_t stream, const float* input, const int* seq_lens, int* indices,
                                  float* values, int rows, int cols, int k, int batches, int next_n);

// The IndexerTopK Primitive: the ported resource-bounded parallel top-K
// kernel, no workspace. Each fixed sort strategy has its own registered record.
template<class Implementation>
class Fp32IndexerTopKBase : public Primitive {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr int kSortSize      = 1024;
    static constexpr int kCapacity      = 8;
    static constexpr bool kBitonic      = false;
    static constexpr bool kWideRadix    = false;
    static constexpr bool kRadix1024    = false;
    static constexpr bool kStreaming    = false;
    static constexpr bool kOrderedUInt  = false;
    static constexpr bool kGroupedAll   = false;
    static constexpr bool kGroupedRadix = false;
    static constexpr bool kOrderedRows  = false;

    static const char* name() noexcept { return Implementation::kName; }

    static bool isApplicable(const IndexerTopKProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Fp32IndexerTopKBase(const IndexerTopKProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    Fp32IndexerTopKLaunch launch_ = nullptr;

    const float* input_values_ = nullptr;
    const int* seq_lens_       = nullptr;
    int* out_indices_          = nullptr;
    float* out_values_         = nullptr;
    int num_rows_              = 0;
    int num_columns_           = 0;
    int top_k_                 = 0;
    int num_sequences_         = 0;
    int next_n_                = 0;
    bool order_values_         = false;
    bool deterministic_        = false;
};

class Fp32IndexerTopKOrderedUInt final : public Fp32IndexerTopKBase<Fp32IndexerTopKOrderedUInt> {
  public:
    using Fp32IndexerTopKBase<Fp32IndexerTopKOrderedUInt>::Fp32IndexerTopKBase;
    static constexpr const char* kName = "IndexerTopKOrderedUInt";
    static constexpr bool kOrderedUInt = true;
};

class Fp32IndexerTopKGroupedAll final : public Fp32IndexerTopKBase<Fp32IndexerTopKGroupedAll> {
  public:
    using Fp32IndexerTopKBase<Fp32IndexerTopKGroupedAll>::Fp32IndexerTopKBase;
    static constexpr const char* kName = "IndexerTopKGroupedAll";
    static constexpr bool kGroupedAll  = true;
};

class Fp32IndexerTopKGroupedRadix final : public Fp32IndexerTopKBase<Fp32IndexerTopKGroupedRadix> {
  public:
    using Fp32IndexerTopKBase<Fp32IndexerTopKGroupedRadix>::Fp32IndexerTopKBase;
    static constexpr const char* kName  = "IndexerTopKGroupedRadix";
    static constexpr bool kGroupedRadix = true;
};

class Fp32IndexerTopK final : public Fp32IndexerTopKBase<Fp32IndexerTopK> {
  public:
    using Fp32IndexerTopKBase<Fp32IndexerTopK>::Fp32IndexerTopKBase;
    static constexpr const char* kName = "IndexerTopK";
    static constexpr bool kBitonic     = true;
};

class Fp32IndexerTopKWideRadix final : public Fp32IndexerTopKBase<Fp32IndexerTopKWideRadix> {
  public:
    using Fp32IndexerTopKBase<Fp32IndexerTopKWideRadix>::Fp32IndexerTopKBase;
    static constexpr const char* kName = "IndexerTopKWideRadix";
    static constexpr bool kWideRadix   = true;
};

class Fp32IndexerTopKStreaming final : public Fp32IndexerTopKBase<Fp32IndexerTopKStreaming> {
  public:
    using Fp32IndexerTopKBase<Fp32IndexerTopKStreaming>::Fp32IndexerTopKBase;
    static constexpr const char* kName = "IndexerTopKStreaming";
    static constexpr bool kStreaming   = true;
};

class Fp32IndexerTopKOrderedRows final : public Fp32IndexerTopKBase<Fp32IndexerTopKOrderedRows> {
  public:
    using Fp32IndexerTopKBase<Fp32IndexerTopKOrderedRows>::Fp32IndexerTopKBase;
    static constexpr const char* kName = "IndexerTopKOrderedRows";
    static constexpr bool kOrderedRows = true;
};

class Fp32IndexerTopKRadix1024 final : public Fp32IndexerTopKBase<Fp32IndexerTopKRadix1024> {
  public:
    using Fp32IndexerTopKBase<Fp32IndexerTopKRadix1024>::Fp32IndexerTopKBase;
    static constexpr const char* kName = "IndexerTopKRadix1024";
    static constexpr bool kRadix1024   = true;
};

class Fp32IndexerTopKSize4 final : public Fp32IndexerTopKBase<Fp32IndexerTopKSize4> {
  public:
    using Fp32IndexerTopKBase<Fp32IndexerTopKSize4>::Fp32IndexerTopKBase;
    static constexpr const char* kName = "IndexerTopKSize4";
    static constexpr bool kBitonic     = true;
    static constexpr int kSortSize     = 4;
};

class Fp32IndexerTopKSize8 final : public Fp32IndexerTopKBase<Fp32IndexerTopKSize8> {
  public:
    using Fp32IndexerTopKBase<Fp32IndexerTopKSize8>::Fp32IndexerTopKBase;
    static constexpr const char* kName = "IndexerTopKSize8";
    static constexpr bool kBitonic     = true;
    static constexpr int kSortSize     = 8;
};

class Fp32IndexerTopKSize16 final : public Fp32IndexerTopKBase<Fp32IndexerTopKSize16> {
  public:
    using Fp32IndexerTopKBase<Fp32IndexerTopKSize16>::Fp32IndexerTopKBase;
    static constexpr const char* kName = "IndexerTopKSize16";
    static constexpr bool kBitonic     = true;
    static constexpr int kSortSize     = 16;
};

class Fp32IndexerTopKSize32 final : public Fp32IndexerTopKBase<Fp32IndexerTopKSize32> {
  public:
    using Fp32IndexerTopKBase<Fp32IndexerTopKSize32>::Fp32IndexerTopKBase;
    static constexpr const char* kName = "IndexerTopKSize32";
    static constexpr bool kBitonic     = true;
    static constexpr int kSortSize     = 32;
};

class Fp32IndexerTopKSize64 final : public Fp32IndexerTopKBase<Fp32IndexerTopKSize64> {
  public:
    using Fp32IndexerTopKBase<Fp32IndexerTopKSize64>::Fp32IndexerTopKBase;
    static constexpr const char* kName = "IndexerTopKSize64";
    static constexpr bool kBitonic     = true;
    static constexpr int kSortSize     = 64;
};

class Fp32IndexerTopKSize128 final : public Fp32IndexerTopKBase<Fp32IndexerTopKSize128> {
  public:
    using Fp32IndexerTopKBase<Fp32IndexerTopKSize128>::Fp32IndexerTopKBase;
    static constexpr const char* kName = "IndexerTopKSize128";
    static constexpr bool kBitonic     = true;
    static constexpr int kSortSize     = 128;
};

class Fp32IndexerTopKSize256 final : public Fp32IndexerTopKBase<Fp32IndexerTopKSize256> {
  public:
    using Fp32IndexerTopKBase<Fp32IndexerTopKSize256>::Fp32IndexerTopKBase;
    static constexpr const char* kName = "IndexerTopKSize256";
    static constexpr bool kBitonic     = true;
    static constexpr int kSortSize     = 256;
};

class Fp32IndexerTopKSize512 final : public Fp32IndexerTopKBase<Fp32IndexerTopKSize512> {
  public:
    using Fp32IndexerTopKBase<Fp32IndexerTopKSize512>::Fp32IndexerTopKBase;
    static constexpr const char* kName = "IndexerTopKSize512";
    static constexpr bool kBitonic     = true;
    static constexpr int kSortSize     = 512;
};

class Fp32IndexerTopKWideRadixCapacity16 final : public Fp32IndexerTopKBase<Fp32IndexerTopKWideRadixCapacity16> {
  public:
    using Fp32IndexerTopKBase<Fp32IndexerTopKWideRadixCapacity16>::Fp32IndexerTopKBase;
    static constexpr const char* kName = "IndexerTopKWideRadixCapacity16";
    static constexpr bool kWideRadix   = true;
    static constexpr int kCapacity     = 16;
};

class Fp32IndexerTopKWideRadixCapacity32 final : public Fp32IndexerTopKBase<Fp32IndexerTopKWideRadixCapacity32> {
  public:
    using Fp32IndexerTopKBase<Fp32IndexerTopKWideRadixCapacity32>::Fp32IndexerTopKBase;
    static constexpr const char* kName = "IndexerTopKWideRadixCapacity32";
    static constexpr bool kWideRadix   = true;
    static constexpr int kCapacity     = 32;
};

class Fp32IndexerTopKWideRadixCapacity64 final : public Fp32IndexerTopKBase<Fp32IndexerTopKWideRadixCapacity64> {
  public:
    using Fp32IndexerTopKBase<Fp32IndexerTopKWideRadixCapacity64>::Fp32IndexerTopKBase;
    static constexpr const char* kName = "IndexerTopKWideRadixCapacity64";
    static constexpr bool kWideRadix   = true;
    static constexpr int kCapacity     = 64;
};

}  // namespace dsa
}  // namespace ftrain

#endif
