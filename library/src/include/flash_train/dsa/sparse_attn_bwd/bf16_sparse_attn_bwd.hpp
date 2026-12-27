// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_SPARSE_ATTN_BWD_BF16_SPARSE_ATTN_BWD_HPP_
#define FTRAIN_DSA_SPARSE_ATTN_BWD_BF16_SPARSE_ATTN_BWD_HPP_

#include <cstdint>

#include "flash_train/dsa/sparse_attn_bwd.hpp"

namespace ftrain {
namespace dsa {

// Only the private dKV accumulator uses the eight-key interleaved layout.
constexpr std::uint64_t bf16SparseAttnBwdRegisterKvCapacity(std::uint64_t keys) {
    return (keys + 7) & ~std::uint64_t{7};
}

// Workspace is shared by the ordered primitive configure and HIP launch.

// A CSA2 row has at most 640 distinct keys. Encode each one-based slot in
// ten bits and keep the fixed-size inverse table below one-third full.
constexpr int Csa2HashWords = 2048;
inline bool csa2_hash_shape(int T, int S) {
    // Bound the dense inverse at 1 GiB independently of the CP ratio.
    constexpr int64_t dense_word_limit = (1LL << 30) / sizeof(int);
    return S < (1 << 22) && (int64_t(S) > int64_t(T) * 4 || int64_t(T) * S > dense_word_limit);
}

inline bool csa2_ordered_query_fits(std::uint64_t tokens, std::uint64_t topk) {
    return topk == 640 && tokens <= 2147483647ULL / topk;
}

inline int csa2_long_slot_rows(int T, int S, int groups) { return groups == 1 && csa2_hash_shape(T, S) ? 256 : 0; }

constexpr int SparseAttnBwdLongHashWords = 8192;

struct Bf16SparseAttnBwdOrderedWorkspace {
    std::uint64_t long_accumulator, long_tile_bitmap;
    int long_chunk_rows, long_slot_rows;
    std::uint64_t stats, inverse, links, operands, sink_rows, partials, guard, activity, bitmap, bytes;
    std::uint64_t stats_snapshot;
    int groups, heads, bitmap_rows_per_group;
    bool wide_key_tiles, padded_nope, short_grouped;
};

Bf16SparseAttnBwdOrderedWorkspace getBf16SparseAttnBwdOrderedWorkspace(int tokens, int heads, int head_dim,
                                                                       int value_dim, int kv_tokens, int topk,
                                                                       bool low_memory, bool has_lengths,
                                                                       bool long_ordered = false) noexcept;
void launchBf16SparseAttnBwdOrdered(hipStream_t, const void*, const void*, const void*, const void*, const float*,
                                    const float*, const int*, const int*, void*, void*, float*, void*, int, int, int,
                                    int, int, int, float, const Bf16SparseAttnBwdOrderedWorkspace&);

bool bf16SparseAttnBwdUseCp16Wave936(bool low_memory) noexcept;

bool bf16SparseAttnBwdLaunchFits(int width, int columns, int heads, bool fused);

bool bf16SparseAttnBwdSparseAttnFusedSupported();
constexpr int kSparseAttnBwdSinkRowsPerGroup = 32;
void launchBf16SparseAttnBwdSink(hipStream_t stream, const void* out, const void* dout, const float* lse,
                                 const float* sink, float* partials, float* dsink, int tokens, int heads,
                                 int value_stride);
void bf16SparseAttnBwdZeroWorkspace(hipStream_t stream, void* memory, std::uint64_t bytes);
// Resolve concrete template symbols once while configuring the selected primitive.
// The returned function submits a fixed sequence and never selects kernels by shape.
using Bf16SparseAttnBwdLaunch = bool (*)(hipStream_t, const void*, const void*, const void*, const void*, const float*,
                                         const float*, const int*, const int*, void*, float*, float*, void*, int*,
                                         void*, int, int, int, int, int, int, float);
bool launchBf16SparseAttnBwdCsaLowMemory(hipStream_t, const void*, const void*, const void*, const void*, const float*,
                                         const float*, const int*, const int*, void*, float*, float*, void*, int*,
                                         void*, int, int, int, int, int, int, float);

template<bool LowMemory, bool Gfx938 = false>
bool launchBf16SparseAttnBwdGlmFlash(hipStream_t, const void*, const void*, const void*, const void*, const float*,
                                     const float*, const int*, const int*, void*, float*, float*, void*, int*, void*,
                                     int, int, int, int, int, int, float);
template<bool LowMemory>
bool launchBf16SparseAttnBwdGlmFlashH8(hipStream_t, const void*, const void*, const void*, const void*, const float*,
                                       const float*, const int*, const int*, void*, float*, float*, void*, int*, void*,
                                       int, int, int, int, int, int, float);
bool bf16SparseAttnBwdUseGlmTp(int tokens, int heads, int width, int value_width, int keys, int topk, bool has_lengths);

// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<class Implementation, int ND, int HEADS, int TOPK, bool COMPACT, bool RAW, bool RAW_K>
bool launchBf16SparseAttnBwd(hipStream_t stream, const void* q, const void* kv, const void* out, const void* dout,
                             const float* lse, const float* sink, const int* indices, const int* lengths, void* dq,
                             float* dkv_float, float* dsink, void* dkv, int* counters, void* packed, int T, int H,
                             int D, int V, int S, int K, float scale);

// One dtype chain of the SparseAttnBwd family: the ported fused MMAC sparse
// attention backward.
//
// The kernel accumulates dkv in FP32 and lets the last arriving blocks cast
// the accumulator into dkv once a completion counter reaches the total block
// count, so the Primitive owns three workspace regions -- the FP32
// accumulator, that counter plus its two internal dispatch counters, and the
// packed-stats scratch the large-D variant reads back. The upstream launcher
// clears its accumulator; the Primitive clears counters and the sink gradient
// on the stream before launch.
template<class Implementation>
class Bf16SparseAttnBwdBase : public Primitive {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr bool kOrdered         = false;
    static constexpr bool kLongOrdered     = false;
    static constexpr bool kFused           = false;
    static constexpr bool kPacked          = false;
    static constexpr bool kCached          = false;
    static constexpr bool kCachedLowMemory = false;
    static constexpr bool kRegisterFused   = false;
    static constexpr bool kSplit           = false;
    static constexpr bool kNoPrefetch      = false;
    static constexpr bool kLocalFusion     = false;
    static constexpr bool kKeyPacked       = false;
    static constexpr bool kGrouped         = false;
    static constexpr bool kCompact         = false;
    static constexpr bool kGlmPair         = false;
    static constexpr bool kGlmLocal        = false;
    static constexpr bool kPadded          = false;
    static constexpr bool kCompactValues   = false;
    static constexpr bool kGlobalIndices   = false;

    static const char* name() noexcept { return Implementation::kName; }

    static bool isApplicable(const SparseAttnBwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Bf16SparseAttnBwdBase(const SparseAttnBwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    Bf16SparseAttnBwdLaunch launch_ = nullptr;

    const void* q_                 = nullptr;
    const void* kv_                = nullptr;
    const void* out_               = nullptr;
    const void* dout_              = nullptr;
    const float* lse_              = nullptr;
    const float* attn_sink_        = nullptr;
    const int* topk_indices_       = nullptr;
    const int* topk_length_        = nullptr;
    void* dq_                      = nullptr;
    void* dkv_                     = nullptr;
    float* dsink_                  = nullptr;
    int tokens_                    = 0;
    int heads_                     = 0;
    int head_dim_                  = 0;
    int backward_width_            = 0;
    int kv_tokens_                 = 0;
    int selection_width_           = 0;
    float softmax_scale_           = 0.0F;
    std::uint64_t workspace_bytes_ = 0;
    Bf16SparseAttnBwdOrderedWorkspace ordered_workspace_{};
    std::uint64_t dkv_float_offset_    = 0;
    std::uint64_t done_count_offset_   = 0;
    std::uint64_t packed_stats_offset_ = 0;
    bool grouped_sink_                 = false;
};

class Bf16SparseAttnBwd final : public Bf16SparseAttnBwdBase<Bf16SparseAttnBwd> {
  public:
    using Bf16SparseAttnBwdBase<Bf16SparseAttnBwd>::Bf16SparseAttnBwdBase;
    static constexpr const char* kName = "Bf16SparseAttnBwd";
    static constexpr bool kFused       = true;
};

class Bf16SparseAttnBwdPacked final : public Bf16SparseAttnBwdBase<Bf16SparseAttnBwdPacked> {
  public:
    using Bf16SparseAttnBwdBase<Bf16SparseAttnBwdPacked>::Bf16SparseAttnBwdBase;
    static constexpr const char* kName = "Bf16SparseAttnBwdPacked";
    static constexpr bool kPacked      = true;
};

class Bf16SparseAttnBwdCached final : public Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCached> {
  public:
    using Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCached>::Bf16SparseAttnBwdBase;
    static constexpr const char* kName = "Bf16SparseAttnBwdCached";
    static constexpr bool kCached      = true;
};

class Bf16SparseAttnBwdCachedLowMemory final : public Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedLowMemory> {
  public:
    using Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedLowMemory>::Bf16SparseAttnBwdBase;
    static constexpr const char* kName     = "Bf16SparseAttnBwdCachedLowMemory";
    static constexpr bool kCachedLowMemory = true;
    static constexpr bool kPadded          = true;
    static constexpr bool kCompactValues   = true;
};

class Bf16SparseAttnBwdRegisterFused final : public Bf16SparseAttnBwdBase<Bf16SparseAttnBwdRegisterFused> {
  public:
    using Bf16SparseAttnBwdBase<Bf16SparseAttnBwdRegisterFused>::Bf16SparseAttnBwdBase;
    static constexpr const char* kName   = "Bf16SparseAttnBwdRegisterFused";
    static constexpr bool kRegisterFused = true;
};

// Each named record fixes one execution schedule; shape eligibility belongs to isApplicable.
class Bf16SparseAttnBwdPackedSplit final : public Bf16SparseAttnBwdBase<Bf16SparseAttnBwdPackedSplit> {
  public:
    using Bf16SparseAttnBwdBase<Bf16SparseAttnBwdPackedSplit>::Bf16SparseAttnBwdBase;
    static constexpr const char* kName = "Bf16SparseAttnBwdPackedSplit";
    static constexpr bool kPacked      = true;
    static constexpr bool kSplit       = true;
};

class Bf16SparseAttnBwdCachedNoPrefetch final : public Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedNoPrefetch> {
  public:
    using Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedNoPrefetch>::Bf16SparseAttnBwdBase;
    static constexpr const char* kName = "Bf16SparseAttnBwdCachedNoPrefetch";
    static constexpr bool kCached      = true;
    static constexpr bool kNoPrefetch  = true;
};

class Bf16SparseAttnBwdCachedLocal final : public Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedLocal> {
  public:
    using Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedLocal>::Bf16SparseAttnBwdBase;
    static constexpr const char* kName = "Bf16SparseAttnBwdCachedLocal";
    static constexpr bool kCached      = true;
    static constexpr bool kLocalFusion = true;
};

class Bf16SparseAttnBwdCachedLocalAligned final : public Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedLocalAligned> {
  public:
    using Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedLocalAligned>::Bf16SparseAttnBwdBase;
    static constexpr const char* kName = "Bf16SparseAttnBwdCachedLocalAligned";
    static constexpr bool kCached      = true;
    static constexpr bool kLocalFusion = true;
    static constexpr bool kKeyPacked   = true;
};

class Bf16SparseAttnBwdCachedGrouped final : public Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedGrouped> {
  public:
    using Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedGrouped>::Bf16SparseAttnBwdBase;
    static constexpr const char* kName = "Bf16SparseAttnBwdCachedGrouped";
    static constexpr bool kCached      = true;
    static constexpr bool kLocalFusion = true;
    static constexpr bool kKeyPacked   = true;
    static constexpr bool kGrouped     = true;
};

class Bf16SparseAttnBwdCachedCompact final : public Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedCompact> {
  public:
    using Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedCompact>::Bf16SparseAttnBwdBase;
    static constexpr const char* kName = "Bf16SparseAttnBwdCachedCompact";
    static constexpr bool kCached      = true;
    static constexpr bool kCompact     = true;
};

class Bf16SparseAttnBwdCachedGlmPair final : public Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedGlmPair> {
  public:
    using Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedGlmPair>::Bf16SparseAttnBwdBase;
    static constexpr const char* kName   = "Bf16SparseAttnBwdCachedGlmPair";
    static constexpr bool kCached        = true;
    static constexpr bool kGlmPair       = true;
    static constexpr bool kCompactValues = true;
};

class Bf16SparseAttnBwdCachedGlmLocal final : public Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedGlmLocal> {
  public:
    using Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedGlmLocal>::Bf16SparseAttnBwdBase;
    static constexpr const char* kName   = "Bf16SparseAttnBwdCachedGlmLocal";
    static constexpr bool kCached        = true;
    static constexpr bool kGlmLocal      = true;
    static constexpr bool kCompactValues = true;
};

class Bf16SparseAttnBwdOrdered final : public Bf16SparseAttnBwdBase<Bf16SparseAttnBwdOrdered> {
  public:
    using Bf16SparseAttnBwdBase<Bf16SparseAttnBwdOrdered>::Bf16SparseAttnBwdBase;
    static constexpr const char* kName = "Bf16SparseAttnBwdOrdered";
    static constexpr bool kOrdered     = true;
};

class Bf16SparseAttnBwdLongOrdered final : public Bf16SparseAttnBwdBase<Bf16SparseAttnBwdLongOrdered> {
  public:
    using Bf16SparseAttnBwdBase<Bf16SparseAttnBwdLongOrdered>::Bf16SparseAttnBwdBase;
    static constexpr const char* kName = "Bf16SparseAttnBwdLongOrdered";
    static constexpr bool kOrdered     = true;
    static constexpr bool kLongOrdered = true;
};

class Bf16SparseAttnBwdCachedPadded final : public Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedPadded> {
  public:
    using Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedPadded>::Bf16SparseAttnBwdBase;
    static constexpr const char* kName   = "Bf16SparseAttnBwdCachedPadded";
    static constexpr bool kCached        = true;
    static constexpr bool kPadded        = true;
    static constexpr bool kCompactValues = true;
};

class Bf16SparseAttnBwdCachedGlobalIndices final : public Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedGlobalIndices> {
  public:
    using Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedGlobalIndices>::Bf16SparseAttnBwdBase;
    static constexpr const char* kName   = "Bf16SparseAttnBwdCachedGlobalIndices";
    static constexpr bool kCached        = true;
    static constexpr bool kGlobalIndices = true;
};

class Bf16SparseAttnBwdCachedNoPrefetchGlobalIndices final
    : public Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedNoPrefetchGlobalIndices> {
  public:
    using Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedNoPrefetchGlobalIndices>::Bf16SparseAttnBwdBase;
    static constexpr const char* kName   = "Bf16SparseAttnBwdCachedNoPrefetchGlobalIndices";
    static constexpr bool kCached        = true;
    static constexpr bool kNoPrefetch    = true;
    static constexpr bool kGlobalIndices = true;
};

class Bf16SparseAttnBwdCachedGlm final : public Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedGlm> {
  public:
    using Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedGlm>::Bf16SparseAttnBwdBase;
    static constexpr const char* kName   = "Bf16SparseAttnBwdCachedGlm";
    static constexpr bool kCached        = true;
    static constexpr bool kCompactValues = true;
};

class Bf16SparseAttnBwdCachedGlmGlobalIndices final
    : public Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedGlmGlobalIndices> {
  public:
    using Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedGlmGlobalIndices>::Bf16SparseAttnBwdBase;
    static constexpr const char* kName   = "Bf16SparseAttnBwdCachedGlmGlobalIndices";
    static constexpr bool kCached        = true;
    static constexpr bool kCompactValues = true;
    static constexpr bool kGlobalIndices = true;
};

}  // namespace dsa
}  // namespace ftrain

#endif
