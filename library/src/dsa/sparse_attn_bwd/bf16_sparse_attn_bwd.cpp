// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <type_traits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/mmac_device.hpp"
#include "flash_train/dsa/sparse_attn_bwd/bf16_sparse_attn_bwd.hpp"

// Device capability and shape applicability belong to host-side configuration.
namespace ftrain {
namespace dsa {
namespace {
static inline std::size_t dsa_shared_memory_limit() { return ftrain::currentDevice().shared_memory; }

static inline bool dsa_shared_memory_fits(size_t bytes) { return bytes <= dsa_shared_memory_limit(); }

static inline bool sparse_mmac_supported() { return supportsArchitecture(ftrain::currentDevice().arch); }

static inline bool sparse_attn_fused_supported() { return sparse_mmac_supported(); }
}  // namespace

bool bf16SparseAttnBwdLaunchFits(int width, int columns, int heads, bool fused) {
    if (width != 512 && width != 576) return false;
    if (fused) {
        return dsa_shared_memory_fits(16ULL * (width + 8) * 2 + 2 * 4 * 256 * 2 +
                                      static_cast<std::size_t>(columns) * 4);
    }
    // Packed stats and gradients reuse fixed tiles. Cached indices are
    // staged only up to 8192; larger selections stream from global memory.
    const std::size_t stats =
        16ULL * (width + 24) * 2 +
        ((width == 512 && (columns == 128 || columns == 160 || columns == 512 || columns == 1024)) ? columns * 4 : 0);
    const std::size_t gradient = 5 * 2 * 16 * 66 * 2;
    const std::size_t cached =
        (heads == 16 || heads == 32 || heads == 64 || heads == 128)
            ? 2ULL * 16 * (heads + ((heads == 128 || (heads == 64 && width == 576)) ? 4 : 2)) * 2 +
                  (columns <= 8192 ? columns * 4 : 0)
            : 0;
    return dsa_shared_memory_fits(stats) && dsa_shared_memory_fits(gradient) && dsa_shared_memory_fits(cached);
}

bool bf16SparseAttnBwdSparseAttnFusedSupported() { return sparse_attn_fused_supported(); }

namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation, int ND, int HEADS, int TOPK, bool COMPACT>
Bf16SparseAttnBwdLaunch bindBwdAccess(int heads, int keys, int selection) {
    if constexpr (Implementation::kFused || Implementation::kPacked || Implementation::kRegisterFused ||
                  Implementation::kPadded || Implementation::kGlmPair) {
        return &launchBf16SparseAttnBwd<Implementation, ND, HEADS, TOPK, COMPACT, true, true>;
    } else {
        const bool raw   = TOPK > 0 || static_cast<std::uint64_t>(selection) * heads * 4 <= 0x80000000ULL;
        const bool raw_k = static_cast<std::uint64_t>(keys) * ND * 16 * sizeof(std::uint16_t) <= 0x80000000ULL;
        if (raw) {
            if (raw_k) return &launchBf16SparseAttnBwd<Implementation, ND, HEADS, TOPK, COMPACT, true, true>;
            return &launchBf16SparseAttnBwd<Implementation, ND, HEADS, TOPK, COMPACT, true, false>;
        }
        if (raw_k) return &launchBf16SparseAttnBwd<Implementation, ND, HEADS, TOPK, COMPACT, false, true>;
        return &launchBf16SparseAttnBwd<Implementation, ND, HEADS, TOPK, COMPACT, false, false>;
    }
}

template<class Implementation, int ND, int HEADS, bool COMPACT = false>
Bf16SparseAttnBwdLaunch bindBwdColumns(int heads, int keys, int selection) {
    if constexpr (Implementation::kPadded) {
        if (selection == 2051) return bindBwdAccess<Implementation, ND, HEADS, 2051, COMPACT>(heads, keys, selection);
        return bindBwdAccess<Implementation, ND, HEADS, 2048, COMPACT>(heads, keys, selection);
    } else if constexpr (Implementation::kGlmPair) {
        return bindBwdAccess<Implementation, ND, HEADS, 2048, COMPACT>(heads, keys, selection);
    } else if constexpr (Implementation::kCompact || Implementation::kGrouped) {
        return bindBwdAccess<Implementation, ND, HEADS, 1152, COMPACT>(heads, keys, selection);
    } else if constexpr (Implementation::kCompactValues) {
        return bindBwdAccess<Implementation, ND, HEADS, 0, COMPACT>(heads, keys, selection);
    } else {
        switch (selection) {
#define BWD_COLUMN(K) \
    case K: return bindBwdAccess<Implementation, ND, HEADS, K, COMPACT>(heads, keys, selection)
            BWD_COLUMN(64);
            BWD_COLUMN(128);
            BWD_COLUMN(160);
            BWD_COLUMN(256);
            BWD_COLUMN(512);
            BWD_COLUMN(1024);
            BWD_COLUMN(1152);
            BWD_COLUMN(2048);
#undef BWD_COLUMN
            default: return bindBwdAccess<Implementation, ND, HEADS, 0, COMPACT>(heads, keys, selection);
        }
    }
}

template<class Implementation, int ND>
Bf16SparseAttnBwdLaunch bindBwdHeads(int heads, int keys, int selection) {
    if constexpr (Implementation::kPadded || Implementation::kGlmLocal || Implementation::kLocalFusion ||
                  Implementation::kCompact) {
        return bindBwdColumns<Implementation, ND, 64>(heads, keys, selection);
    } else if constexpr (Implementation::kGlmPair) {
        return bindBwdColumns<Implementation, ND, 32>(heads, keys, selection);
    } else if constexpr (Implementation::kCompactValues) {
        switch (heads) {
#define BWD_HEAD(H) \
    case H: return bindBwdColumns<Implementation, ND, H>(heads, keys, selection)
            BWD_HEAD(8);
            BWD_HEAD(16);
            BWD_HEAD(32);
            BWD_HEAD(64);
            BWD_HEAD(128);
#undef BWD_HEAD
        }
    } else if constexpr (Implementation::kCached || Implementation::kRegisterFused || Implementation::kSplit) {
        if (heads == 64) return bindBwdColumns<Implementation, ND, 64>(heads, keys, selection);
        if (heads == 128) return bindBwdColumns<Implementation, ND, 128>(heads, keys, selection);
        return bindBwdColumns<Implementation, ND, 0>(heads, keys, selection);
    } else {
        return bindBwdColumns<Implementation, ND, 0>(heads, keys, selection);
    }
    FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured backward has no head specialization");
}

template<class Implementation>
Bf16SparseAttnBwdLaunch bindBf16SparseAttnBwd(int heads, int width, int value_width, int keys, int selection) {
    if constexpr (Implementation::kFused) {
        if (value_width != width) return bindBwdColumns<Implementation, 36, 0, true>(heads, keys, selection);
        if (width == 576) return bindBwdHeads<Implementation, 36>(heads, keys, selection);
        return bindBwdHeads<Implementation, 32>(heads, keys, selection);
    } else if constexpr (Implementation::kCompactValues) {
        return bindBwdHeads<Implementation, 36>(heads, keys, selection);
    } else if constexpr (Implementation::kPacked) {
        if (width == 576) return bindBwdHeads<Implementation, 36>(heads, keys, selection);
        return bindBwdHeads<Implementation, 32>(heads, keys, selection);
    } else {
        return bindBwdHeads<Implementation, 32>(heads, keys, selection);
    }
}

bool supportsGlmTpBatched(const SparseAttnBwdProblem& problem, const ftrain::Device& device) {
    const auto tokens = problem.getTokens();
    const auto heads  = problem.getHeads();
    return problem.usesCachedBackward() && problem.usesLowMemoryWorkspace() && (tokens == 4096 || tokens == 4097) &&
           problem.getHeadDim() == 576 && problem.getValueDim() == 512 && problem.getKvTokens() == 4096 &&
           problem.getSelectionWidth() == 2048 && problem.getTopkLengthMemory() != nullptr &&
           ((heads == 8 && (device.arch == "gfx938")) ||
            ((heads == 16 || heads == 32) && (device.arch == "gfx936" || device.arch == "gfx938")));
}

bool supportsShape(const SparseAttnBwdProblem& problem) noexcept {
    return problem.getValueDim() == problem.getHeadDim() || problem.getValueDim() == 512;
}

constexpr std::uint64_t kMaxHeadDim      = 576;
constexpr std::uint64_t kCompactValueDim = 512;
// Completion, locality rejection, valid-key count, and padded-head rejection.
constexpr std::uint64_t kCounterCount = 4;

}  // namespace

bool bf16SparseAttnBwdUseGlmTp(int tokens, int heads, int width, int value_width, int keys, int topk,
                               bool has_lengths) {
    if (!has_lengths || (tokens != 4096 && tokens != 4097) || (heads != 8 && heads != 16 && heads != 32) ||
        width != 576 || value_width != 512 || keys != 4096 || topk != 2048)
        return false;
    return (ftrain::currentDevice().arch == "gfx938") || (heads >= 16 && (ftrain::currentDevice().arch == "gfx936"));
}

Bf16SparseAttnBwdOrderedWorkspace getBf16SparseAttnBwdOrderedWorkspace(int tokens, int heads, int head_dim,
                                                                       int value_dim, int kv_tokens, int topk,
                                                                       bool low_memory, bool has_lengths,
                                                                       bool long_ordered) noexcept {
    Bf16SparseAttnBwdOrderedWorkspace plan{};
    plan.heads     = heads <= 16 ? 16 : heads <= 32 ? 32 : heads <= 64 ? 64 : 128;
    const auto add = [&](std::uint64_t bytes) {
        const auto offset = (plan.bytes + 255) & ~std::uint64_t{255};
        plan.bytes        = offset + bytes;
        return offset;
    };
    if (long_ordered) {
        const std::uint64_t rows  = std::min(tokens, low_memory ? 512 : 2048);
        const std::uint64_t slots = low_memory ? 64 : 256;
        const std::uint64_t tiles = (kv_tokens + 95) / 96;
        plan.long_chunk_rows      = static_cast<int>(rows);
        plan.long_slot_rows       = static_cast<int>(slots);
        plan.stats                = add(rows * topk * heads * sizeof(std::uint32_t));
        plan.operands             = add(rows * heads * head_dim * sizeof(std::uint32_t));
        plan.inverse              = add(rows * SparseAttnBwdLongHashWords * sizeof(int));
        plan.links                = add(rows * topk * sizeof(int));
        plan.bitmap               = add(std::uint64_t(kv_tokens) * (slots / 32) * sizeof(unsigned));
        plan.long_tile_bitmap     = add(tiles * ((rows + 31) / 32) * sizeof(unsigned));
        plan.activity             = add(tiles * ((rows + 127) / 128) * sizeof(int));
        plan.guard                = add(2 * sizeof(int));
        plan.partials             = add(slots * topk * head_dim * sizeof(float));
        plan.long_accumulator     = add(std::uint64_t(kv_tokens) * head_dim * sizeof(float));
        plan.sink_rows            = add(std::uint64_t(tokens) * heads * sizeof(float));
        return plan;
    }
    const std::uint64_t row_bytes = std::uint64_t(kv_tokens) * head_dim * sizeof(float);
    const bool wide_k1024  = !low_memory && head_dim == 512 && tokens == 4096 && kv_tokens == 4096 && topk == 1024;
    const bool wide_shape  = value_dim == 512 && heads == 64 && tokens >= 1024;
    const bool glm_wide    = topk == 2048 || topk == 2051;
    int group_rows         = 64;
    const bool short_heads = heads == 8 || heads == 16 || heads == 32;
    const bool glm_tp      = (topk == 2051 || (topk == 2048 && has_lengths)) && short_heads && head_dim == 512 &&
                        tokens <= 8193 && kv_tokens <= 8192;
    const bool deepseek_v4 = heads == 64 && head_dim == 512 && tokens == 4096 &&
                             ((kv_tokens == 5120 && topk == 1152) || (kv_tokens == 4096 && topk == 128) ||
                              (kv_tokens == 4128 && topk == 160));
    const bool csa2         = heads == 64 && head_dim == 512 && tokens >= 2048 && csa2_ordered_query_fits(tokens, topk);
    const bool short_window = heads == 64 && head_dim == 512 && tokens >= 4096 &&
                              tokens <= std::numeric_limits<int>::max() / (64 * 512) && kv_tokens >= tokens - 128 &&
                              kv_tokens <= tokens + 256 && (topk == 128 || topk == 160);
    const bool glm_wide_938 = wide_shape && (wide_k1024 || glm_wide) && head_dim == 512;
    bool gfx938             = false;
    if (!low_memory && value_dim == 512 &&
        ((tokens >= 4096 && (glm_wide_938 || glm_tp || deepseek_v4)) || csa2 || short_window)) {
        gfx938 = ftrain::currentDevice().arch == "gfx938";
    }
    if (gfx938 && glm_wide_938) group_rows = wide_k1024 ? 128 : 96;
    const bool glm52_tp = (!low_memory || heads == 8) &&
                          bf16SparseAttnBwdUseGlmTp(tokens, heads, head_dim, value_dim, kv_tokens, topk, has_lengths);
    const bool short_stats = !low_memory && glm_tp && value_dim == 512 && topk == 2051 && tokens >= 4096 &&
                             (heads == 16 || heads == 32) &&
                             (ftrain::currentDevice().arch == "gfx936" || ftrain::currentDevice().arch == "gfx938");
    // Use the native 64-key owner for low-memory GLM Flash TP without
    // adding the full-workload operand snapshot.
    const bool bounded_glm_flash =
        low_memory && has_lengths && value_dim == 512 && head_dim == 512 && (heads == 16 || heads == 32) &&
        topk == 2051 && (tokens == 4096 || tokens == 8192) && tokens == kv_tokens &&
        (ftrain::currentDevice().arch == "gfx936" || ftrain::currentDevice().arch == "gfx938");
    const bool c4_portable = !low_memory && has_lengths && value_dim == 512 && heads == 64 && head_dim == 512 &&
                             tokens == 4096 && kv_tokens == 5120 && topk == 1152 &&
                             (ftrain::currentDevice().arch == "gfx936" || ftrain::currentDevice().arch == "gfx938");
    const bool short_bitmap = !low_memory && value_dim == 512 && head_dim == 512 && heads == 64 && topk == 128 &&
                              tokens == 8193 && kv_tokens == 8321 && !gfx938 &&
                              (ftrain::currentDevice().arch == "gfx936" || ftrain::currentDevice().arch == "gfx938");
    // A short ordered owner covers 128 queries, with one activity entry
    // and one coarse bitmap per key tile. Match the source grouping when the
    // partials fit the existing short-path workspace budget.
    constexpr std::uint64_t short_partial_budget = 1536ULL << 20;
    const auto short_groups                      = (std::uint64_t(tokens) + 127) / 128;
    const bool long_window_inverse               = topk == 128 && tokens >= 8192 && kv_tokens - tokens <= 128;
    const bool short_grouped = heads == 64 && head_dim == 512 && value_dim == 512 && (topk == 128 || topk == 160) &&
                               tokens > 0 && kv_tokens > 0 && !long_window_inverse &&
                               short_groups <= short_partial_budget / row_bytes &&
                               (ftrain::currentDevice().arch == "gfx936" || ftrain::currentDevice().arch == "gfx938");
    const bool native_dkv = glm52_tp || short_stats || bounded_glm_flash || c4_portable || short_bitmap ||
                            short_grouped || (gfx938 && (glm_tp || deepseek_v4 || csa2 || short_window));
    plan.wide_key_tiles = native_dkv || (wide_shape && (glm_wide || (wide_k1024 && gfx938)));
    if (native_dkv && short_heads) group_rows = 32;
    if (short_grouped) {
        plan.short_grouped = true;
        group_rows         = 128;
        if (low_memory) {
            constexpr std::uint64_t partial_budget = 256ULL << 20;
            const auto max_groups                  = std::max<std::uint64_t>(1, partial_budget / row_bytes);
            const auto min_rows                    = (tokens + max_groups - 1) / max_groups;
            group_rows = static_cast<int>(std::max<std::uint64_t>(128, (min_rows + 31) & ~31ULL));
        }
        plan.bitmap_rows_per_group = group_rows;
    } else if ((gfx938 && (csa2 || short_window)) || short_bitmap) {
        const auto allowed_groups  = std::max<std::uint64_t>(1, short_partial_budget / row_bytes);
        const auto min_rows        = (tokens + allowed_groups - 1) / allowed_groups;
        group_rows                 = static_cast<int>(std::max<std::uint64_t>(128, (min_rows + 31) & ~31ULL));
        plan.bitmap_rows_per_group = group_rows;
    }
    const auto query_groups       = (std::uint64_t(tokens) + group_rows - 1) / group_rows;
    const auto budget             = (low_memory && plan.wide_key_tiles && !bounded_glm_flash ? 64ULL : 256ULL) << 20;
    const auto group_budget       = std::max<std::uint64_t>(1, budget / row_bytes);
    const auto native_group_limit = (2ULL << 30) / row_bytes;
    plan.groups =
        static_cast<int>((short_grouped || (plan.wide_key_tiles && !low_memory && query_groups <= native_group_limit))
                             ? query_groups
                             : std::min((std::uint64_t(tokens) + 31) / 32, group_budget));
    const std::uint64_t edges = std::uint64_t(tokens) * topk;
    const auto stats_bytes    = edges * heads * sizeof(std::uint32_t);
    plan.stats                = add(stats_bytes);
    const int inverse_width   = gfx938 && csa2 && csa2_hash_shape(tokens, kv_tokens) ? Csa2HashWords : kv_tokens;
    plan.inverse              = add(std::uint64_t(tokens) * inverse_width * sizeof(int));
    // The fused GLM producer computes the packed operand address from the
    // stats and inverse extents, including the alignment before operands.
    plan.operands  = add(std::uint64_t(tokens) * head_dim * plan.heads * sizeof(std::uint32_t));
    plan.links     = add(edges * sizeof(int));
    plan.sink_rows = add(std::uint64_t(tokens) * heads * sizeof(float));
    const int extra_slot_rows =
        plan.bitmap_rows_per_group > 0 && csa2 ? csa2_long_slot_rows(tokens, kv_tokens, plan.groups) : 0;
    const std::uint64_t slot_row_bytes =
        (std::uint64_t(topk) * head_dim + (std::uint64_t(kv_tokens) + 31) / 32) * sizeof(float);
    plan.partials = add(plan.groups * row_bytes + extra_slot_rows * slot_row_bytes);
    if (plan.wide_key_tiles) {
        plan.padded_nope = !low_memory && glm_wide && glm_wide_938 && tokens >= 4096 && kv_tokens <= 8192 &&
                           (ftrain::currentDevice().arch == "gfx936" || ftrain::currentDevice().arch == "gfx938");
        plan.guard     = add((plan.padded_nope ? 3 : 2) * sizeof(int));
        const int keys = plan.bitmap_rows_per_group > 0 && topk == 128 ? 128 : short_heads || topk == 1024 ? 64 : 96;
        plan.activity  = add(std::uint64_t(plan.groups) * ((std::uint64_t(kv_tokens) + keys - 1) / keys) * sizeof(int));
        if (plan.bitmap_rows_per_group > 0) {
            plan.bitmap = add(((std::uint64_t(kv_tokens) + keys - 1) / keys) * ((std::uint64_t(tokens) + 31) / 32) *
                              sizeof(unsigned));
        }
    } else if (!low_memory && has_lengths && value_dim == 512 && head_dim == 512 && heads == 32 && topk == 2051 &&
               tokens == 8193 && kv_tokens == tokens &&
               (ftrain::currentDevice().arch == "gfx936" || ftrain::currentDevice().arch == "gfx938")) {
        const auto stats_end      = plan.stats + stats_bytes;
        const auto activity_bytes = std::uint64_t(plan.groups) * ((kv_tokens + 63) / 64) * sizeof(int);
        if (stats_end + 2 * sizeof(int) <= plan.inverse && activity_bytes <= edges * sizeof(int)) {
            // Take the guard from alignment padding, keeping the established group count and capacity.
            plan.guard = stats_end;
            // After inverse construction the native owner and reduction use activity only
            // when the guard is clear. The guarded fallback is the sole reader of links.
            plan.activity       = plan.links;
            plan.wide_key_tiles = true;
        }
    }
    const bool short_h32 =
        tokens == 4096 && heads == 32 && ((topk == 128 && kv_tokens == 4096) || (topk == 160 && kv_tokens == 4128));
    const bool csa_h32 =
        tokens == 4096 && heads == 32 && topk == 640 && (kv_tokens == 5120 || kv_tokens == 6144 || kv_tokens == 8192);
    const bool cp16_wave = tokens == 4096 && kv_tokens == 36992 && bf16SparseAttnBwdUseCp16Wave936(low_memory);
    const bool csa_h64   = heads == 64 && topk == 640 &&
                         (cp16_wave || (tokens == 4096 && (kv_tokens == 5120 || kv_tokens == 6144)) ||
                          (tokens == 4097 && kv_tokens == 5121) || (tokens == 8193 && kv_tokens == 10241));
    if (!plan.wide_key_tiles && head_dim == 512 && value_dim == 512 &&
        ((short_h32 && (ftrain::currentDevice().arch == "gfx936" || ftrain::currentDevice().arch == "gfx938")) ||
         ((csa_h32 || csa_h64) && (ftrain::currentDevice().arch == "gfx936")))) {
        plan.bitmap =
            add(((std::uint64_t(kv_tokens) + 31) / 32) * ((std::uint64_t(tokens) + 31) / 32) * sizeof(unsigned));
    }
    const bool wide_snapshot = !low_memory && glm_wide_938 && glm_wide && tokens >= 4096 && tokens <= 8193 &&
                               kv_tokens <= 8192 && !gfx938 &&
                               (ftrain::currentDevice().arch == "gfx936" || ftrain::currentDevice().arch == "gfx938");
    const bool glm_rope_snapshot =
        glm52_tp && heads >= 16 &&
        ((ftrain::currentDevice().arch == "gfx936") || (heads == 32 && (ftrain::currentDevice().arch == "gfx938")));
    if (short_stats || wide_snapshot || short_bitmap || (c4_portable && !gfx938) || glm_rope_snapshot) {
        const auto query_elements = std::uint64_t(tokens) * heads;
        const auto kv_elements    = std::uint64_t(kv_tokens) * head_dim;
        const auto stats_bytes = (query_elements * (head_dim + 2 * value_dim) + kv_elements) * sizeof(std::uint16_t) +
                                 query_elements * sizeof(float);
        plan.stats_snapshot = add(stats_bytes);
    }
    return plan;
}

template<class Implementation>
bool Bf16SparseAttnBwdBase<Implementation>::isApplicable(const SparseAttnBwdProblem& problem) {
    if ((problem.usesOrderedBackward() && !Implementation::kOrdered) ||
        (Implementation::kOrdered && !Implementation::kLongOrdered && !problem.usesOrderedBackward() &&
         !problem.prefersGlmOrderedBackward())) {
        return false;
    }
    // These kernels stage/cast vectors; element alignment alone is insufficient.
    if (((reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getKvMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getOutMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getDoutMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getDqMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getDkvMemory())) &
         15) != 0) {
        return false;
    }

    if ((Implementation::kRegisterFused) && !supportsArchitecture(problem.getDevice().arch)) { return false; }

    const auto T      = problem.getTokens();
    const auto H      = problem.getHeads();
    const auto D      = problem.getHeadDim();
    const auto V      = problem.getValueDim();
    const auto S      = problem.getKvTokens();
    const auto K      = problem.getSelectionWidth();
    const bool split  = D == 512 && (K >= 256 || (T >= 256 && K >= 128 && (H == 64 || H == 128)));
    const bool cached = problem.usesCachedBackward() &&
                        (Implementation::kCompactValues
                             ? D == 576 && V == 512 && K >= 128 && (H == 8 || H == 16 || H == 32 || H == 64 || H == 128)
                             : split && (H == 64 || H == 128));
    const bool local = D == 512 && H == 64 && T >= 2048 && S >= K && K <= 8192 && T * K <= 2147483647ULL &&
                       (K == 128 || K == 160 || K >= 1024);
    const bool grouped  = T == 4096 && H == 64 && D == 512 && S == 5120 && K == 1152;
    const bool glm_pair = D == 576 && V == 512 && H == 32 && (T == 4096 || T == 4097) && S == 4096 && K == 2048;
    const bool padded =
        D == 576 && V == 512 && H == 64 && (T == 4096 || T == 4097) && S == 4096 && (K == 2048 || K == 2051);
    const bool glm_local =
        D == 576 && V == 512 && H == 64 && T >= 2048 && K >= 1024 && K <= 8192 && S >= K && T * K <= 2147483647ULL;
    const bool glm_flash_tp = std::is_same_v<Implementation, Bf16SparseAttnBwdCached> &&
                              sparseAttnBwdCachedGlmFlashTp(problem, problem.getDevice());
    const bool glm_flash_h8 =
        std::is_same_v<Implementation, Bf16SparseAttnBwdCached> && problem.usesCachedBackward() &&
        sparseAttnBwdGlmFlashH8Shape(
            T, H, D, V, S, K, problem.getTopkLengthMemory() != nullptr, problem.usesLowMemoryWorkspace()) &&
        (problem.getDevice().arch == "gfx938");
    bool supported = false;
    if constexpr (Implementation::kLongOrdered) {
        supported = sparseAttnBwdLongOrderedShape(T, H, D, V, S, K) &&
                    (problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938");
    } else if constexpr (Implementation::kOrdered) {
        supported = (D == 512 || D == 576) && (V == D || V == 512) && H <= 128 && S > 0 && K > 0 &&
                    S * D * sizeof(std::uint16_t) <= 0x80000000ULL && K * H * sizeof(std::uint32_t) <= 0x80000000ULL &&
                    supportsArchitecture(problem.getDevice().arch);
    } else if constexpr (Implementation::kFused) {
        supported = true;
    } else if constexpr (Implementation::kRegisterFused) {
        supported = D == 512 && (H == 64 || H == 128) && T >= 256 && S > 0 && (K == 128 || K == 160);
    } else if constexpr (Implementation::kPacked) {
        supported = (D == 512 || D == 576) && V == D && (!Implementation::kSplit || split);
    } else if constexpr (Implementation::kCached || Implementation::kCachedLowMemory) {
        supported = (cached || glm_flash_tp || glm_flash_h8) && (Implementation::kGlobalIndices || K <= 8192);
        if constexpr (Implementation::kCachedLowMemory) {
            supported = (supported && padded) || supportsGlmTpBatched(problem, problem.getDevice());
        } else if constexpr (Implementation::kPadded) {
            supported = supported && padded;
        }
        if constexpr (Implementation::kGlmPair) supported = supported && glm_pair;
        if constexpr (Implementation::kGlmLocal) supported = supported && glm_local;
        if constexpr (Implementation::kCompact) supported = supported && grouped && problem.getTopkLengthMemory();
        if constexpr (Implementation::kLocalFusion) {
            supported = supported && local && (Implementation::kKeyPacked ? S % 8 == 0 : S % 8 != 0);
        }
        if constexpr (Implementation::kGrouped) supported = supported && grouped;
        if constexpr (Implementation::kNoPrefetch) supported = supported && D == 512 && H == 128;
    }
    if (!supported) { return false; }

    if (problem.getHeads() == 0) { return false; }

    if (!supportsShape(problem)) { return false; }

    // The CSA2 producer and ordered reducer address Q/dQ and P/dS by
    // 64-bit row bases. Keep the ordinary workspace and other schedules
    // under the original whole-tensor indexing check.
    const bool wide_csa2 =
        Implementation::kOrdered && !problem.usesLowMemoryWorkspace() && H == 64 && D == 512 && V == 512 &&
        T > 2147483647ULL / (64 * 512) && csa2_ordered_query_fits(T, K) && csa2_hash_shape(T, S) &&
        getBf16SparseAttnBwdOrderedWorkspace(T, H, D, V, S, K, false, problem.getTopkLengthMemory() != nullptr)
                .bitmap_rows_per_group > 0;
    // The long schedule passes bounded local query dimensions to device
    // kernels and advances each global operand by a 64-bit chunk offset.
    if (!wide_csa2 && !Implementation::kLongOrdered && !problem.hasInt32Indexing()) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return false; }
    if (problem.getQueryDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getKvDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getOutDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getDoutDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getDqDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getDkvDataType() != FTRAIN_DATA_TYPE_BF16) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getKvMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getOutMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDoutMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getLseMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAttnSinkMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getTopkIndicesMemory()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDqMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDkvMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDsinkMemory()) % alignof(float) != 0) {
        return false;
    }
    // nullptr selects the full top-k extent; only supplied lengths need address validation.
    if (problem.getTopkLengthMemory() != nullptr &&
        reinterpret_cast<std::uintptr_t>(problem.getTopkLengthMemory()) % alignof(std::int32_t) != 0) {
        return false;
    }
    if (problem.getTokens() == 0) { return false; }
    if (problem.getHeadDim() < kCompactValueDim || problem.getHeadDim() > kMaxHeadDim ||
        problem.getHeadDim() % 16 != 0) {
        return false;
    }
    if (!bf16SparseAttnBwdSparseAttnFusedSupported()) { return false; }
    if (!bf16SparseAttnBwdLaunchFits(static_cast<int>(problem.getHeadDim()),
                                     static_cast<int>(problem.getSelectionWidth()),
                                     static_cast<int>(problem.getHeads()),
                                     Implementation::kFused || Implementation::kOrdered)) {
        return false;
    }
    return true;
}

template<class Implementation>
std::uint64_t Bf16SparseAttnBwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
Bf16SparseAttnBwdBase<Implementation>::Bf16SparseAttnBwdBase(const SparseAttnBwdProblem& problem) {
    q_               = problem.getQueryMemory();
    kv_              = problem.getKvMemory();
    out_             = problem.getOutMemory();
    dout_            = problem.getDoutMemory();
    lse_             = static_cast<const float*>(problem.getLseMemory());
    attn_sink_       = static_cast<const float*>(problem.getAttnSinkMemory());
    topk_indices_    = static_cast<const int*>(problem.getTopkIndicesMemory());
    topk_length_     = static_cast<const int*>(problem.getTopkLengthMemory());
    dq_              = problem.getDqMemory();
    dkv_             = problem.getDkvMemory();
    dsink_           = static_cast<float*>(problem.getDsinkMemory());
    tokens_          = static_cast<int>(problem.getTokens());
    heads_           = static_cast<int>(problem.getHeads());
    head_dim_        = static_cast<int>(problem.getHeadDim());
    backward_width_  = static_cast<int>(problem.getValueDim());
    kv_tokens_       = static_cast<int>(problem.getKvTokens());
    selection_width_ = static_cast<int>(problem.getSelectionWidth());
    softmax_scale_   = problem.getSoftmaxScale();

    if constexpr (Implementation::kOrdered) {
        ordered_workspace_ = getBf16SparseAttnBwdOrderedWorkspace(tokens_,
                                                                  heads_,
                                                                  head_dim_,
                                                                  backward_width_,
                                                                  kv_tokens_,
                                                                  selection_width_,
                                                                  problem.usesLowMemoryWorkspace(),
                                                                  topk_length_ != nullptr,
                                                                  Implementation::kLongOrdered);
        workspace_bytes_   = ordered_workspace_.bytes;
        return;
    } else {
        const bool glm_flash_tp = std::is_same_v<Implementation, Bf16SparseAttnBwdCached> &&
                                  sparseAttnBwdCachedGlmFlashTp(problem, problem.getDevice());
        const bool glm_flash_h8 = std::is_same_v<Implementation, Bf16SparseAttnBwdCached> &&
                                  sparseAttnBwdGlmFlashH8Shape(tokens_,
                                                               heads_,
                                                               head_dim_,
                                                               backward_width_,
                                                               kv_tokens_,
                                                               selection_width_,
                                                               topk_length_ != nullptr,
                                                               problem.usesLowMemoryWorkspace()) &&
                                  (problem.getDevice().arch == "gfx938");
        const bool csa_low_memory =
            std::is_same_v<Implementation, Bf16SparseAttnBwdCached> && problem.usesLowMemoryWorkspace() &&
            sparseAttnBwdCsaLowMemoryShape(tokens_, heads_, head_dim_, backward_width_, kv_tokens_, selection_width_) &&
            (problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938");
        if (csa_low_memory) {
            launch_ = launchBf16SparseAttnBwdCsaLowMemory;
        } else if (glm_flash_h8) {
            launch_ = problem.usesLowMemoryWorkspace() ? launchBf16SparseAttnBwdGlmFlashH8<true>
                                                       : launchBf16SparseAttnBwdGlmFlashH8<false>;
        } else if (glm_flash_tp) {
            if ((problem.getDevice().arch == "gfx938"))
                launch_ = launchBf16SparseAttnBwdGlmFlash<true, true>;
            else
                launch_ = problem.usesLowMemoryWorkspace() ? launchBf16SparseAttnBwdGlmFlash<true>
                                                           : launchBf16SparseAttnBwdGlmFlash<false>;
        } else {
            launch_ =
                bindBf16SparseAttnBwd<Implementation>(heads_, head_dim_, backward_width_, kv_tokens_, selection_width_);
        }

        // Preserve the cache-line alignment of the original standalone packed-stat allocation.
        workspace_bytes_           = 0;
        dkv_float_offset_          = workspace_bytes_;
        const auto dkv_accum_rows  = Implementation::kRegisterFused ? bf16SparseAttnBwdRegisterKvCapacity(kv_tokens_)
                                                                    : static_cast<std::uint64_t>(kv_tokens_);
        workspace_bytes_          += dkv_accum_rows * static_cast<std::uint64_t>(head_dim_) * sizeof(float);
        done_count_offset_         = workspace_bytes_;
        workspace_bytes_          += kCounterCount * sizeof(int);
        if constexpr (!Implementation::kFused && !Implementation::kRegisterFused) {
            workspace_bytes_            = (workspace_bytes_ + 255) & ~std::uint64_t{255};
            packed_stats_offset_        = workspace_bytes_;
            const std::uint64_t rows    = Implementation::kCachedLowMemory || csa_low_memory ||
                                               ((glm_flash_tp || glm_flash_h8) && problem.usesLowMemoryWorkspace())
                                              ? (tokens_ + 1) / 2
                                              : tokens_;
            const std::uint64_t columns = static_cast<std::uint64_t>(selection_width_) * heads_ +
                                          (Implementation::kPadded ? kv_tokens_ + 36ULL * 4 * 64 * 4 : 0);
            if constexpr (Implementation::kCachedLowMemory) {
                if (supportsGlmTpBatched(problem, problem.getDevice())) {
                    const auto packed_heads = std::max(16, heads_);
                    const auto packed_columns =
                        std::uint64_t(selection_width_) * heads_ + kv_tokens_ + std::uint64_t(head_dim_) * packed_heads;
                    const auto snapshot_values =
                        rows * heads_ * (head_dim_ + 2 * backward_width_) + std::uint64_t(kv_tokens_) * head_dim_;
                    workspace_bytes_ += rows * packed_columns * sizeof(std::uint32_t) +
                                        snapshot_values * sizeof(std::uint16_t) + rows * heads_ * sizeof(float);
                    return;
                }
            }
            workspace_bytes_ += rows * columns * sizeof(std::int32_t);
            if (glm_flash_tp || glm_flash_h8) {
                const int packed_heads  = std::max(16, heads_);
                const auto inverse      = (rows * kv_tokens_ + 3) & ~std::uint64_t{3};
                workspace_bytes_       += (inverse + rows * head_dim_ * packed_heads) * sizeof(std::int32_t);
            }
            if constexpr (Implementation::kCompactValues && !Implementation::kPadded) {
                if (bf16SparseAttnBwdUseGlmTp(tokens_,
                                              heads_,
                                              head_dim_,
                                              backward_width_,
                                              kv_tokens_,
                                              selection_width_,
                                              topk_length_ != nullptr))
                    workspace_bytes_ +=
                        rows * (kv_tokens_ + head_dim_ * ((heads_ + 15) / 16 * 16)) * sizeof(std::int32_t);
            }
        }
        grouped_sink_ = tokens_ >= 32768 && backward_width_ == 512 &&
                        (problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938");
        if (grouped_sink_) {
            const auto groups     = 1 + (tokens_ - 1) / kSparseAttnBwdSinkRowsPerGroup;
            const auto sink_bytes = std::uint64_t(groups) * heads_ * sizeof(float);
            workspace_bytes_      = std::max(workspace_bytes_, sink_bytes);
        }
    }
}

template<class Implementation>
void Bf16SparseAttnBwdBase<Implementation>::execute([[maybe_unused]] void* workspace, uint64_t,
                                                    hipStream_t stream) const {
    if constexpr (Implementation::kOrdered) {
        launchBf16SparseAttnBwdOrdered(stream,
                                       q_,
                                       kv_,
                                       out_,
                                       dout_,
                                       lse_,
                                       attn_sink_,
                                       topk_indices_,
                                       topk_length_,
                                       dq_,
                                       dkv_,
                                       dsink_,
                                       workspace,
                                       tokens_,
                                       heads_,
                                       head_dim_,
                                       backward_width_,
                                       kv_tokens_,
                                       selection_width_,
                                       softmax_scale_,
                                       ordered_workspace_);
        return;
    }
    float* const dkv_float = reinterpret_cast<float*>(static_cast<unsigned char*>(workspace) + dkv_float_offset_);
    int* const done_count  = reinterpret_cast<int*>(static_cast<unsigned char*>(workspace) + done_count_offset_);
    // The upstream launchers initialize dkv_float themselves (fused with
    // classification for fused2); do not add a redundant memset here.
    // The register-fused algorithm initializes both buffers in its stream-ordered
    // initializer. Repeating the resets here adds two graph nodes to every execution.
    if (!Implementation::kRegisterFused) {
        bf16SparseAttnBwdZeroWorkspace(stream, done_count, kCounterCount * sizeof(int));
        bf16SparseAttnBwdZeroWorkspace(stream, dsink_, static_cast<std::uint64_t>(heads_) * sizeof(float));
    }

    void* packed_stats = nullptr;
    if constexpr (!Implementation::kFused && !Implementation::kRegisterFused) {
        packed_stats = static_cast<unsigned char*>(workspace) + packed_stats_offset_;
    }
    if (!launch_(stream,
                 q_,
                 kv_,
                 out_,
                 dout_,
                 lse_,
                 attn_sink_,
                 topk_indices_,
                 topk_length_,
                 dq_,
                 dkv_float,
                 dsink_,
                 dkv_,
                 done_count,
                 packed_stats,
                 tokens_,
                 heads_,
                 head_dim_,
                 backward_width_,
                 kv_tokens_,
                 selection_width_,
                 softmax_scale_)) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured backward failed to submit its fixed kernels");
    }
    if (grouped_sink_) {
        // The dKV accumulator is dead after its cast to the output port.
        launchBf16SparseAttnBwdSink(
            stream, out_, dout_, lse_, attn_sink_, dkv_float, dsink_, tokens_, heads_, backward_width_);
    }
}

template class Bf16SparseAttnBwdBase<Bf16SparseAttnBwd>;
template class Bf16SparseAttnBwdBase<Bf16SparseAttnBwdOrdered>;
template class Bf16SparseAttnBwdBase<Bf16SparseAttnBwdLongOrdered>;
template class Bf16SparseAttnBwdBase<Bf16SparseAttnBwdPacked>;
template class Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCached>;
template class Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedLowMemory>;
template class Bf16SparseAttnBwdBase<Bf16SparseAttnBwdRegisterFused>;
template class Bf16SparseAttnBwdBase<Bf16SparseAttnBwdPackedSplit>;
template class Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedNoPrefetch>;
template class Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedLocal>;
template class Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedLocalAligned>;
template class Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedGrouped>;
template class Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedCompact>;
template class Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedGlmPair>;
template class Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedGlmLocal>;
template class Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedPadded>;
template class Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedGlobalIndices>;
template class Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedNoPrefetchGlobalIndices>;
template class Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedGlm>;
template class Bf16SparseAttnBwdBase<Bf16SparseAttnBwdCachedGlmGlobalIndices>;
}  // namespace dsa
}  // namespace ftrain
