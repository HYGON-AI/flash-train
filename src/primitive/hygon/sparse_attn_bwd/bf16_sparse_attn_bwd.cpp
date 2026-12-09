// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/constraints.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <type_traits>

#include <hip/hip_runtime_api.h>

#include "flash_train/error.hpp"
#include "flash_train/primitive/hygon/sparse_attn_bwd/bf16_sparse_attn_bwd.hpp"

// Device capability and shape applicability belong to host-side configuration.
namespace ftrain {
namespace sparse_attn_bwd {
namespace {

std::string_view architectureName(std::string_view name) noexcept {
    return name.substr(0, name.find(':'));
}

}  // namespace

bool supportsArchitecture(const char* name) noexcept {
    const std::string_view arch = architectureName(name);
    return arch == "gfx92a" || arch == "gfx936" || arch == "gfx938" || arch == "gfx946" || arch == "gfx948";
}

bool isDeviceArch(FTrainDeviceId device, std::initializer_list<std::string_view> targets) noexcept {
    hipDeviceProp_t properties{};
    if (hipGetDeviceProperties(&properties, static_cast<int>(device)) != hipSuccess) { return false; }
    const auto arch = architectureName(properties.gcnArchName);
    for (auto target : targets) {
        if (arch == target) { return true; }
    }
    return false;
}

}  // namespace sparse_attn_bwd
namespace {
static inline int dsa_shared_memory_limit() {
    int device = 0, limit = 0;
    if (hipGetDevice(&device) != hipSuccess ||
        hipDeviceGetAttribute(&limit, hipDeviceAttributeMaxSharedMemoryPerBlock, device) != hipSuccess)
        return 0;
    return limit;
}

static inline bool dsa_shared_memory_fits(size_t bytes) {
    return bytes <= static_cast<size_t>(dsa_shared_memory_limit());
}

static inline bool sparse_mmac_supported() {
    int dev = 0;
    hipDeviceProp_t_v2 prop{};
    if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties_v2(&prop, dev) != hipSuccess) return false;
    return sparse_attn_bwd::supportsArchitecture(prop.gcnArchName);
}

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
    throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "configured backward has no head specialization");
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

bool isDsaSupportedDevice(FTrainDeviceId device) {
    hipDeviceProp_t props{};
    if (hipGetDeviceProperties(&props, static_cast<int>(device)) != hipSuccess) { return false; }
    return sparse_attn_bwd::supportsArchitecture(props.gcnArchName);
}

bool supportsGlmTpBatched(const SparseAttnBwdProblem& problem, FTrainDeviceId device) {
    const auto tokens = problem.getTokens();
    const auto heads = problem.getHeads();
    return problem.usesCachedBackward() && problem.usesLowMemoryWorkspace() &&
        (tokens == 4096 || tokens == 4097) &&
        problem.getHeadDim() == 576 && problem.getValueDim() == 512 &&
        problem.getKvTokens() == 4096 && problem.getSelectionWidth() == 2048 &&
        problem.getTopkLengthAddress() != nullptr &&
        ((heads == 8 && sparse_attn_bwd::isDeviceArch(device, {"gfx938"})) ||
         ((heads == 16 || heads == 32) &&
          sparse_attn_bwd::isDeviceArch(device, {"gfx936", "gfx938"})));
}

bool hasInt32Indexing(const SparseAttnBwdProblem& problem) noexcept {
    for (const auto* dims : {&problem.getQDims(), &problem.getKvDims(), &problem.getOutDims(), &problem.getDoutDims(),
                             &problem.getLseDims(), &problem.getAttnSinkDims(), &problem.getTopkIndicesDims(),
                             &problem.getTopkLengthDims(), &problem.getDqDims(), &problem.getDkvDims(),
                             &problem.getDsinkDims(), &problem.getSoftmaxScaleDims()}) {
        std::uint64_t count = 1;
        for (const std::int64_t dim : *dims) {
            if (dim > std::numeric_limits<std::int32_t>::max()) { return false; }
            if (dim != 0 && count > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) /
                                        static_cast<std::uint64_t>(dim)) {
                return false;
            }
            count *= static_cast<std::uint64_t>(dim);
        }
    }
    return true;
}

bool supportsShape(const SparseAttnBwdProblem& problem) noexcept {
    return problem.getValueDim() == problem.getHeadDim() || problem.getValueDim() == 512;
}

constexpr std::uint64_t kMaxHeadDim      = 576;
constexpr std::uint64_t kCompactValueDim = 512;
// Completion, locality rejection, valid-key count, and padded-head rejection.
constexpr std::uint64_t kCounterCount = 4;

}  // namespace

bool bf16SparseAttnBwdUseGlmTp(int tokens, int heads, int width, int value_width, int keys, int topk, bool has_lengths) {
    if (!has_lengths || (tokens != 4096 && tokens != 4097) || (heads != 8 && heads != 16 && heads != 32) ||
        width != 576 || value_width != 512 || keys != 4096 || topk != 2048) return false;
    int device = 0;
    hipDeviceProp_t_v2 properties{};
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties_v2(&properties, device) != hipSuccess)
        return false;
    return std::strncmp(properties.gcnArchName, "gfx938", 6) == 0 ||
           (heads >= 16 && std::strncmp(properties.gcnArchName, "gfx936", 6) == 0);
}

Bf16SparseAttnBwdOrderedWorkspace getBf16SparseAttnBwdOrderedWorkspace(
    int tokens, int heads, int head_dim, int value_dim, int kv_tokens, int topk,
    bool low_memory, bool has_lengths, bool long_ordered) noexcept {
    Bf16SparseAttnBwdOrderedWorkspace plan{};
    plan.heads = heads <= 16 ? 16 : heads <= 32 ? 32 : heads <= 64 ? 64 : 128;
    const auto add = [&](std::uint64_t bytes) {
        const auto offset = (plan.bytes + 255) & ~std::uint64_t{255};
        plan.bytes = offset + bytes;
        return offset;
    };
    if (long_ordered) {
        const std::uint64_t rows = std::min(tokens, low_memory ? 512 : 2048);
        const std::uint64_t slots = low_memory ? 64 : 256;
        const std::uint64_t tiles = (kv_tokens + 95) / 96;
        plan.long_chunk_rows = static_cast<int>(rows);
        plan.long_slot_rows = static_cast<int>(slots);
        plan.stats = add(rows * topk * heads * sizeof(std::uint32_t));
        plan.operands = add(rows * heads * head_dim * sizeof(std::uint32_t));
        plan.inverse = add(rows * SparseAttnBwdLongHashWords * sizeof(int));
        plan.links = add(rows * topk * sizeof(int));
        plan.bitmap = add(std::uint64_t(kv_tokens) * (slots / 32) * sizeof(unsigned));
        plan.long_tile_bitmap = add(tiles * ((rows + 31) / 32) * sizeof(unsigned));
        plan.activity = add(tiles * ((rows + 127) / 128) * sizeof(int));
        plan.guard = add(2 * sizeof(int));
        plan.partials = add(slots * topk * head_dim * sizeof(float));
        plan.long_accumulator = add(std::uint64_t(kv_tokens) * head_dim * sizeof(float));
        plan.sink_rows = add(std::uint64_t(tokens) * heads * sizeof(float));
        return plan;
    }
    const std::uint64_t row_bytes = std::uint64_t(kv_tokens) * head_dim * sizeof(float);
    const bool wide_k1024 = !low_memory && head_dim == 512 && tokens == 4096 && kv_tokens == 4096 && topk == 1024;
    const bool wide_shape = value_dim == 512 && heads == 64 && tokens >= 1024;
    const bool glm_wide = topk == 2048 || topk == 2051;
    int group_rows = 64;
    const bool short_heads = heads == 8 || heads == 16 || heads == 32;
    const bool glm_tp = (topk == 2051 || (topk == 2048 && has_lengths)) &&
        short_heads && head_dim == 512 &&
        tokens <= 8193 && kv_tokens <= 8192;
    const bool deepseek_v4 = heads == 64 && head_dim == 512 && tokens == 4096 &&
        ((kv_tokens == 5120 && topk == 1152) || (kv_tokens == 4096 && topk == 128) ||
         (kv_tokens == 4128 && topk == 160));
    const bool csa2 = heads == 64 && head_dim == 512 && tokens >= 2048 &&
        csa2_ordered_query_fits(tokens, topk);
    const bool short_window = heads == 64 && head_dim == 512 && tokens >= 4096 &&
        tokens <= std::numeric_limits<int>::max() / (64 * 512) &&
        kv_tokens >= tokens - 128 && kv_tokens <= tokens + 256 && (topk == 128 || topk == 160);
    const bool glm_wide_938 = wide_shape && (wide_k1024 || glm_wide) && head_dim == 512;
    bool gfx938 = false;
    if (!low_memory && value_dim == 512 && ((tokens >= 4096 && (glm_wide_938 || glm_tp || deepseek_v4)) || csa2 || short_window)) {
        hipDeviceProp_t_v2 props{};
        int device = 0;
        gfx938 = hipGetDevice(&device) == hipSuccess && hipGetDeviceProperties_v2(&props, device) == hipSuccess &&
                 std::strncmp(props.gcnArchName, "gfx938", 6) == 0;
    }
    if (gfx938 && glm_wide_938) group_rows = wide_k1024 ? 128 : 96;
    const bool glm52_tp = (!low_memory || heads == 8) &&
        bf16SparseAttnBwdUseGlmTp(tokens, heads, head_dim, value_dim, kv_tokens, topk, has_lengths);
    const bool short_stats = !low_memory && glm_tp && value_dim == 512 && topk == 2051 &&
        tokens >= 4096 && (heads == 16 || heads == 32) && sparse_attn_bwd::isDeviceArch(getCurrentDeviceId(), {"gfx936", "gfx938"});
    // Use the native 64-key owner for low-memory GLM Flash TP without
    // adding the full-workload operand snapshot.
    const bool bounded_glm_flash = low_memory && has_lengths && value_dim == 512 && head_dim == 512 &&
        (heads == 16 || heads == 32) && topk == 2051 &&
        (tokens == 4096 || tokens == 8192) && tokens == kv_tokens &&
        sparse_attn_bwd::isDeviceArch(getCurrentDeviceId(), {"gfx936", "gfx938"});
    const bool c4_portable = !low_memory && has_lengths && value_dim == 512 && heads == 64 &&
        head_dim == 512 && tokens == 4096 && kv_tokens == 5120 && topk == 1152 &&
        sparse_attn_bwd::isDeviceArch(getCurrentDeviceId(), {"gfx936", "gfx938"});
    const bool short_bitmap = !low_memory && value_dim == 512 && head_dim == 512 && heads == 64 &&
        topk == 128 && tokens == 8193 && kv_tokens == 8321 &&
        !gfx938 && sparse_attn_bwd::isDeviceArch(getCurrentDeviceId(), {"gfx936", "gfx938"});
    // A short ordered owner covers 128 queries, with one activity entry
    // and one coarse bitmap per key tile. Match the source grouping when the
    // partials fit the existing short-path workspace budget.
    constexpr std::uint64_t short_partial_budget = 1536ULL << 20;
    const auto short_groups = (std::uint64_t(tokens) + 127) / 128;
    const bool long_window_inverse = topk == 128 && tokens >= 8192 && kv_tokens - tokens <= 128;
    const bool short_grouped = heads == 64 && head_dim == 512 && value_dim == 512 &&
        (topk == 128 || topk == 160) && tokens > 0 && kv_tokens > 0 &&
        !long_window_inverse && short_groups <= short_partial_budget / row_bytes &&
        sparse_attn_bwd::isDeviceArch(getCurrentDeviceId(), {"gfx936", "gfx938"});
    const bool native_dkv = glm52_tp || short_stats || bounded_glm_flash || c4_portable || short_bitmap || short_grouped ||
        (gfx938 && (glm_tp || deepseek_v4 || csa2 || short_window));
    plan.wide_key_tiles = native_dkv || (wide_shape && (glm_wide || (wide_k1024 && gfx938)));
    if (native_dkv && short_heads) group_rows = 32;
    if (short_grouped) {
        plan.short_grouped = true;
        group_rows = 128;
        if (low_memory) {
            constexpr std::uint64_t partial_budget = 256ULL << 20;
            const auto max_groups = std::max<std::uint64_t>(1, partial_budget / row_bytes);
            const auto min_rows = (tokens + max_groups - 1) / max_groups;
            group_rows = static_cast<int>(std::max<std::uint64_t>(128, (min_rows + 31) & ~31ULL));
        }
        plan.bitmap_rows_per_group = group_rows;
    } else if ((gfx938 && (csa2 || short_window)) || short_bitmap) {
        const auto allowed_groups = std::max<std::uint64_t>(1, short_partial_budget / row_bytes);
        const auto min_rows = (tokens + allowed_groups - 1) / allowed_groups;
        group_rows = static_cast<int>(std::max<std::uint64_t>(128, (min_rows + 31) & ~31ULL));
        plan.bitmap_rows_per_group = group_rows;
    }
    const auto query_groups = (std::uint64_t(tokens) + group_rows - 1) / group_rows;
    const auto budget = (low_memory && plan.wide_key_tiles && !bounded_glm_flash ? 64ULL : 256ULL) << 20;
    const auto group_budget = std::max<std::uint64_t>(1, budget / row_bytes);
    const auto native_group_limit = (2ULL << 30) / row_bytes;
    plan.groups = static_cast<int>((short_grouped ||
        (plan.wide_key_tiles && !low_memory && query_groups <= native_group_limit))
        ? query_groups : std::min((std::uint64_t(tokens) + 31) / 32, group_budget));
    const std::uint64_t edges = std::uint64_t(tokens) * topk;
    const auto stats_bytes = edges * heads * sizeof(std::uint32_t);
    plan.stats = add(stats_bytes);
    const int inverse_width = gfx938 && csa2 && csa2_hash_shape(tokens, kv_tokens) ? Csa2HashWords : kv_tokens;
    plan.inverse = add(std::uint64_t(tokens) * inverse_width * sizeof(int));
    // The fused GLM producer computes the packed operand address from the
    // stats and inverse extents, including the alignment before operands.
    plan.operands = add(std::uint64_t(tokens) * head_dim * plan.heads * sizeof(std::uint32_t));
    plan.links = add(edges * sizeof(int));
    plan.sink_rows = add(std::uint64_t(tokens) * heads * sizeof(float));
    const int extra_slot_rows = plan.bitmap_rows_per_group > 0 && csa2
        ? csa2_long_slot_rows(tokens, kv_tokens, plan.groups) : 0;
    const std::uint64_t slot_row_bytes =
        (std::uint64_t(topk) * head_dim + (std::uint64_t(kv_tokens) + 31) / 32) * sizeof(float);
    plan.partials = add(plan.groups * row_bytes + extra_slot_rows * slot_row_bytes);
    if (plan.wide_key_tiles) {
        plan.padded_nope = !low_memory && glm_wide && glm_wide_938 && tokens >= 4096 && kv_tokens <= 8192 &&
            sparse_attn_bwd::isDeviceArch(getCurrentDeviceId(), {"gfx936", "gfx938"});
        plan.guard = add((plan.padded_nope ? 3 : 2) * sizeof(int));
        const int keys = plan.bitmap_rows_per_group > 0 && topk == 128 ? 128 :
                         short_heads || topk == 1024 ? 64 : 96;
        plan.activity = add(std::uint64_t(plan.groups) * ((std::uint64_t(kv_tokens) + keys - 1) / keys) * sizeof(int));
        if (plan.bitmap_rows_per_group > 0) {
            plan.bitmap = add(((std::uint64_t(kv_tokens) + keys - 1) / keys) *
                              ((std::uint64_t(tokens) + 31) / 32) * sizeof(unsigned));
        }
    } else if (!low_memory && has_lengths && value_dim == 512 && head_dim == 512 &&
               heads == 32 && topk == 2051 && tokens == 8193 && kv_tokens == tokens &&
               sparse_attn_bwd::isDeviceArch(getCurrentDeviceId(), {"gfx936", "gfx938"})) {
        const auto stats_end = plan.stats + stats_bytes;
        const auto activity_bytes = std::uint64_t(plan.groups) * ((kv_tokens + 63) / 64) * sizeof(int);
        if (stats_end + 2 * sizeof(int) <= plan.inverse && activity_bytes <= edges * sizeof(int)) {
            // Take the guard from alignment padding, keeping the established group count and capacity.
            plan.guard = stats_end;
            // After inverse construction the native owner and reduction use activity only
            // when the guard is clear. The guarded fallback is the sole reader of links.
            plan.activity = plan.links;
            plan.wide_key_tiles = true;
        }
    }
    const bool short_h32 = tokens == 4096 && heads == 32 &&
        ((topk == 128 && kv_tokens == 4096) || (topk == 160 && kv_tokens == 4128));
    const bool csa_h32 = tokens == 4096 && heads == 32 && topk == 640 &&
        (kv_tokens == 5120 || kv_tokens == 6144 || kv_tokens == 8192);
    const bool cp16_wave = tokens == 4096 && kv_tokens == 36992 && bf16SparseAttnBwdUseCp16Wave936(low_memory);
    const bool csa_h64 = heads == 64 && topk == 640 &&
        (cp16_wave || (tokens == 4096 && (kv_tokens == 5120 || kv_tokens == 6144)) ||
         (tokens == 4097 && kv_tokens == 5121) || (tokens == 8193 && kv_tokens == 10241));
    if (!plan.wide_key_tiles && head_dim == 512 && value_dim == 512 &&
        ((short_h32 &&
          sparse_attn_bwd::isDeviceArch(getCurrentDeviceId(), {"gfx936", "gfx938"})) ||
         ((csa_h32 || csa_h64) && sparse_attn_bwd::isDeviceArch(getCurrentDeviceId(), {"gfx936"})))) {
        plan.bitmap = add(((std::uint64_t(kv_tokens) + 31) / 32) *
                          ((std::uint64_t(tokens) + 31) / 32) * sizeof(unsigned));
    }
    const bool wide_snapshot = !low_memory && glm_wide_938 && glm_wide && tokens >= 4096 &&
        tokens <= 8193 && kv_tokens <= 8192 && !gfx938 && sparse_attn_bwd::isDeviceArch(getCurrentDeviceId(), {"gfx936", "gfx938"});
    const bool glm_rope_snapshot = glm52_tp && heads >= 16 &&
        (sparse_attn_bwd::isDeviceArch(getCurrentDeviceId(), {"gfx936"}) ||
         (heads == 32 && sparse_attn_bwd::isDeviceArch(getCurrentDeviceId(), {"gfx938"})));
    if (short_stats || wide_snapshot || short_bitmap || (c4_portable && !gfx938) || glm_rope_snapshot) {
        const auto query_elements = std::uint64_t(tokens) * heads;
        const auto kv_elements = std::uint64_t(kv_tokens) * head_dim;
        const auto stats_bytes =
            (query_elements * (head_dim + 2 * value_dim) + kv_elements) * sizeof(std::uint16_t) +
            query_elements * sizeof(float);
        plan.stats_snapshot = add(stats_bytes);
    }
    return plan;
}

template<class Implementation>
const char* Bf16SparseAttnBwdBase<Implementation>::getName() const noexcept {
    return Implementation::kName;
}

template<class Implementation>
std::unique_ptr<PrimitiveBase> Bf16SparseAttnBwdBase<Implementation>::clone() const {
    return std::make_unique<Implementation>(static_cast<const Implementation&>(*this));
}

template<class Implementation>
Result Bf16SparseAttnBwdBase<Implementation>::isApplicable(const SparseAttnBwdProblem& problem,
                                                           const Constraints& constraints) const {
    if ((problem.usesOrderedBackward() && !Implementation::kOrdered) ||
        (Implementation::kOrdered && !Implementation::kLongOrdered &&
         !problem.usesOrderedBackward() && !problem.prefersGlmOrderedBackward())) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "primitive does not match USE_DETERMINISTIC");
    }
    // These kernels stage/cast vectors; element alignment alone is insufficient.
    if (((reinterpret_cast<std::uintptr_t>(problem.getQAddress()) |
          reinterpret_cast<std::uintptr_t>(problem.getKvAddress()) |
          reinterpret_cast<std::uintptr_t>(problem.getOutAddress()) |
          reinterpret_cast<std::uintptr_t>(problem.getDoutAddress()) |
          reinterpret_cast<std::uintptr_t>(problem.getDqAddress()) |
          reinterpret_cast<std::uintptr_t>(problem.getDkvAddress())) &
         15) != 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "MMAC vector operands require 16-byte alignment");
    }

    if ((Implementation::kRegisterFused) && !isDsaSupportedDevice(constraints.getDeviceId())) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "algorithm requires a supported DSA architecture");
    }

    const auto T = problem.getTokens();
    const auto H = problem.getHeads();
    const auto D = problem.getHeadDim();
    const auto V = problem.getValueDim();
    const auto S = problem.getKvTokens();
    const auto K = problem.getSelectionWidth();
    const bool split = D == 512 && (K >= 256 || (T >= 256 && K >= 128 && (H == 64 || H == 128)));
    const bool cached = problem.usesCachedBackward() &&
                        (Implementation::kCompactValues
                             ? D == 576 && V == 512 && K >= 128 && (H == 8 || H == 16 || H == 32 || H == 64 || H == 128)
                             : split && (H == 64 || H == 128));
    const bool local = D == 512 && H == 64 && T >= 2048 && S >= K && K <= 8192 &&
                       T * K <= 2147483647ULL && (K == 128 || K == 160 || K >= 1024);
    const bool grouped = T == 4096 && H == 64 && D == 512 && S == 5120 && K == 1152;
    const bool glm_pair = D == 576 && V == 512 && H == 32 && (T == 4096 || T == 4097) &&
                          S == 4096 && K == 2048;
    const bool padded = D == 576 && V == 512 && H == 64 && (T == 4096 || T == 4097) &&
                        S == 4096 && (K == 2048 || K == 2051);
    const bool glm_local = D == 576 && V == 512 && H == 64 && T >= 2048 && K >= 1024 &&
                           K <= 8192 && S >= K && T * K <= 2147483647ULL;
    const bool glm_flash_tp = std::is_same_v<Implementation, Bf16SparseAttnBwdCached> &&
        sparseAttnBwdCachedGlmFlashTp(problem, constraints.getDeviceId());
    const bool glm_flash_h8 = std::is_same_v<Implementation, Bf16SparseAttnBwdCached> &&
        problem.usesCachedBackward() &&
        sparseAttnBwdGlmFlashH8Shape(T, H, D, V, S, K, problem.getTopkLengthAddress() != nullptr,
                                    problem.usesLowMemoryWorkspace()) &&
        sparse_attn_bwd::isDeviceArch(constraints.getDeviceId(), {"gfx938"});
    bool supported = false;
    if constexpr (Implementation::kLongOrdered) {
        supported = sparseAttnBwdLongOrderedShape(T, H, D, V, S, K) && sparse_attn_bwd::isDeviceArch(constraints.getDeviceId(), {"gfx936", "gfx938"});
    } else if constexpr (Implementation::kOrdered) {
        supported = (D == 512 || D == 576) && (V == D || V == 512) && H <= 128 && S > 0 && K > 0 &&
                    S * D * sizeof(std::uint16_t) <= 0x80000000ULL &&
                    K * H * sizeof(std::uint32_t) <= 0x80000000ULL &&
                    isDsaSupportedDevice(constraints.getDeviceId());
    } else if constexpr (Implementation::kFused) {
        supported = true;
    } else if constexpr (Implementation::kRegisterFused) {
        supported = D == 512 && (H == 64 || H == 128) && T >= 256 && S > 0 && (K == 128 || K == 160);
    } else if constexpr (Implementation::kPacked) {
        supported = (D == 512 || D == 576) && V == D && (!Implementation::kSplit || split);
    } else if constexpr (Implementation::kCached || Implementation::kCachedLowMemory) {
        supported = (cached || glm_flash_tp || glm_flash_h8) && (Implementation::kGlobalIndices || K <= 8192);
        if constexpr (Implementation::kCachedLowMemory) {
            supported = (supported && padded) || supportsGlmTpBatched(problem, constraints.getDeviceId());
        } else if constexpr (Implementation::kPadded) {
            supported = supported && padded;
        }
        if constexpr (Implementation::kGlmPair) supported = supported && glm_pair;
        if constexpr (Implementation::kGlmLocal) supported = supported && glm_local;
        if constexpr (Implementation::kCompact) supported = supported && grouped && problem.getTopkLengthAddress();
        if constexpr (Implementation::kLocalFusion) {
            supported = supported && local && (Implementation::kKeyPacked ? S % 8 == 0 : S % 8 != 0);
        }
        if constexpr (Implementation::kGrouped) supported = supported && grouped;
        if constexpr (Implementation::kNoPrefetch) supported = supported && D == 512 && H == 128;
    }
    if (!supported) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "algorithm does not support this problem");
    }

    if (problem.getHeads() == 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "this implementation requires nonempty launch dimensions");
    }

    if (!supportsShape(problem)) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "kernel requires full or 512-wide value channels");
    }

    // The CSA2 producer and ordered reducer address Q/dQ and P/dS by
    // 64-bit row bases. Keep the ordinary workspace and other schedules
    // under the original whole-tensor indexing check.
    const bool wide_csa2 = Implementation::kOrdered && !problem.usesLowMemoryWorkspace() &&
        H == 64 && D == 512 && V == 512 &&
        T > 2147483647ULL / (64 * 512) && csa2_ordered_query_fits(T, K) && csa2_hash_shape(T, S) &&
        getBf16SparseAttnBwdOrderedWorkspace(T, H, D, V, S, K, false,
                                            problem.getTopkLengthAddress() != nullptr).bitmap_rows_per_group > 0;
    // The long schedule passes bounded local query dimensions to device
    // kernels and advances each global operand by a 64-bit chunk offset.
    if (!wide_csa2 && !Implementation::kLongOrdered && !hasInt32Indexing(problem)) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "kernel requires signed 32-bit indexing");
    }

    if (problem.getComputeType() != FTRAIN_NUMERIC_TYPE_BF16) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "compute type does not match this implementation");
    }
    if (problem.getQNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getKvNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getOutNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getDoutNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getLseNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getAttnSinkNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getTopkIndicesNumericType() != FTRAIN_NUMERIC_TYPE_INT32 ||
        problem.getTopkLengthNumericType() != FTRAIN_NUMERIC_TYPE_INT32 ||
        problem.getDqNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getDkvNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getDsinkNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getSoftmaxScaleNumericType() != FTRAIN_NUMERIC_TYPE_FP32) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand has an unsupported numeric type");
    }
    if (problem.getQIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getKvIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getOutIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getDoutIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getLseIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getAttnSinkIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getTopkIndicesIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getTopkLengthIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getDqIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getDkvIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getDsinkIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getSoftmaxScaleIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand is not continuously indexed");
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getQAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getKvAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getOutAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDoutAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getLseAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAttnSinkAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getTopkIndicesAddress()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDqAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDkvAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDsinkAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getSoftmaxScaleAddress()) % alignof(float) != 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand address is not aligned for its element type");
    }
    // nullptr selects the full top-k extent; only supplied lengths need address validation.
    if (problem.getTopkLengthAddress() != nullptr &&
        reinterpret_cast<std::uintptr_t>(problem.getTopkLengthAddress()) % alignof(std::int32_t) != 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an optional operand address is not aligned for its element type");
    }
    if (problem.getQAddress() == nullptr || problem.getKvAddress() == nullptr || problem.getOutAddress() == nullptr ||
        problem.getDoutAddress() == nullptr || problem.getLseAddress() == nullptr ||
        problem.getAttnSinkAddress() == nullptr || problem.getTopkIndicesAddress() == nullptr ||
        problem.getDqAddress() == nullptr || problem.getDkvAddress() == nullptr ||
        problem.getDsinkAddress() == nullptr || problem.getSoftmaxScaleAddress() == nullptr) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "a required operand address is null");
    }
    if (problem.getTokens() == 0) { return Result(FTRAIN_STATUS_UNSUPPORTED, "an empty query has no kernel work"); }
    if (problem.getHeadDim() < kCompactValueDim || problem.getHeadDim() > kMaxHeadDim ||
        problem.getHeadDim() % 16 != 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "Q/K head dimension is outside the kernel's staged width");
    }
    if (!bf16SparseAttnBwdSparseAttnFusedSupported()) {
        return Result(FTRAIN_STATUS_UNSUPPORTED,
                      "the device does not expose the MMAC sparse-attention path this kernel needs");
    }
    if (!bf16SparseAttnBwdLaunchFits(static_cast<int>(problem.getHeadDim()),
                                     static_cast<int>(problem.getSelectionWidth()),
                                     static_cast<int>(problem.getHeads()), Implementation::kFused || Implementation::kOrdered)) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "shape exceeds the instantiated kernel or shared-memory coverage");
    }
    return Result{};
}

template<class Implementation>
std::uint64_t Bf16SparseAttnBwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
void Bf16SparseAttnBwdBase<Implementation>::configure(const SparseAttnBwdProblem& problem) {
    q_                = problem.getQAddress();
    kv_               = problem.getKvAddress();
    out_              = problem.getOutAddress();
    dout_             = problem.getDoutAddress();
    lse_              = static_cast<const float*>(problem.getLseAddress());
    attn_sink_        = static_cast<const float*>(problem.getAttnSinkAddress());
    topk_indices_     = static_cast<const int*>(problem.getTopkIndicesAddress());
    topk_length_      = static_cast<const int*>(problem.getTopkLengthAddress());
    dq_               = problem.getDqAddress();
    dkv_              = problem.getDkvAddress();
    dsink_            = static_cast<float*>(problem.getDsinkAddress());
    tokens_           = static_cast<int>(problem.getTokens());
    heads_            = static_cast<int>(problem.getHeads());
    head_dim_         = static_cast<int>(problem.getHeadDim());
    backward_width_   = static_cast<int>(problem.getValueDim());
    kv_tokens_        = static_cast<int>(problem.getKvTokens());
    selection_width_  = static_cast<int>(problem.getSelectionWidth());
    softmax_scale_    = *static_cast<const float*>(problem.getSoftmaxScaleAddress());

    if constexpr (Implementation::kOrdered) {
        ordered_workspace_ = getBf16SparseAttnBwdOrderedWorkspace(
            tokens_, heads_, head_dim_, backward_width_, kv_tokens_, selection_width_,
            problem.usesLowMemoryWorkspace(), topk_length_ != nullptr, Implementation::kLongOrdered);
        workspace_bytes_ = ordered_workspace_.bytes;
        return;
    } else {
    const bool glm_flash_tp = std::is_same_v<Implementation, Bf16SparseAttnBwdCached> &&
        sparseAttnBwdCachedGlmFlashTp(problem, getCurrentDeviceId());
    const bool glm_flash_h8 = std::is_same_v<Implementation, Bf16SparseAttnBwdCached> &&
        sparseAttnBwdGlmFlashH8Shape(tokens_, heads_, head_dim_, backward_width_, kv_tokens_, selection_width_,
                                    topk_length_ != nullptr, problem.usesLowMemoryWorkspace()) &&
        sparse_attn_bwd::isDeviceArch(getCurrentDeviceId(), {"gfx938"});
    const bool csa_low_memory = std::is_same_v<Implementation, Bf16SparseAttnBwdCached> &&
        problem.usesLowMemoryWorkspace() &&
        sparseAttnBwdCsaLowMemoryShape(tokens_, heads_, head_dim_, backward_width_, kv_tokens_, selection_width_) &&
        sparse_attn_bwd::isDeviceArch(getCurrentDeviceId(), {"gfx936", "gfx938"});
    if (csa_low_memory) {
        launch_ = launchBf16SparseAttnBwdCsaLowMemory;
    } else if (glm_flash_h8) {
        launch_ = problem.usesLowMemoryWorkspace() ? launchBf16SparseAttnBwdGlmFlashH8<true>
                                                  : launchBf16SparseAttnBwdGlmFlashH8<false>;
    } else if (glm_flash_tp) {
        if (sparse_attn_bwd::isDeviceArch(getCurrentDeviceId(), {"gfx938"}))
            launch_ = launchBf16SparseAttnBwdGlmFlash<true, true>;
        else
            launch_ = problem.usesLowMemoryWorkspace() ? launchBf16SparseAttnBwdGlmFlash<true>
                                                      : launchBf16SparseAttnBwdGlmFlash<false>;
    } else {
        launch_ = bindBf16SparseAttnBwd<Implementation>(heads_, head_dim_, backward_width_,
                                                         kv_tokens_, selection_width_);
    }

    // Preserve the cache-line alignment of the original standalone packed-stat allocation.
    workspace_bytes_   = 0;
    dkv_float_offset_  = workspace_bytes_;
    const auto dkv_accum_rows = Implementation::kRegisterFused
        ? bf16SparseAttnBwdRegisterKvCapacity(kv_tokens_) : static_cast<std::uint64_t>(kv_tokens_);
    workspace_bytes_ += dkv_accum_rows * static_cast<std::uint64_t>(head_dim_) * sizeof(float);
    done_count_offset_  = workspace_bytes_;
    workspace_bytes_   += kCounterCount * sizeof(int);
    if constexpr (!Implementation::kFused && !Implementation::kRegisterFused) {
        workspace_bytes_              = (workspace_bytes_ + 255) & ~std::uint64_t{255};
        packed_stats_offset_          = workspace_bytes_;
        const std::uint64_t rows =
            Implementation::kCachedLowMemory || csa_low_memory || ((glm_flash_tp || glm_flash_h8) && problem.usesLowMemoryWorkspace())
            ? (tokens_ + 1) / 2 : tokens_;
        const std::uint64_t columns = static_cast<std::uint64_t>(selection_width_) * heads_ +
                                      (Implementation::kPadded ? kv_tokens_ + 36ULL * 4 * 64 * 4 : 0);
        if constexpr (Implementation::kCachedLowMemory) {
            if (supportsGlmTpBatched(problem, getCurrentDeviceId())) {
                const auto packed_heads = std::max(16, heads_);
                const auto packed_columns = std::uint64_t(selection_width_) * heads_ + kv_tokens_ +
                    std::uint64_t(head_dim_) * packed_heads;
                const auto snapshot_values = rows * heads_ * (head_dim_ + 2 * backward_width_) +
                    std::uint64_t(kv_tokens_) * head_dim_;
                workspace_bytes_ += rows * packed_columns * sizeof(std::uint32_t) +
                    snapshot_values * sizeof(std::uint16_t) + rows * heads_ * sizeof(float);
                return;
            }
        }
        workspace_bytes_ += rows * columns * sizeof(std::int32_t);
        if (glm_flash_tp || glm_flash_h8) {
            const int packed_heads = std::max(16, heads_);
            const auto inverse = (rows * kv_tokens_ + 3) & ~std::uint64_t{3};
            workspace_bytes_ += (inverse + rows * head_dim_ * packed_heads) * sizeof(std::int32_t);
        }
        if constexpr (Implementation::kCompactValues && !Implementation::kPadded) {
            if (bf16SparseAttnBwdUseGlmTp(tokens_, heads_, head_dim_, backward_width_, kv_tokens_, selection_width_, topk_length_ != nullptr))
                workspace_bytes_ += rows * (kv_tokens_ + head_dim_ * ((heads_ + 15) / 16 * 16)) * sizeof(std::int32_t);
        }

    }
    grouped_sink_ = tokens_ >= 32768 && backward_width_ == 512 && sparse_attn_bwd::isDeviceArch(getCurrentDeviceId(), {"gfx936", "gfx938"});
    if (grouped_sink_) {
        const auto groups = 1 + (tokens_ - 1) / kSparseAttnBwdSinkRowsPerGroup;
        const auto sink_bytes = std::uint64_t(groups) * heads_ * sizeof(float);
        workspace_bytes_ = std::max(workspace_bytes_, sink_bytes);
    }
    }
}

template<class Implementation>
void Bf16SparseAttnBwdBase<Implementation>::executeImpl(const Resources& resources) {
    if constexpr (Implementation::kOrdered) {
        launchBf16SparseAttnBwdOrdered(
            resources.getStream(), q_, kv_, out_, dout_, lse_, attn_sink_, topk_indices_, topk_length_,
            dq_, dkv_, dsink_, resources.getWorkspace(), tokens_, heads_, head_dim_, backward_width_, kv_tokens_,
            selection_width_, softmax_scale_, ordered_workspace_);
        return;
    }
    float* const dkv_float =
        reinterpret_cast<float*>(static_cast<unsigned char*>(resources.getWorkspace()) + dkv_float_offset_);
    int* const done_count =
        reinterpret_cast<int*>(static_cast<unsigned char*>(resources.getWorkspace()) + done_count_offset_);
    // The upstream launchers initialize dkv_float themselves (fused with
    // classification for fused2); do not add a redundant memset here.
    // The register-fused algorithm initializes both buffers in its stream-ordered
    // initializer. Repeating the resets here adds two graph nodes to every execution.
    if (!Implementation::kRegisterFused) {
        bf16SparseAttnBwdZeroWorkspace(resources.getStream(), done_count, kCounterCount * sizeof(int));
        bf16SparseAttnBwdZeroWorkspace(resources.getStream(), dsink_,
                                       static_cast<std::uint64_t>(heads_) * sizeof(float));
    }

    void* packed_stats = nullptr;
    if constexpr (!Implementation::kFused && !Implementation::kRegisterFused) {
        packed_stats = static_cast<unsigned char*>(resources.getWorkspace()) + packed_stats_offset_;
    }
    if (!launch_(resources.getStream(), q_, kv_, out_, dout_, lse_, attn_sink_, topk_indices_, topk_length_, dq_,
                 dkv_float, dsink_, dkv_, done_count, packed_stats, tokens_, heads_, head_dim_, backward_width_,
                 kv_tokens_, selection_width_, softmax_scale_)) {
        throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "configured backward failed to submit its fixed kernels");
    }
    if (grouped_sink_) {
        // The dKV accumulator is dead after its cast to the output port.
        launchBf16SparseAttnBwdSink(resources.getStream(), out_, dout_, lse_, attn_sink_, dkv_float, dsink_,
                                   tokens_, heads_, backward_width_);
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
}  // namespace ftrain
