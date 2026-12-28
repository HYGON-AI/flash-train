// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/mmac_device.hpp"
#include "flash_train/dsa/sparse_attn_fwd/bf16_sparse_attn_fwd.hpp"
#include "flash_train/dsa/sparse_attn_fwd_indexer/bf16_sparse_attn_fwd_indexer.hpp"

// Device capability and shape applicability belong to host-side configuration.
namespace ftrain {
namespace dsa {
namespace {
static inline std::size_t dsa_shared_memory_limit() { return ftrain::currentDevice().shared_memory; }

static inline bool dsa_shared_memory_fits(size_t bytes) { return bytes <= dsa_shared_memory_limit(); }

static inline bool sparse_mmac_supported() { return supportsArchitecture(ftrain::currentDevice().arch); }

static bool sparse_attn_fused_supported() { return sparse_mmac_supported(); }
}  // namespace

template<class Implementation>
bool bf16SparseAttnFwdIndexerLaunchFits(int width, int columns) {
    if (width != 512 && width != 576) return false;
    const int slots = Implementation::kTileIndex ? 32 : columns;
    return dsa_shared_memory_fits(16ULL * (width + 8) * 2 + static_cast<std::size_t>(slots) * 4 + 4 * 256 * 2);
}

bool bf16SparseAttnFwdIndexerSparseAttnFusedSupported() { return sparse_attn_fused_supported(); }

namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation, int ND>
Bf16SparseAttnFwdIndexerLaunch bindColumns(int columns) {
    if constexpr (Implementation::kWindow640) {
        return &launchBf16SparseAttnFwdIndexer<Implementation, ND, 640>;
    } else if constexpr (Implementation::kTileIndex) {
        if constexpr (ND == 36) return &launchBf16SparseAttnFwdIndexer<Implementation, ND, 2048>;
        if (columns == 1024) return &launchBf16SparseAttnFwdIndexer<Implementation, ND, 1024>;
        return &launchBf16SparseAttnFwdIndexer<Implementation, ND, 1152>;
    } else if constexpr (!Implementation::kFused) {
        return &launchBf16SparseAttnFwdIndexer<Implementation, ND, 0>;
    } else {
        switch (columns) {
            case 64: return &launchBf16SparseAttnFwdIndexer<Implementation, ND, 64>;
            case 128: return &launchBf16SparseAttnFwdIndexer<Implementation, ND, 128>;
            case 256: return &launchBf16SparseAttnFwdIndexer<Implementation, ND, 256>;
            case 512: return &launchBf16SparseAttnFwdIndexer<Implementation, ND, 512>;
            case 1024: return &launchBf16SparseAttnFwdIndexer<Implementation, ND, 1024>;
            case 2048: return &launchBf16SparseAttnFwdIndexer<Implementation, ND, 2048>;
            default: return &launchBf16SparseAttnFwdIndexer<Implementation, ND, 0>;
        }
    }
}

template<class Implementation>
Bf16SparseAttnFwdIndexerLaunch bindBf16SparseAttnFwdIndexer(int width, int columns) {
    if (width == 576) return bindColumns<Implementation, 36>(columns);
    return bindColumns<Implementation, 32>(columns);
}

bool supportsValueWidth(const SparseAttnFwdIndexerProblem& problem) noexcept { return problem.getValueDim() == 512; }

constexpr std::uint64_t kMaxHeadDim = 576;
constexpr std::uint64_t kValueDim   = 512;

}  // namespace

template<class Implementation>
bool Bf16SparseAttnFwdIndexerBase<Implementation>::isApplicable(const SparseAttnFwdIndexerProblem& problem) {
    // These kernels stage/cast vectors; element alignment alone is insufficient.
    if (((reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getKvMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getOutMemory())) &
         15) != 0) {
        return false;
    }

    if (!Implementation::kFused && !supportsArchitecture(problem.getDevice().arch)) { return false; }

    if (!(Implementation::kFused ||
          ((problem.getKvTokens() > 0 && problem.getKvTokens() * problem.getHeadDim() * 2 <= 2147483647ULL &&
            problem.getTokens() <= 2147483647ULL && problem.getIndexerTopk() % 64 == 0) &&
           ((Implementation::kMla64 &&
             ((problem.getHeads() == 64 || problem.getHeads() == 128) &&
              ((problem.getHeadDim() == 512 &&
                (problem.getSelectionWidth() == 128 || problem.getSelectionWidth() == 256 ||
                 problem.getSelectionWidth() == 512 || problem.getSelectionWidth() == 640 ||
                 problem.getSelectionWidth() == 1024 || problem.getSelectionWidth() == 1152 ||
                 problem.getSelectionWidth() == 2048)) ||
               (problem.getHeadDim() == 576 &&
                (problem.getSelectionWidth() == 2048 ||
                 (problem.getSelectionWidth() == 2051 &&
                  (problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938"))))))) ||
            (Implementation::kMlaMasked &&
             ((problem.getHeads() == 64 || problem.getHeads() == 128) && problem.getHeadDim() == 512 &&
              (problem.getSelectionWidth() == 1024 || problem.getSelectionWidth() == 1152 ||
               problem.getSelectionWidth() == 2048 || problem.getSelectionWidth() == 2051))) ||
            (Implementation::kMlaTail160 && ((problem.getHeads() == 64 || problem.getHeads() == 128) &&
                                             problem.getHeadDim() == 512 && problem.getSelectionWidth() == 160)) ||
            (Implementation::kMlaTail256 &&
             ((problem.getHeads() == 64 || problem.getHeads() == 128) && problem.getHeadDim() == 512 &&
              problem.getSelectionWidth() == 256 && problem.getTopkLengthMemory() == nullptr)) ||
            (Implementation::kMlaPartial2 &&
             ((problem.getHeads() == 8 || problem.getHeads() == 16 || problem.getHeads() == 32) &&
              ((problem.getHeadDim() == 576 &&
                (problem.getSelectionWidth() == 2048 ||
                 (problem.getSelectionWidth() == 2051 &&
                  (problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")))) ||
               (problem.getHeadDim() == 512 &&
                (problem.getSelectionWidth() == 2048 || problem.getSelectionWidth() == 2051))))) ||
            (Implementation::kMlaPartial4 && (problem.getHeads() > 0 && problem.getHeads() < 64 &&
                                              problem.getHeadDim() == 576 && problem.getSelectionWidth() == 2048)))))) {
        return false;
    }

    if constexpr (Implementation::kTileIndex) {
        if (!((problem.getHeadDim() == 512 &&
               (problem.getSelectionWidth() == 1024 || problem.getSelectionWidth() == 1152)) ||
              (problem.getHeadDim() == 576 && problem.getSelectionWidth() == 2048))) {
            return false;
        }
    }
    if constexpr (Implementation::kWindow640) {
        if (problem.getHeadDim() != 512 || problem.getSelectionWidth() != 640 || problem.getIndexerTopk() != 512) {
            return false;
        }
    }

    if (problem.getHeads() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return false; }
    if (problem.getQueryDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getKvDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getOutDataType() != FTRAIN_DATA_TYPE_BF16) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getKvMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAttnSinkMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getTopkIndicesMemory()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getOutMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getMaxLogitsMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getLseMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getLseIndexerMemory()) % alignof(float) != 0) {
        return false;
    }
    // nullptr selects the full top-k extent; only supplied lengths need address validation.
    if (problem.getTopkLengthMemory() != nullptr &&
        reinterpret_cast<std::uintptr_t>(problem.getTopkLengthMemory()) % alignof(std::int32_t) != 0) {
        return false;
    }
    if (!problem.hasNonEmptyInputs()) { return false; }
    if (!problem.hasSingleKvHead()) { return false; }
    if (problem.getHeadDim() < kValueDim || problem.getHeadDim() > kMaxHeadDim || problem.getHeadDim() % 16 != 0) {
        return false;
    }
    if (!supportsValueWidth(problem)) { return false; }
    if (!problem.hasValidSelection()) { return false; }
    if (!bf16SparseAttnFwdIndexerSparseAttnFusedSupported()) { return false; }
    if (!bf16SparseAttnFwdIndexerLaunchFits<Implementation>(static_cast<int>(problem.getHeadDim()),
                                                            static_cast<int>(problem.getSelectionWidth()))) {
        return false;
    }
    return true;
}

template<class Implementation>
std::uint64_t Bf16SparseAttnFwdIndexerBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return k_snapshot_workspace_bytes_;
}

template<class Implementation>
Bf16SparseAttnFwdIndexerBase<Implementation>::Bf16SparseAttnFwdIndexerBase(const SparseAttnFwdIndexerProblem& problem) {
    q_                          = problem.getQueryMemory();
    kv_                         = problem.getKvMemory();
    attn_sink_                  = static_cast<const float*>(problem.getAttnSinkMemory());
    topk_indices_               = static_cast<const int*>(problem.getTopkIndicesMemory());
    topk_length_                = static_cast<const int*>(problem.getTopkLengthMemory());
    out_                        = problem.getOutMemory();
    max_logits_                 = static_cast<float*>(problem.getMaxLogitsMemory());
    lse_                        = static_cast<float*>(problem.getLseMemory());
    lse_indexer_                = static_cast<float*>(problem.getLseIndexerMemory());
    indexer_topk_               = static_cast<int>(problem.getIndexerTopk());
    tokens_                     = static_cast<int>(problem.getTokens());
    heads_                      = static_cast<int>(problem.getHeads());
    head_dim_                   = static_cast<int>(problem.getHeadDim());
    value_dim_                  = static_cast<int>(problem.getValueDim());
    kv_tokens_                  = static_cast<int>(problem.getKvTokens());
    selection_width_            = static_cast<int>(problem.getSelectionWidth());
    softmax_scale_              = problem.getSoftmaxScale();
    launch_                     = bindBf16SparseAttnFwdIndexer<Implementation>(head_dim_, selection_width_);
    k_snapshot_workspace_bytes_ = 0;
    const bool native_tail =
        (Implementation::kMla64 || Implementation::kMlaPartial2) && head_dim_ == 576 && selection_width_ == 2051;
    const bool short_mla = (Implementation::kMla64 || Implementation::kMlaMasked) && tokens_ < 1024 &&
                           (heads_ == 64 || heads_ == 128) && (selection_width_ == 2048 || selection_width_ == 2051);
    if ((native_tail || short_mla) && (problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")) {
        k_snapshot_workspace_bytes_ = static_cast<std::uint64_t>(kv_tokens_) * head_dim_ * sizeof(std::uint16_t) + 15;
    }
}

template<class Implementation>
void Bf16SparseAttnFwdIndexerBase<Implementation>::execute(void* workspace, uint64_t, hipStream_t stream) const {
    const auto* kv      = snapshotBf16SparseAttnKv(workspace, stream, kv_, k_snapshot_workspace_bytes_);
    const bool launched = launch_(stream,
                                  q_,
                                  kv,
                                  attn_sink_,
                                  topk_indices_,
                                  out_,
                                  max_logits_,
                                  lse_,
                                  lse_indexer_,
                                  topk_length_,
                                  indexer_topk_,
                                  tokens_,
                                  heads_,
                                  head_dim_,
                                  value_dim_,
                                  kv_tokens_,
                                  selection_width_,
                                  softmax_scale_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "SparseAttnFwdIndexer kernel rejected a shape its applicability check accepted");
    }
}

template class Bf16SparseAttnFwdIndexerBase<Bf16SparseAttnFwdIndexer>;
template class Bf16SparseAttnFwdIndexerBase<Bf16SparseAttnFwdIndexerTileIndex>;
template class Bf16SparseAttnFwdIndexerBase<Bf16SparseAttnFwdIndexerWindow640>;
template class Bf16SparseAttnFwdIndexerBase<Bf16SparseAttnFwdIndexerMla64>;
template class Bf16SparseAttnFwdIndexerBase<Bf16SparseAttnFwdIndexerMlaMasked>;
template class Bf16SparseAttnFwdIndexerBase<Bf16SparseAttnFwdIndexerMlaTail160>;
template class Bf16SparseAttnFwdIndexerBase<Bf16SparseAttnFwdIndexerMlaTail256>;
template class Bf16SparseAttnFwdIndexerBase<Bf16SparseAttnFwdIndexerMlaPartial2>;
template class Bf16SparseAttnFwdIndexerBase<Bf16SparseAttnFwdIndexerMlaPartial4>;
}  // namespace dsa
}  // namespace ftrain
