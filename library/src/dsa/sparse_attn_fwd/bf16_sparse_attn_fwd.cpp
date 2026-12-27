// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/mmac_device.hpp"
#include "flash_train/dsa/sparse_attn_fwd/bf16_sparse_attn_fwd.hpp"

// Device capability and shape applicability belong to host-side configuration.
namespace ftrain {
namespace dsa {
namespace {
static inline std::size_t dsa_shared_memory_limit() { return ftrain::currentDevice().shared_memory; }

static inline bool dsa_shared_memory_fits(size_t bytes) { return bytes <= dsa_shared_memory_limit(); }

static inline bool sparse_mmac_supported() { return supportsArchitecture(ftrain::currentDevice().arch); }

static bool sparse_attn_fused_supported() { return sparse_mmac_supported(); }
}  // namespace

bool bf16SparseAttnFwdLaunchFits(int width, int columns) {
    if (width != 512 && width != 576) return false;
    const int slots = (columns == 1024 || columns == 2048 || (width == 512 && columns == 1152)) ? 32 : columns;
    return dsa_shared_memory_fits(16ULL * (width + 8) * 2 + static_cast<std::size_t>(slots) * 4 + 4 * 256 * 2);
}

bool bf16SparseAttnFwdSparseAttnFusedSupported() { return sparse_attn_fused_supported(); }

namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation, int ND>
Bf16SparseAttnFwdLaunch bindColumns(int columns) {
    if constexpr (Implementation::kShortTwoPass) {
        if (columns == 128) return &launchBf16SparseAttnFwd<Implementation, ND, 128>;
        return &launchBf16SparseAttnFwd<Implementation, ND, 160>;
    } else if constexpr (!Implementation::kFused) {
        return &launchBf16SparseAttnFwd<Implementation, ND, 0>;
    } else {
        switch (columns) {
            case 64: return &launchBf16SparseAttnFwd<Implementation, ND, 64>;
            case 128: return &launchBf16SparseAttnFwd<Implementation, ND, 128>;
            case 256: return &launchBf16SparseAttnFwd<Implementation, ND, 256>;
            case 512: return &launchBf16SparseAttnFwd<Implementation, ND, 512>;
            case 1024: return &launchBf16SparseAttnFwd<Implementation, ND, 1024>;
            case 1152: return &launchBf16SparseAttnFwd<Implementation, ND, 1152>;
            case 2048: return &launchBf16SparseAttnFwd<Implementation, ND, 2048>;
            default: return &launchBf16SparseAttnFwd<Implementation, ND, 0>;
        }
    }
}

template<class Implementation>
Bf16SparseAttnFwdLaunch bindBf16SparseAttnFwd(int width, int columns) {
    if (width == 576) return bindColumns<Implementation, 36>(columns);
    return bindColumns<Implementation, 32>(columns);
}

bool supportsValueWidth(const SparseAttnFwdProblem& problem) noexcept { return problem.getValueDim() == 512; }

// The fused forward stages Q/K head rows up to this width, and the value
// width is fixed by the kernel's d_v specialization.
constexpr std::uint64_t kMaxHeadDim = 576;
constexpr std::uint64_t kValueDim   = 512;

}  // namespace

template<class Implementation>
bool Bf16SparseAttnFwdBase<Implementation>::isApplicable(const SparseAttnFwdProblem& problem) {
    if constexpr (Implementation::kDuplicate576) {
        if (!supportsArchitecture(problem.getDevice().arch) || problem.getHeads() != 64 ||
            problem.getHeadDim() != 576 || problem.getTokens() < 1024 ||
            problem.getTokens() > problem.getDevice().grid_x_limit ||
            (problem.getSelectionWidth() != 2048 && problem.getSelectionWidth() != 2051) ||
            problem.getKvTokens() == 0 || problem.getKvTokens() * 576 * 2 > 2147483647ULL) {
            return false;
        }
    }

    // These kernels stage/cast vectors; element alignment alone is insufficient.
    if (((reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getKvMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getOutMemory())) &
         15) != 0) {
        return false;
    }

    if (!Implementation::kFused && !supportsArchitecture(problem.getDevice().arch)) { return false; }

    const auto keys          = problem.getSelectionWidth();
    const bool short_partial = problem.getHeadDim() == 512 && problem.getTokens() == 4096 &&
                               (keys == 128 || keys == 160 || keys == 640) &&
                               (problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938");
    const bool long_kpool = problem.getHeads() == 64 && problem.getHeadDim() == 512 && keys == 2560 &&
                            problem.getTokens() == 8192 && problem.getKvTokens() == 8192 &&
                            (problem.getDevice().arch == "gfx938");

    if (!(Implementation::kFused ||
          ((problem.getKvTokens() > 0 && problem.getKvTokens() * problem.getHeadDim() * 2 <= 2147483647ULL &&
            problem.getTokens() <= 2147483647ULL) &&
           ((Implementation::kMla64 && ((problem.getHeads() == 64 || problem.getHeads() == 128) &&
                                        ((problem.getHeadDim() == 512 &&
                                          (problem.getSelectionWidth() == 128 || problem.getSelectionWidth() == 256 ||
                                           problem.getSelectionWidth() == 512 || problem.getSelectionWidth() == 640 ||
                                           problem.getSelectionWidth() == 1024 || problem.getSelectionWidth() == 1152 ||
                                           problem.getSelectionWidth() == 2048)) ||
                                         (problem.getHeadDim() == 576 && (problem.getSelectionWidth() == 2048 ||
                                                                          problem.getSelectionWidth() == 2051))))) ||
            (Implementation::kMlaMasked &&
             ((problem.getHeads() == 64 || problem.getHeads() == 128) && problem.getHeadDim() == 512 &&
              (problem.getSelectionWidth() == 1024 || problem.getSelectionWidth() == 1152 ||
               problem.getSelectionWidth() == 2048 || problem.getSelectionWidth() == 2051 || long_kpool))) ||
            (Implementation::kMlaTail160 && ((problem.getHeads() == 64 || problem.getHeads() == 128) &&
                                             problem.getHeadDim() == 512 && problem.getSelectionWidth() == 160)) ||
            (Implementation::kMlaTail256 &&
             ((problem.getHeads() == 64 || problem.getHeads() == 128) && problem.getHeadDim() == 512 &&
              problem.getSelectionWidth() == 256 && problem.getTopkLengthMemory() == nullptr)) ||
            (Implementation::kMlaPartial2 &&
             ((problem.getHeads() == 8 || problem.getHeads() == 16 || problem.getHeads() == 32) &&
              (problem.getHeadDim() == 512 || problem.getHeadDim() == 576) &&
              (problem.getSelectionWidth() == 2048 || problem.getSelectionWidth() == 2051 || short_partial))) ||
            (Implementation::kMlaPartial4 && (problem.getHeads() > 0 && problem.getHeads() < 64 &&
                                              problem.getHeadDim() == 576 && problem.getSelectionWidth() == 2048)) ||
            (Implementation::kShortTwoPass &&
             ((problem.getHeads() == 64 || problem.getHeads() == 128) && problem.getHeadDim() == 512 &&
              (problem.getSelectionWidth() == 128 || problem.getSelectionWidth() == 160))) ||
            (Implementation::kCsaPadded &&
             ((problem.getHeads() == 64 || problem.getHeads() == 128) && problem.getHeadDim() == 512 &&
              problem.getSelectionWidth() == 256 && problem.getTopkLengthMemory() == nullptr &&
              problem.getTokens() % 128 == 0 &&
              problem.getKvTokens() == problem.getTokens() + problem.getTokens() / 128)))))) {
        return false;
    }

    if (problem.getHeads() == 0) { return false; }

    // The MLA64 CSA2 forward uses 64-bit offsets for query and output
    // rows. The descriptor limit for KV is checked in the shape test above.
    const bool wide_csa2 = Implementation::kMla64 && problem.getHeads() == 64 && problem.getHeadDim() == 512 &&
                           problem.getSelectionWidth() == 640 && problem.getTokens() <= 2147483647ULL - 255;
    if (!wide_csa2 && !problem.hasInt32Indexing()) { return false; }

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
        reinterpret_cast<std::uintptr_t>(problem.getLseMemory()) % alignof(float) != 0) {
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
    if (!problem.hasNonEmptySelection()) { return false; }
    if (!bf16SparseAttnFwdSparseAttnFusedSupported()) { return false; }
    if (!bf16SparseAttnFwdLaunchFits(static_cast<int>(problem.getHeadDim()),
                                     static_cast<int>(problem.getSelectionWidth()))) {
        return false;
    }
    return true;
}

const void* snapshotBf16SparseAttnKv(void* workspace, hipStream_t stream, const void* kv, std::uint64_t workspace_bytes,
                                     std::uint64_t workspace_offset) {
    if (workspace_bytes == 0) return kv;
    const auto address = reinterpret_cast<std::uintptr_t>(workspace) + workspace_offset;
    auto* snapshot     = reinterpret_cast<void*>((address + 15) & ~std::uintptr_t{15});
    const auto status  = hipMemcpyAsync(snapshot, kv, workspace_bytes - 15, hipMemcpyDeviceToDevice, stream);
    if (status != hipSuccess) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "Sparse attention K snapshot failed: %s", hipGetErrorString(status));
    }
    return snapshot;
}

template<class Implementation>
std::uint64_t Bf16SparseAttnFwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    constexpr std::uint64_t flag_bytes = Implementation::kDuplicate576 ? 512 * sizeof(int) : 0;
    return flag_bytes + k_snapshot_workspace_bytes_;
}

template<class Implementation>
Bf16SparseAttnFwdBase<Implementation>::Bf16SparseAttnFwdBase(const SparseAttnFwdProblem& problem) {
    q_                          = problem.getQueryMemory();
    kv_                         = problem.getKvMemory();
    attn_sink_                  = static_cast<const float*>(problem.getAttnSinkMemory());
    topk_indices_               = static_cast<const int*>(problem.getTopkIndicesMemory());
    topk_length_                = static_cast<const int*>(problem.getTopkLengthMemory());
    out_                        = problem.getOutMemory();
    lse_                        = static_cast<float*>(problem.getLseMemory());
    tokens_                     = static_cast<int>(problem.getTokens());
    heads_                      = static_cast<int>(problem.getHeads());
    head_dim_                   = static_cast<int>(problem.getHeadDim());
    value_dim_                  = static_cast<int>(problem.getValueDim());
    kv_tokens_                  = static_cast<int>(problem.getKvTokens());
    selection_width_            = static_cast<int>(problem.getSelectionWidth());
    softmax_scale_              = problem.getSoftmaxScale();
    k_snapshot_workspace_bytes_ = 0;
    const bool short_mla        = (Implementation::kMla64 || Implementation::kMlaMasked) && tokens_ < 1024 &&
                           (heads_ == 64 || heads_ == 128) && (selection_width_ == 2048 || selection_width_ == 2051);
    bool long_csa = false;
    if constexpr (Implementation::kMla64) {
        const char* mode = std::getenv("USE_DETERMINISTIC");
        long_csa = tokens_ == 4096 && kv_tokens_ == 36992 && heads_ == 64 && head_dim_ == 512 && value_dim_ == 512 &&
                   selection_width_ == 640 && (!mode || std::strcmp(mode, "1") != 0);
    }
    if ((short_mla || Implementation::kDuplicate576 || long_csa) &&
        (problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")) {
        // Direct LDS gathering can overlap another call that reads the same K.
        k_snapshot_workspace_bytes_ = static_cast<std::uint64_t>(kv_tokens_) * head_dim_ * sizeof(std::uint16_t) + 15;
    }
    if constexpr (!Implementation::kDuplicate576) {
        launch_ = bindBf16SparseAttnFwd<Implementation>(head_dim_, selection_width_);
    }
}

template<class Implementation>
void Bf16SparseAttnFwdBase<Implementation>::execute([[maybe_unused]] void* workspace, uint64_t,
                                                    hipStream_t stream) const {
    constexpr std::uint64_t flag_bytes = Implementation::kDuplicate576 ? 512 * sizeof(int) : 0;
    const auto* kv = snapshotBf16SparseAttnKv(workspace, stream, kv_, k_snapshot_workspace_bytes_, flag_bytes);
    bool launched;
    if constexpr (Implementation::kDuplicate576) {
        launched = launchBf16SparseAttnFwdDuplicate576(stream,
                                                       q_,
                                                       kv,
                                                       attn_sink_,
                                                       topk_indices_,
                                                       topk_length_,
                                                       out_,
                                                       lse_,
                                                       tokens_,
                                                       kv_tokens_,
                                                       selection_width_,
                                                       softmax_scale_,
                                                       static_cast<int*>(workspace));
    } else {
        launched = launch_(stream,
                           q_,
                           kv,
                           attn_sink_,
                           topk_indices_,
                           out_,
                           lse_,
                           topk_length_,
                           tokens_,
                           heads_,
                           head_dim_,
                           value_dim_,
                           kv_tokens_,
                           selection_width_,
                           softmax_scale_);
    }
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "SparseAttnFwd kernel rejected a shape its applicability check accepted");
    }
}

template class Bf16SparseAttnFwdBase<Bf16SparseAttnFwd>;
template class Bf16SparseAttnFwdBase<Bf16SparseAttnFwdDuplicate576>;
template class Bf16SparseAttnFwdBase<Bf16SparseAttnFwdMla64>;
template class Bf16SparseAttnFwdBase<Bf16SparseAttnFwdMlaMasked>;
template class Bf16SparseAttnFwdBase<Bf16SparseAttnFwdMlaTail160>;
template class Bf16SparseAttnFwdBase<Bf16SparseAttnFwdMlaTail256>;
template class Bf16SparseAttnFwdBase<Bf16SparseAttnFwdMlaPartial2>;
template class Bf16SparseAttnFwdBase<Bf16SparseAttnFwdMlaPartial4>;
template class Bf16SparseAttnFwdBase<Bf16SparseAttnFwdShortTwoPass>;
template class Bf16SparseAttnFwdBase<Bf16SparseAttnFwdCsaPadded>;
}  // namespace dsa
}  // namespace ftrain
