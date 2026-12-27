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
#include "flash_train/dsa/sparse_attn_target/bf16_sparse_attn_target.hpp"

// Device capability and shape applicability belong to host-side configuration.
// Device capability and shape applicability belong to host-side configuration.
namespace ftrain {
namespace dsa {
namespace {
static inline int dsa_shared_memory_limit();
static inline int sparse_mmac_max_lds();

static inline bool sparse_mmac_shm_fits(int Hq, int D, int topk) {
    const int max_lds = sparse_mmac_max_lds();
    const int Hq_pad  = (Hq + 15) & ~15;
    size_t shm_lds    = (size_t)Hq_pad * (D + 8) * 2 + (16) * (D + 8) * 2 + (size_t)(256) * 8;
    if (Hq <= 64 && shm_lds + 2048 <= (size_t)max_lds) return true;
    const int dk = D / 16;
    size_t shm_g = (size_t)(16) * (D + 8) * 2 + (size_t)(256) * 8;
    return Hq > 0 && Hq <= 128 && shm_g + 2048 <= (size_t)max_lds &&
           (dk == 4 || dk == 8 || dk == 16 || dk == 28 || dk == 32 || dk == 36);
}
}  // namespace

bool bf16SparseAttnTargetSparseMmacShmFits(int query_heads, int head_dim, int selection_width) {
    return sparse_mmac_shm_fits(query_heads, head_dim, selection_width);
}
}  // namespace dsa
}  // namespace ftrain

namespace ftrain {
namespace dsa {
namespace {
static inline int dsa_shared_memory_limit() { return static_cast<int>(ftrain::currentDevice().shared_memory); }

static inline bool sparse_mmac_supported() { return supportsArchitecture(ftrain::currentDevice().arch); }

static inline int sparse_mmac_max_lds() {
    const int max_lds = dsa_shared_memory_limit();
    return max_lds;
}
}  // namespace

bool bf16SparseAttnTargetSparseMmacSupported() { return sparse_mmac_supported(); }

template<class Implementation>
bool bf16SparseAttnTargetAlgorithmFits(int heads, int width) {
    const auto limit = static_cast<std::size_t>(sparse_mmac_max_lds());
    const auto d     = static_cast<std::size_t>(width + 8);
    if ((Implementation::kGlobalQ)) {
        const int dk = width / 16;
        return heads <= 128 && (dk == 4 || dk == 8 || dk == 16 || dk == 28 || dk == 32 || dk == 36) &&
               (16) * d * 2 + (256) * 8 + 2048 <= limit;
    }
    if ((Implementation::kLdsQ)) {
        return heads <= 64 &&
               static_cast<std::size_t>((heads + 15) & ~15) * d * 2 + (16) * d * 2 + (256) * 8 + 2048 <= limit;
    }
    return supportsArchitecture(ftrain::currentDevice().arch);
}

namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation, int HEADS>
Bf16SparseAttnTargetLaunch bindWidth(int width) {
    if constexpr (Implementation::kGlobalQ) {
        switch (width) {
            case 64: return &launchBf16SparseAttnTarget<Implementation, 64, HEADS>;
            case 128: return &launchBf16SparseAttnTarget<Implementation, 128, HEADS>;
            case 256: return &launchBf16SparseAttnTarget<Implementation, 256, HEADS>;
            case 448: return &launchBf16SparseAttnTarget<Implementation, 448, HEADS>;
            case 512: return &launchBf16SparseAttnTarget<Implementation, 512, HEADS>;
            case 576: return &launchBf16SparseAttnTarget<Implementation, 576, HEADS>;
            default: FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured gather width is not instantiated");
        }
    } else {
        return &launchBf16SparseAttnTarget<Implementation, 128, HEADS>;
    }
}

template<class Implementation>
Bf16SparseAttnTargetLaunch bindBf16SparseAttnTarget(int width, int heads) {
    if constexpr (Implementation::kNativeSmallHeads) {
        if (width == 512) {
            return heads == 16 ? &launchBf16SparseAttnTarget<Implementation, 512, 16>
                               : &launchBf16SparseAttnTarget<Implementation, 512, 32>;
        }
        return heads == 16 ? &launchBf16SparseAttnTarget<Implementation, 576, 16>
                           : &launchBf16SparseAttnTarget<Implementation, 576, 32>;
    } else if constexpr (Implementation::kRing5 || Implementation::kRing4 || Implementation::kPadded512) {
        return &launchBf16SparseAttnTarget<Implementation, 512, 64>;
    } else if constexpr (Implementation::kTarget512) {
        if (width == 512) {
            switch (heads) {
                case 64: return bindWidth<Implementation, 64>(width);
                case 128: return bindWidth<Implementation, 128>(width);
            }
        }
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured target512 has unsupported geometry");
    } else if constexpr (Implementation::kTarget576) {
        if (width == 576) {
            switch (heads) {
                case 32: return bindWidth<Implementation, 32>(width);
                case 64: return bindWidth<Implementation, 64>(width);
            }
        }
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured target576 has unsupported geometry");
    } else {
        switch (heads) {
            case 8: return bindWidth<Implementation, 8>(width);
            case 16: return bindWidth<Implementation, 16>(width);
            case 32: return bindWidth<Implementation, 32>(width);
            case 64: return bindWidth<Implementation, 64>(width);
            case 128: return bindWidth<Implementation, 128>(width);
            default: return bindWidth<Implementation, 0>(width);
        }
    }
}

// The kernel's tile covers at most this many query heads and reads whole
// 16-element head fragments.
constexpr std::uint64_t kMaxQueryHeads    = 128;
constexpr std::uint64_t kHeadDimAlignment = 16;

}  // namespace

template<class Implementation>
bool Bf16SparseAttnTargetBase<Implementation>::isApplicable(const SparseAttnTargetProblem& problem) {
    // A kernel that adds by atomics, in whatever order the warps finish, is not an option under
    // FTRAIN_FORCE_DETERMINISTIC.
    if ((Implementation::kLdsQ || Implementation::kGlobalQ) && problem.getRestrictions().force_deterministic) {
        return false;
    }
    // These kernels stage/cast vectors; element alignment alone is insufficient.
    if (((reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getKeyMemory())) &
         7) != 0) {
        return false;
    }
    if ((Implementation::kTarget512 || Implementation::kTarget576 || Implementation::kNativeSmallHeads ||
         Implementation::kPadded512) &&
        ((reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getKeyMemory())) &
         15) != 0) {
        return false;
    }

    if constexpr (Implementation::kNativeSmallHeads) {
        if (!problem.hasNativeSmallHeadsGeometry() ||
            !(problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")) {
            return false;
        }
    }

    if constexpr (Implementation::kPadded512) {
        if (!problem.hasNativePadded512Geometry() ||
            !(problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")) {
            return false;
        }
    }

    if constexpr (Implementation::kRing4 || Implementation::kRing5) {
        const auto rows    = problem.getQueryLength();
        const auto keys    = problem.getKeyLength();
        const bool covered = Implementation::kRing5
                                 ? rows >= 8192 && keys >= 65536
                                 : ((rows >= 8192 && keys < 49152) || (rows >= 4096 && rows < 8192 && keys >= 32768));
        if (problem.getBatch() != 1 || problem.getQueryHeads() != 64 || problem.getHeadDim() != 512 ||
            problem.getSelectionWidth() != 512 || !covered ||
            !(problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")) {
            return false;
        }
    }

    if (!(bf16SparseAttnTargetAlgorithmFits<Implementation>(static_cast<int>(problem.getQueryHeads()),
                                                            static_cast<int>(problem.getHeadDim())) &&
          (!Implementation::kTarget512 ||
           (problem.getBatch() == 1 && problem.getQueryLength() >= 1024 && problem.getHeadDim() == 512 &&
            (problem.getQueryHeads() == 64 || problem.getQueryHeads() == 128) &&
            (problem.getSelectionWidth() == 512 || problem.getSelectionWidth() == 1024 ||
             problem.getSelectionWidth() == 1152) &&
            problem.getKeyLength() * problem.getHeadDim() * 2 <= 2147483647ULL)) &&
          (!Implementation::kTarget576 ||
           (problem.hasNativeTarget576Geometry() &&
            (problem.hasFixedTarget576Geometry() ||
             (problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")))))) {
        return false;
    }

    if (problem.getBatch() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return false; }
    if (problem.getQueryDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getKeyDataType() != FTRAIN_DATA_TYPE_BF16) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getKeyMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getLseMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getTopkIndicesMemory()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getTargetMemory()) % alignof(float) != 0) {
        return false;
    }
    if (problem.getBatch() == 0 || problem.getQueryLength() == 0 || problem.getKeyLength() == 0) { return false; }
    if (problem.getQueryHeads() == 0 || problem.getQueryHeads() > kMaxQueryHeads) { return false; }
    if (problem.getHeadDim() == 0 || problem.getHeadDim() % kHeadDimAlignment != 0) { return false; }
    if (!bf16SparseAttnTargetSparseMmacSupported() ||
        !bf16SparseAttnTargetSparseMmacShmFits(static_cast<int>(problem.getQueryHeads()),
                                               static_cast<int>(problem.getHeadDim()),
                                               static_cast<int>(problem.getSelectionWidth()))) {
        return false;
    }
    return true;
}

template<class Implementation>
std::uint64_t Bf16SparseAttnTargetBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
Bf16SparseAttnTargetBase<Implementation>::Bf16SparseAttnTargetBase(const SparseAttnTargetProblem& problem) {
    q_                   = problem.getQueryMemory();
    k_                   = problem.getKeyMemory();
    lse_                 = static_cast<const float*>(problem.getLseMemory());
    topk_indices_        = static_cast<const int*>(problem.getTopkIndicesMemory());
    target_              = static_cast<float*>(problem.getTargetMemory());
    batch_               = static_cast<int>(problem.getBatch());
    query_length_        = static_cast<int>(problem.getQueryLength());
    key_length_          = static_cast<int>(problem.getKeyLength());
    query_heads_         = static_cast<int>(problem.getQueryHeads());
    head_dim_            = static_cast<int>(problem.getHeadDim());
    selection_width_     = static_cast<int>(problem.getSelectionWidth());
    softmax_scale_       = problem.getSoftmaxScale();
    launch_              = bindBf16SparseAttnTarget<Implementation>(head_dim_, query_heads_);
    topk_indices_global_ = problem.getTopkIndicesGlobal();
    workspace_bytes_     = 0;
    row_count_offset_    = workspace_bytes_;
    workspace_bytes_ += static_cast<std::uint64_t>(batch_) * static_cast<std::uint64_t>(query_length_) * sizeof(int);
    if constexpr (Implementation::kPadded512) {
        workspace_bytes_ += static_cast<std::uint64_t>(key_length_) * head_dim_ * sizeof(std::uint16_t) + 15;
    } else if constexpr (Implementation::kTarget576) {
        if (query_heads_ == 64 && (problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")) {
            workspace_bytes_ += static_cast<std::uint64_t>(key_length_) * head_dim_ * sizeof(std::uint16_t) + 15;
        }
    }
}

template<class Implementation>
void Bf16SparseAttnTargetBase<Implementation>::execute([[maybe_unused]] void* workspace, uint64_t,
                                                       hipStream_t stream) const {
    int* const row_count       = reinterpret_cast<int*>(static_cast<unsigned char*>(workspace) + row_count_offset_);
    const auto row_count_bytes = static_cast<std::uint64_t>(batch_) * query_length_ * sizeof(int);
    bf16SparseAttnTargetZeroWorkspace(stream, row_count, row_count_bytes);
    void* private_k = nullptr;
    if constexpr (Implementation::kTarget576 || Implementation::kPadded512) {
        if (workspace_bytes_ > row_count_offset_ + row_count_bytes) {
            const auto unaligned = reinterpret_cast<std::uintptr_t>(row_count) + row_count_bytes;
            private_k            = reinterpret_cast<void*>((unaligned + 15) & ~std::uintptr_t{15});
        }
    }
    const bool launched = launch_(stream,
                                  q_,
                                  k_,
                                  lse_,
                                  topk_indices_,
                                  target_,
                                  row_count,
                                  batch_,
                                  query_length_,
                                  key_length_,
                                  query_heads_,
                                  head_dim_,
                                  selection_width_,
                                  softmax_scale_,
                                  topk_indices_global_,
                                  private_k);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "SparseAttnTarget kernel rejected a shape its applicability check accepted");
    }
}

template class Bf16SparseAttnTargetBase<Bf16SparseAttnTarget>;
template class Bf16SparseAttnTargetBase<Bf16SparseAttnTargetGlobalQ>;
template class Bf16SparseAttnTargetBase<Bf16SparseAttnTargetTarget512>;
template class Bf16SparseAttnTargetBase<Bf16SparseAttnTargetTarget512Ring5>;
template class Bf16SparseAttnTargetBase<Bf16SparseAttnTargetTarget512Ring4>;
template class Bf16SparseAttnTargetBase<Bf16SparseAttnTargetTarget576>;
template class Bf16SparseAttnTargetBase<Bf16SparseAttnTargetNativeSmallHeads>;
template class Bf16SparseAttnTargetBase<Bf16SparseAttnTargetTarget512Padded>;
}  // namespace dsa
}  // namespace ftrain
