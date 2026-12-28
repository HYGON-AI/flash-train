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
#include "flash_train/dsa/sparse_attn_bwd/fp16_sparse_attn_bwd.hpp"

// Device capability and shape applicability belong to host-side configuration.
namespace ftrain {
namespace dsa {
namespace {
static inline std::size_t dsa_shared_memory_limit() { return ftrain::currentDevice().shared_memory; }

static inline bool dsa_shared_memory_fits(size_t bytes) { return bytes <= dsa_shared_memory_limit(); }

static inline bool sparse_mmac_supported() { return supportsArchitecture(ftrain::currentDevice().arch); }

static inline bool sparse_attn_fused_supported() { return sparse_mmac_supported(); }
}  // namespace

bool fp16SparseAttnBwdLaunchFits(int width, int columns) {
    if (width != 512 && width != 576) return false;
    return dsa_shared_memory_fits((16ULL * (width + 8) + 5120) * 2 + static_cast<std::size_t>(columns) * 4);
}

bool fp16SparseAttnBwdSparseAttnFusedSupported() { return sparse_attn_fused_supported(); }

namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
Fp16SparseAttnBwdLaunch bindFp16SparseAttnBwd(int width, int value_width) {
    if (value_width != width) return &launchFp16SparseAttnBwd<576, true>;
    if (width == 576) return &launchFp16SparseAttnBwd<576, false>;
    return &launchFp16SparseAttnBwd<512, false>;
}

bool supportsShape(const SparseAttnBwdProblem& problem) noexcept {
    return problem.getValueDim() == problem.getHeadDim() || problem.getValueDim() == 512;
}

constexpr std::uint64_t kMaxHeadDim      = 576;
constexpr std::uint64_t kCompactValueDim = 512;
// The completion counter plus the two internal dispatch counters the large-D
// variant reads and writes.
constexpr std::uint64_t kCounterCount = 3;

}  // namespace

bool Fp16SparseAttnBwd::isApplicable(const SparseAttnBwdProblem& problem) {
    // A kernel that adds by atomics, in whatever order the warps finish, is not an option under
    // FTRAIN_FORCE_DETERMINISTIC.
    if (problem.getRestrictions().force_deterministic) { return false; }
    // dsa_copy_as stages complete vectors, not just individual elements.
    if (((reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getKvMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getOutMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getDoutMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getDqMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getDkvMemory())) &
         15) != 0) {
        return false;
    }

    if (problem.getHeads() == 0) { return false; }

    if (!supportsShape(problem)) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_FP16) { return false; }
    if (problem.getQueryDataType() != FTRAIN_DATA_TYPE_FP16 || problem.getKvDataType() != FTRAIN_DATA_TYPE_FP16 ||
        problem.getOutDataType() != FTRAIN_DATA_TYPE_FP16 || problem.getDoutDataType() != FTRAIN_DATA_TYPE_FP16 ||
        problem.getDqDataType() != FTRAIN_DATA_TYPE_FP16 || problem.getDkvDataType() != FTRAIN_DATA_TYPE_FP16) {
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
    if (!fp16SparseAttnBwdSparseAttnFusedSupported()) { return false; }
    if (!fp16SparseAttnBwdLaunchFits(static_cast<int>(problem.getHeadDim()),
                                     static_cast<int>(problem.getSelectionWidth()))) {
        return false;
    }
    return true;
}

std::uint64_t Fp16SparseAttnBwd::getRequiredWorkspaceBytes() const noexcept { return workspace_bytes_; }

Fp16SparseAttnBwd::Fp16SparseAttnBwd(const SparseAttnBwdProblem& problem) {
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
    launch_          = bindFp16SparseAttnBwd(head_dim_, backward_width_);

    // Each scratch region contains four-byte elements, so adjacent regions
    // retain the required alignment without padding.
    workspace_bytes_   = 0;
    dkv_float_offset_  = workspace_bytes_;
    workspace_bytes_  += static_cast<std::uint64_t>(kv_tokens_) * static_cast<std::uint64_t>(head_dim_) * sizeof(float);
    done_count_offset_  = workspace_bytes_;
    workspace_bytes_   += kCounterCount * sizeof(int);
}

void Fp16SparseAttnBwd::execute(void* workspace, uint64_t, hipStream_t stream) const {
    float* const dkv_float = reinterpret_cast<float*>(static_cast<unsigned char*>(workspace) + dkv_float_offset_);
    int* const done_count  = reinterpret_cast<int*>(static_cast<unsigned char*>(workspace) + done_count_offset_);
    // The upstream launchers initialize dkv_float themselves (fused with
    // classification for fused2); do not add a redundant memset here.
    fp16SparseAttnBwdZeroWorkspace(stream, done_count, kCounterCount * sizeof(int));
    fp16SparseAttnBwdZeroWorkspace(stream, dsink_, static_cast<std::uint64_t>(heads_) * sizeof(float));

    const bool launched = launch_(stream,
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
                                  tokens_,
                                  heads_,
                                  head_dim_,
                                  backward_width_,
                                  kv_tokens_,
                                  selection_width_,
                                  softmax_scale_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "SparseAttnBwd kernel rejected a shape its applicability check accepted");
    }
}

}  // namespace dsa
}  // namespace ftrain
