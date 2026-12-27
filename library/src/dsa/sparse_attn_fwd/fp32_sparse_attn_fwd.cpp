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
#include "flash_train/dsa/sparse_attn_fwd/fp32_sparse_attn_fwd.hpp"

// Device capability and shape applicability belong to host-side configuration.
namespace ftrain {
namespace dsa {
namespace {
static inline std::size_t dsa_shared_memory_limit() { return ftrain::currentDevice().shared_memory; }

static inline bool dsa_shared_memory_fits(size_t bytes) { return bytes <= dsa_shared_memory_limit(); }

static inline bool sparse_mmac_supported() { return supportsArchitecture(ftrain::currentDevice().arch); }

static inline bool sparse_attn_fused_supported() { return sparse_mmac_supported(); }
}  // namespace

bool fp32SparseAttnFwdLaunchFits(int width, int columns) {
    if (width != 512 && width != 576) return false;
    return dsa_shared_memory_fits((16ULL * (width + 10) + 1024) * 4 + static_cast<std::size_t>(columns) * 4);
}

bool fp32SparseAttnFwdSparseAttnFusedSupported() { return sparse_attn_fused_supported(); }

namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
Fp32SparseAttnFwdLaunch bindFp32SparseAttnFwd(int width) {
    if (width == 576) return &launchFp32SparseAttnFwd<576>;
    return &launchFp32SparseAttnFwd<512>;
}

bool supportsValueWidth(const SparseAttnFwdProblem& problem) noexcept { return problem.getValueDim() == 512; }

// The fused forward stages Q/K head rows up to this width, and the value
// width is fixed by the kernel's d_v specialization.
constexpr std::uint64_t kMaxHeadDim = 576;
constexpr std::uint64_t kValueDim   = 512;

}  // namespace

bool Fp32SparseAttnFwd::isApplicable(const SparseAttnFwdProblem& problem) {
    // dsa_copy_as stages complete vectors, not just individual elements.
    if (((reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getKvMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getOutMemory())) &
         15) != 0) {
        return false;
    }

    if (problem.getHeads() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_FP32) { return false; }
    if (problem.getQueryDataType() != FTRAIN_DATA_TYPE_FP32 || problem.getKvDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getOutDataType() != FTRAIN_DATA_TYPE_FP32) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getKvMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAttnSinkMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getTopkIndicesMemory()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getOutMemory()) % alignof(float) != 0 ||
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
    if (!fp32SparseAttnFwdSparseAttnFusedSupported()) { return false; }
    if (!fp32SparseAttnFwdLaunchFits(static_cast<int>(problem.getHeadDim()),
                                     static_cast<int>(problem.getSelectionWidth()))) {
        return false;
    }
    return true;
}

std::uint64_t Fp32SparseAttnFwd::getRequiredWorkspaceBytes() const noexcept { return 0; }

Fp32SparseAttnFwd::Fp32SparseAttnFwd(const SparseAttnFwdProblem& problem) {
    q_               = problem.getQueryMemory();
    kv_              = problem.getKvMemory();
    attn_sink_       = static_cast<const float*>(problem.getAttnSinkMemory());
    topk_indices_    = static_cast<const int*>(problem.getTopkIndicesMemory());
    topk_length_     = static_cast<const int*>(problem.getTopkLengthMemory());
    out_             = problem.getOutMemory();
    lse_             = static_cast<float*>(problem.getLseMemory());
    tokens_          = static_cast<int>(problem.getTokens());
    heads_           = static_cast<int>(problem.getHeads());
    head_dim_        = static_cast<int>(problem.getHeadDim());
    value_dim_       = static_cast<int>(problem.getValueDim());
    kv_tokens_       = static_cast<int>(problem.getKvTokens());
    selection_width_ = static_cast<int>(problem.getSelectionWidth());
    softmax_scale_   = problem.getSoftmaxScale();
    launch_          = bindFp32SparseAttnFwd(head_dim_);
}

void Fp32SparseAttnFwd::execute(void*, uint64_t, hipStream_t stream) const {
    const bool launched = launch_(stream,
                                  q_,
                                  kv_,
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
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "SparseAttnFwd kernel rejected a shape its applicability check accepted");
    }
}

}  // namespace dsa
}  // namespace ftrain
