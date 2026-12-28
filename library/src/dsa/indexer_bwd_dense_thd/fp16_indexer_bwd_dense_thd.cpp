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
#include "flash_train/dsa/indexer_bwd_dense_thd/fp16_indexer_bwd_dense_thd.hpp"

// Device capability and shape applicability belong to host-side configuration.
namespace ftrain {
namespace dsa {
namespace {
static inline std::size_t dsa_shared_memory_limit() { return ftrain::currentDevice().shared_memory; }

static inline bool dsa_shared_memory_fits(size_t bytes) { return bytes <= dsa_shared_memory_limit(); }

static inline bool dense_mmac_supported() { return supportsArchitecture(ftrain::currentDevice().arch); }
}  // namespace

bool fp16IndexerBwdDenseThdLaunchFits(int heads, int width, int columns, int queries) {
    (void)heads;
    (void)queries;
    const std::size_t bytes =
        (16ULL * (width + 8) + 5 * 1024) * 2 + static_cast<std::size_t>(columns) * sizeof(float) + 256 * 4;
    return dsa_shared_memory_fits(bytes);
}

bool fp16IndexerBwdDenseThdDenseMmacSupported() { return dense_mmac_supported(); }

namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
Fp16IndexerBwdDenseThdLaunch bindFp16IndexerBwdDenseThd(int width) {
    switch (width) {
        case 16: return &launchFp16IndexerBwdDenseThd<16>;
        case 32: return &launchFp16IndexerBwdDenseThd<32>;
        case 48: return &launchFp16IndexerBwdDenseThd<48>;
        case 64: return &launchFp16IndexerBwdDenseThd<64>;
        case 80: return &launchFp16IndexerBwdDenseThd<80>;
        case 96: return &launchFp16IndexerBwdDenseThd<96>;
        case 112: return &launchFp16IndexerBwdDenseThd<112>;
        case 128: return &launchFp16IndexerBwdDenseThd<128>;
        default: FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured indexer width is not instantiated");
    }
}

constexpr std::uint64_t kCounterCount = 1;

}  // namespace

bool Fp16IndexerBwdDenseThd::isApplicable(const IndexerBwdDenseThdProblem& problem) {
    // A kernel that adds by atomics, in whatever order the warps finish, is not an option under
    // FTRAIN_FORCE_DETERMINISTIC.
    if (problem.getRestrictions().force_deterministic) { return false; }
    if (!false /* grad_loss is device memory by the C API's contract */) { return false; }
    // dsa_copy_as stages complete vectors, not just individual elements.
    if (((reinterpret_cast<std::uintptr_t>(problem.getIndexQMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getIndexKMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getDkMemory())) &
         15) != 0) {
        return false;
    }

    if (!problem.hasInt32Indexing()) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_FP16) { return false; }
    if (problem.getIndexQDataType() != FTRAIN_DATA_TYPE_FP16 || problem.getWeightsDataType() != FTRAIN_DATA_TYPE_FP16 ||
        problem.getIndexKDataType() != FTRAIN_DATA_TYPE_FP16 || problem.getDqDataType() != FTRAIN_DATA_TYPE_FP16 ||
        problem.getDwDataType() != FTRAIN_DATA_TYPE_FP16 || problem.getDkDataType() != FTRAIN_DATA_TYPE_FP16 ||
        problem.getGradLossDataType() != FTRAIN_DATA_TYPE_FP32) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getIndexQMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getWeightsMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getIndexKMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAttnScoreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAttnL1NormMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getIndexScoreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradIndexScoreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getIndexLseMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getCuSeqLensQMemory()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getCuSeqLensKMemory()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDqMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDwMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDkMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradLossMemory()) % alignof(float) != 0) {
        return false;
    }
    // nullptr selects zero causal offsets; only supplied offsets need address validation.
    if (problem.getCausalOffsetsMemory() != nullptr &&
        reinterpret_cast<std::uintptr_t>(problem.getCausalOffsetsMemory()) % alignof(std::int32_t) != 0) {
        return false;
    }
    if (!problem.isInPlace()) { return false; }
    if (problem.getTotalK() == 0 || problem.getTotalQ() == 0) { return false; }
    if (problem.getHeadDim() == 0 || problem.getHeadDim() > 128 || problem.getHeadDim() % 16 != 0) { return false; }
    if (problem.getHeads() == 0 || problem.getHeads() > 64) { return false; }
    if (!fp16IndexerBwdDenseThdDenseMmacSupported()) { return false; }
    if (!fp16IndexerBwdDenseThdLaunchFits(static_cast<int>(problem.getHeads()),
                                          static_cast<int>(problem.getHeadDim()),
                                          static_cast<int>(problem.getMaxSeqlenKv()),
                                          0)) {
        return false;
    }
    return true;
}

std::uint64_t Fp16IndexerBwdDenseThd::getRequiredWorkspaceBytes() const noexcept { return workspace_bytes_; }

Fp16IndexerBwdDenseThd::Fp16IndexerBwdDenseThd(const IndexerBwdDenseThdProblem& problem) {
    index_q_        = problem.getIndexQMemory();
    weights_        = problem.getWeightsMemory();
    index_k_        = problem.getIndexKMemory();
    attn_score_     = static_cast<const float*>(problem.getAttnScoreMemory());
    attn_l1norm_    = static_cast<const float*>(problem.getAttnL1NormMemory());
    index_lse_      = static_cast<const float*>(problem.getIndexLseMemory());
    cu_seqlens_q_   = static_cast<const int*>(problem.getCuSeqLensQMemory());
    cu_seqlens_k_   = static_cast<const int*>(problem.getCuSeqLensKMemory());
    causal_offsets_ = problem.getCausalOffsetsMemory() == nullptr
                          ? nullptr
                          : static_cast<const int*>(problem.getCausalOffsetsMemory());
    // The kernel reads the predictions and writes their gradient through one
    // buffer, which the Problem guarantees to be the same address.
    score_gradient_ = static_cast<float*>(problem.getGradIndexScoreMemory());
    dq_             = problem.getDqMemory();
    dw_             = problem.getDwMemory();
    dk_             = problem.getDkMemory();
    total_q_        = static_cast<int>(problem.getTotalQ());
    total_k_        = static_cast<int>(problem.getTotalK());
    max_seqlen_kv_  = static_cast<int>(problem.getMaxSeqlenKv());
    heads_          = static_cast<int>(problem.getHeads());
    head_dim_       = static_cast<int>(problem.getHeadDim());
    launch_         = bindFp16IndexerBwdDenseThd(head_dim_);
    num_sequences_  = static_cast<int>(problem.getNumSequences());
    ratio_          = static_cast<int>(problem.getRatio());
    sm_scale_       = problem.getSmScale();
    loss_coeff_     = problem.getLossCoeff();
    grad_loss_      = 0.0F;

    workspace_bytes_    = 0;
    dk_float_offset_    = workspace_bytes_;
    workspace_bytes_   += static_cast<std::uint64_t>(total_k_) * static_cast<std::uint64_t>(head_dim_) * sizeof(float);
    done_count_offset_  = workspace_bytes_;
    workspace_bytes_   += kCounterCount * sizeof(int);
}

void Fp16IndexerBwdDenseThd::execute(void* workspace, uint64_t, hipStream_t stream) const {
    float* const dk_float = reinterpret_cast<float*>(static_cast<unsigned char*>(workspace) + dk_float_offset_);
    int* const done_count = reinterpret_cast<int*>(static_cast<unsigned char*>(workspace) + done_count_offset_);
    const std::uint64_t dk_float_bytes =
        static_cast<std::uint64_t>(total_k_) * static_cast<std::uint64_t>(head_dim_) * sizeof(float);
    // The float accumulator and completion counter are adjacent in this layout.
    // Small resets share one kernel; large buffers retain the existing HIP memset path.
    if (workspace_bytes_ <= 1048576 + kCounterCount * sizeof(int)) {
        fp16IndexerBwdDenseThdZeroWorkspace(stream, dk_float, workspace_bytes_);
    } else {
        fp16IndexerBwdDenseThdZeroWorkspace(stream, dk_float, dk_float_bytes);
        fp16IndexerBwdDenseThdZeroWorkspace(stream, done_count, kCounterCount * sizeof(int));
    }

    const bool launched = launch_(stream,
                                  index_q_,
                                  weights_,
                                  index_k_,
                                  attn_score_,
                                  attn_l1norm_,
                                  score_gradient_,
                                  index_lse_,
                                  dq_,
                                  dw_,
                                  dk_,
                                  dk_float,
                                  done_count,
                                  cu_seqlens_q_,
                                  cu_seqlens_k_,
                                  causal_offsets_,
                                  total_q_,
                                  total_k_,
                                  max_seqlen_kv_,
                                  heads_,
                                  head_dim_,
                                  num_sequences_,
                                  ratio_,
                                  sm_scale_,
                                  loss_coeff_,
                                  grad_loss_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "IndexerBwdDenseThd kernel rejected a shape its applicability check accepted");
    }
}

}  // namespace dsa
}  // namespace ftrain
