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
#include "flash_train/dsa/sparse_attn_bwd/mixed_fp32_sparse_attn_bwd.hpp"

// Device capability and shape applicability belong to host-side configuration.
// Select the storage-conversion launch on the host.
namespace ftrain {
namespace dsa {
void castMixedFp32SparseAttnBwd(const void* source, void* destination, FTrainDataType source_type,
                                FTrainDataType destination_type, std::uint64_t elements, hipStream_t stream) {
    if (elements == 0) { return; }
    if (source_type == FTRAIN_DATA_TYPE_BF16 && destination_type == FTRAIN_DATA_TYPE_FP32) {
        launchMixedFp32SparseAttnBwdCastBf16ToFp32(source, destination, elements, stream);
    } else if (source_type == FTRAIN_DATA_TYPE_FP16 && destination_type == FTRAIN_DATA_TYPE_FP32) {
        launchMixedFp32SparseAttnBwdCastFp16ToFp32(source, destination, elements, stream);
    } else if (source_type == FTRAIN_DATA_TYPE_FP32 && destination_type == FTRAIN_DATA_TYPE_BF16) {
        launchMixedFp32SparseAttnBwdCastFp32ToBf16(source, destination, elements, stream);
    } else if (source_type == FTRAIN_DATA_TYPE_FP32 && destination_type == FTRAIN_DATA_TYPE_FP16) {
        launchMixedFp32SparseAttnBwdCastFp32ToFp16(source, destination, elements, stream);
    } else {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "unsupported mixed-storage conversion");
    }
}
}  // namespace dsa
}  // namespace ftrain

namespace ftrain {
namespace dsa {
namespace {
static inline std::size_t dsa_shared_memory_limit() { return ftrain::currentDevice().shared_memory; }

static inline bool dsa_shared_memory_fits(size_t bytes) { return bytes <= dsa_shared_memory_limit(); }

static inline bool sparse_mmac_supported() { return supportsArchitecture(ftrain::currentDevice().arch); }

static inline bool sparse_attn_fused_supported() { return sparse_mmac_supported(); }
}  // namespace

bool mixedFp32SparseAttnBwdLaunchFits(int width, int columns) {
    if (width != 512 && width != 576) return false;
    return dsa_shared_memory_fits((16ULL * (width + 10) + 4096) * sizeof(float) +
                                  static_cast<std::size_t>(columns) * 4);
}

bool mixedFp32SparseAttnBwdSparseAttnFusedSupported() { return sparse_attn_fused_supported(); }

namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
MixedFp32SparseAttnBwdLaunch bindMixedFp32SparseAttnBwd(int width, int value_width) {
    if (value_width != width) return &launchMixedFp32SparseAttnBwd<576, true>;
    if (width == 576) return &launchMixedFp32SparseAttnBwd<576, false>;
    return &launchMixedFp32SparseAttnBwd<512, false>;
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

bool MixedFp32SparseAttnBwd::isApplicable(const SparseAttnBwdProblem& problem) {
    // A kernel that adds by atomics, in whatever order the warps finish, is not an option under
    // FTRAIN_FORCE_DETERMINISTIC.
    if (problem.getRestrictions().force_deterministic) { return false; }
    if (problem.getHeads() == 0) { return false; }

    if (!supportsShape(problem)) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }

    if (problem.getKvDataType() == problem.getQueryDataType()) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_FP32) { return false; }
    if ((problem.getQueryDataType() != FTRAIN_DATA_TYPE_FP32 && problem.getQueryDataType() != FTRAIN_DATA_TYPE_FP16 &&
         problem.getQueryDataType() != FTRAIN_DATA_TYPE_BF16) ||
        (problem.getKvDataType() != FTRAIN_DATA_TYPE_FP32 && problem.getKvDataType() != FTRAIN_DATA_TYPE_FP16 &&
         problem.getKvDataType() != FTRAIN_DATA_TYPE_BF16) ||
        problem.getOutDataType() != problem.getQueryDataType() ||
        problem.getDoutDataType() != problem.getQueryDataType() ||
        problem.getDqDataType() != problem.getQueryDataType() || problem.getDkvDataType() != problem.getKvDataType()) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) %
                (problem.getQueryDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getKvMemory()) %
                (problem.getKvDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getOutMemory()) %
                (problem.getOutDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDoutMemory()) %
                (problem.getDoutDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getLseMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAttnSinkMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getTopkIndicesMemory()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDqMemory()) %
                (problem.getDqDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDkvMemory()) %
                (problem.getDkvDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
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
    if (!mixedFp32SparseAttnBwdSparseAttnFusedSupported()) { return false; }
    if (!mixedFp32SparseAttnBwdLaunchFits(static_cast<int>(problem.getHeadDim()),
                                          static_cast<int>(problem.getSelectionWidth()))) {
        return false;
    }

    // The kv that stays FP32 goes to the kernel's vector reads as they are.
    const std::uintptr_t vectors =
        problem.getKvDataType() == FTRAIN_DATA_TYPE_FP32 ? reinterpret_cast<std::uintptr_t>(problem.getKvMemory()) : 0;
    if (vectors % kDenseScoreVectorBytes != 0) { return false; }

    return true;
}

std::uint64_t MixedFp32SparseAttnBwd::getRequiredWorkspaceBytes() const noexcept { return workspace_bytes_; }

MixedFp32SparseAttnBwd::MixedFp32SparseAttnBwd(const SparseAttnBwdProblem& problem) {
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
    launch_          = bindMixedFp32SparseAttnBwd(head_dim_, backward_width_);

    // Each scratch region contains four-byte elements, so adjacent regions
    // retain the required alignment without padding.
    workspace_bytes_   = 0;
    dkv_float_offset_  = workspace_bytes_;
    workspace_bytes_  += static_cast<std::uint64_t>(kv_tokens_) * static_cast<std::uint64_t>(head_dim_) * sizeof(float);
    done_count_offset_  = workspace_bytes_;
    workspace_bytes_   += kCounterCount * sizeof(int);

    // Conversion buffers follow this implementation's FP32 kernel scratch.
    q_type_              = problem.getQueryDataType();
    q_elements_          = problem.getTokens() * problem.getHeads() * problem.getHeadDim();
    q_conversion_offset_ = workspace_bytes_;
    if (q_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += q_elements_ * sizeof(float); }
    kv_type_              = problem.getKvDataType();
    kv_elements_          = problem.getKvTokens() * problem.getHeadDim();
    kv_conversion_offset_ = workspace_bytes_;
    if (kv_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += kv_elements_ * sizeof(float); }
    out_type_              = problem.getOutDataType();
    out_elements_          = problem.getTokens() * problem.getHeads() * problem.getValueDim();
    out_conversion_offset_ = workspace_bytes_;
    if (out_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += out_elements_ * sizeof(float); }
    dout_type_              = problem.getDoutDataType();
    dout_elements_          = problem.getTokens() * problem.getHeads() * problem.getValueDim();
    dout_conversion_offset_ = workspace_bytes_;
    if (dout_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += dout_elements_ * sizeof(float); }
    dq_type_              = problem.getDqDataType();
    dq_elements_          = problem.getTokens() * problem.getHeads() * problem.getHeadDim();
    dq_conversion_offset_ = workspace_bytes_;
    if (dq_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += dq_elements_ * sizeof(float); }
    dkv_type_              = problem.getDkvDataType();
    dkv_elements_          = problem.getKvTokens() * problem.getHeadDim();
    dkv_conversion_offset_ = workspace_bytes_;
    if (dkv_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += dkv_elements_ * sizeof(float); }
    // The kernel reads the converted tensors in 16-byte vectors, and the caller's workspace is aligned only
    // as far as its allocator: a vector's worth of slack lines the first one up.
    workspace_bytes_ += kDenseScoreVectorBytes;
}

void MixedFp32SparseAttnBwd::execute(void* workspace, uint64_t, hipStream_t stream) const {
    // The converted tensors start at the workspace's next 16-byte boundary.
    unsigned char* const base = reinterpret_cast<unsigned char*>(
        (reinterpret_cast<std::uintptr_t>(workspace) + kDenseScoreVectorBytes - 1) & ~(kDenseScoreVectorBytes - 1));
    const void* q_compute = q_;
    if (q_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + q_conversion_offset_;
        castMixedFp32SparseAttnBwd(q_, converted, q_type_, FTRAIN_DATA_TYPE_FP32, q_elements_, stream);
        q_compute = converted;
    }
    const void* kv_compute = kv_;
    if (kv_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + kv_conversion_offset_;
        castMixedFp32SparseAttnBwd(kv_, converted, kv_type_, FTRAIN_DATA_TYPE_FP32, kv_elements_, stream);
        kv_compute = converted;
    }
    const void* out_compute = out_;
    if (out_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + out_conversion_offset_;
        castMixedFp32SparseAttnBwd(out_, converted, out_type_, FTRAIN_DATA_TYPE_FP32, out_elements_, stream);
        out_compute = converted;
    }
    const void* dout_compute = dout_;
    if (dout_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + dout_conversion_offset_;
        castMixedFp32SparseAttnBwd(dout_, converted, dout_type_, FTRAIN_DATA_TYPE_FP32, dout_elements_, stream);
        dout_compute = converted;
    }
    void* dq_compute = dq_;
    if (dq_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + dq_conversion_offset_;
        dq_compute      = converted;
    }
    void* dkv_compute = dkv_;
    if (dkv_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + dkv_conversion_offset_;
        dkv_compute     = converted;
    }

    float* const dkv_float = reinterpret_cast<float*>(base + dkv_float_offset_);
    int* const done_count  = reinterpret_cast<int*>(base + done_count_offset_);
    // The upstream launchers initialize dkv_float themselves (fused with
    // classification for fused2); do not add a redundant memset here.
    mixedFp32SparseAttnBwdZeroWorkspace(stream, done_count, kCounterCount * sizeof(int));
    mixedFp32SparseAttnBwdZeroWorkspace(stream, dsink_, static_cast<std::uint64_t>(heads_) * sizeof(float));

    const bool launched = launch_(stream,
                                  q_compute,
                                  kv_compute,
                                  out_compute,
                                  dout_compute,
                                  lse_,
                                  attn_sink_,
                                  topk_indices_,
                                  topk_length_,
                                  dq_compute,
                                  dkv_float,
                                  dsink_,
                                  dkv_compute,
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

    if (dq_type_ != FTRAIN_DATA_TYPE_FP32) {
        castMixedFp32SparseAttnBwd(dq_compute, dq_, FTRAIN_DATA_TYPE_FP32, dq_type_, dq_elements_, stream);
    }
    if (dkv_type_ != FTRAIN_DATA_TYPE_FP32) {
        castMixedFp32SparseAttnBwd(dkv_compute, dkv_, FTRAIN_DATA_TYPE_FP32, dkv_type_, dkv_elements_, stream);
    }
}

}  // namespace dsa
}  // namespace ftrain
