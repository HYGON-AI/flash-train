// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/constraints.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>

#include <hip/hip_runtime_api.h>

#include "flash_train/error.hpp"
#include "flash_train/primitive/hygon/sparse_attn_fwd/bf16_sparse_attn_fwd.hpp"

// Device capability and shape applicability belong to host-side configuration.
namespace ftrain {
namespace sparse_attn_fwd {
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

}  // namespace sparse_attn_fwd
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
    return sparse_attn_fwd::supportsArchitecture(prop.gcnArchName);
}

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

bool isDsaSupportedDevice(FTrainDeviceId device) {
    hipDeviceProp_t props{};
    if (hipGetDeviceProperties(&props, static_cast<int>(device)) != hipSuccess) { return false; }
    return sparse_attn_fwd::supportsArchitecture(props.gcnArchName);
}

bool hasInt32Indexing(const SparseAttnFwdProblem& problem) noexcept {
    for (const auto* dims :
         {&problem.getQDims(), &problem.getKvDims(), &problem.getAttnSinkDims(), &problem.getTopkIndicesDims(),
          &problem.getTopkLengthDims(), &problem.getOutDims(), &problem.getLseDims(), &problem.getSoftmaxScaleDims()}) {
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

bool supportsValueWidth(const SparseAttnFwdProblem& problem) noexcept { return problem.getValueDim() == 512; }

// The fused forward stages Q/K head rows up to this width, and the value
// width is fixed by the kernel's d_v specialization.
constexpr std::uint64_t kMaxHeadDim = 576;
constexpr std::uint64_t kValueDim   = 512;

}  // namespace

template<class Implementation>
const char* Bf16SparseAttnFwdBase<Implementation>::getName() const noexcept {
    return Implementation::kName;
}

template<class Implementation>
std::unique_ptr<PrimitiveBase> Bf16SparseAttnFwdBase<Implementation>::clone() const {
    return std::make_unique<Implementation>(static_cast<const Implementation&>(*this));
}

template<class Implementation>
Result Bf16SparseAttnFwdBase<Implementation>::isApplicable(const SparseAttnFwdProblem& problem,
                                                           const Constraints& constraints) const {
    if constexpr (Implementation::kDuplicate576) {
        hipDeviceProp_t props{};
        if (hipGetDeviceProperties(&props, static_cast<int>(constraints.getDeviceId())) != hipSuccess ||
            !isDsaSupportedDevice(constraints.getDeviceId()) || problem.getHeads() != 64 || problem.getHeadDim() != 576 ||
            problem.getTokens() < 1024 || problem.getTokens() > static_cast<std::uint64_t>(props.maxGridSize[0]) ||
            (problem.getSelectionWidth() != 2048 && problem.getSelectionWidth() != 2051) ||
            problem.getKvTokens() == 0 || problem.getKvTokens() * 576 * 2 > 2147483647ULL) {
            return Result(FTRAIN_STATUS_UNSUPPORTED,
                          "D576 classifier requires supported architecture and bounded H64 grid");
        }
    }

    // These kernels stage/cast vectors; element alignment alone is insufficient.
    if (((reinterpret_cast<std::uintptr_t>(problem.getQAddress()) |
          reinterpret_cast<std::uintptr_t>(problem.getKvAddress()) |
          reinterpret_cast<std::uintptr_t>(problem.getOutAddress())) &
         15) != 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "MMAC vector operands require 16-byte alignment");
    }

    if (!Implementation::kFused && !isDsaSupportedDevice(constraints.getDeviceId())) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "MLA64 requires a supported DSA architecture");
    }

    const auto keys = problem.getSelectionWidth();
    const bool short_partial = problem.getHeadDim() == 512 && problem.getTokens() == 4096 &&
        (keys == 128 || keys == 160 || keys == 640) &&
        sparse_attn_fwd::isDeviceArch(constraints.getDeviceId(), {"gfx936", "gfx938"});
    const bool long_kpool = problem.getHeads() == 64 && problem.getHeadDim() == 512 && keys == 2560 &&
        problem.getTokens() == 8192 && problem.getKvTokens() == 8192 &&
        sparse_attn_fwd::isDeviceArch(constraints.getDeviceId(), {"gfx938"});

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
              problem.getSelectionWidth() == 256 && problem.getTopkLengthAddress() == nullptr)) ||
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
              problem.getSelectionWidth() == 256 && problem.getTopkLengthAddress() == nullptr &&
              problem.getTokens() % 128 == 0 &&
              problem.getKvTokens() == problem.getTokens() + problem.getTokens() / 128)))))) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "algorithm does not support this problem");
    }

    if (problem.getHeads() == 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "this implementation requires nonempty launch dimensions");
    }

    // The MLA64 CSA2 forward uses 64-bit offsets for query and output
    // rows. The descriptor limit for KV is checked in the shape test above.
    const bool wide_csa2 = Implementation::kMla64 && problem.getHeads() == 64 &&
        problem.getHeadDim() == 512 && problem.getSelectionWidth() == 640 &&
        problem.getTokens() <= 2147483647ULL - 255;
    if (!wide_csa2 && !hasInt32Indexing(problem)) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "kernel requires signed 32-bit indexing");
    }

    if (problem.getComputeType() != FTRAIN_NUMERIC_TYPE_BF16) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "compute type does not match this implementation");
    }
    if (problem.getQNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getKvNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getAttnSinkNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getTopkIndicesNumericType() != FTRAIN_NUMERIC_TYPE_INT32 ||
        problem.getTopkLengthNumericType() != FTRAIN_NUMERIC_TYPE_INT32 ||
        problem.getOutNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getLseNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getSoftmaxScaleNumericType() != FTRAIN_NUMERIC_TYPE_FP32) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand has an unsupported numeric type");
    }
    if (problem.getQIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getKvIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getAttnSinkIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getTopkIndicesIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getTopkLengthIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getOutIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getLseIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getSoftmaxScaleIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand is not continuously indexed");
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getQAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getKvAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAttnSinkAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getTopkIndicesAddress()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getOutAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getLseAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getSoftmaxScaleAddress()) % alignof(float) != 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand address is not aligned for its element type");
    }
    // nullptr selects the full top-k extent; only supplied lengths need address validation.
    if (problem.getTopkLengthAddress() != nullptr &&
        reinterpret_cast<std::uintptr_t>(problem.getTopkLengthAddress()) % alignof(std::int32_t) != 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an optional operand address is not aligned for its element type");
    }
    if (problem.getQAddress() == nullptr || problem.getKvAddress() == nullptr ||
        problem.getAttnSinkAddress() == nullptr || problem.getTopkIndicesAddress() == nullptr ||
        problem.getOutAddress() == nullptr || problem.getLseAddress() == nullptr ||
        problem.getSoftmaxScaleAddress() == nullptr) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "a required operand address is null");
    }
    if (!problem.hasNonEmptyInputs()) { return Result(FTRAIN_STATUS_UNSUPPORTED, "the request has no kernel work"); }
    if (!problem.hasSingleKvHead()) { return Result(FTRAIN_STATUS_UNSUPPORTED, "the kernel supports one KV head"); }
    if (problem.getHeadDim() < kValueDim || problem.getHeadDim() > kMaxHeadDim || problem.getHeadDim() % 16 != 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "Q/K head dimension is outside the kernel's staged width");
    }
    if (!supportsValueWidth(problem)) { return Result(FTRAIN_STATUS_UNSUPPORTED, "the value width must be 512"); }
    if (!problem.hasNonEmptySelection()) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "selection width must be positive");
    }
    if (!bf16SparseAttnFwdSparseAttnFusedSupported()) {
        return Result(FTRAIN_STATUS_UNSUPPORTED,
                      "the device does not expose the MMAC sparse-attention path this kernel needs");
    }
    if (!bf16SparseAttnFwdLaunchFits(static_cast<int>(problem.getHeadDim()),
                                     static_cast<int>(problem.getSelectionWidth()))) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "shape exceeds the instantiated kernel or shared-memory coverage");
    }
    return Result{};
}

const void* snapshotBf16SparseAttnKv(const Resources& resources, const void* kv,
                                    std::uint64_t workspace_bytes, std::uint64_t workspace_offset) {
    if (workspace_bytes == 0) return kv;
    const auto address = reinterpret_cast<std::uintptr_t>(resources.getWorkspace()) + workspace_offset;
    auto* snapshot = reinterpret_cast<void*>((address + 15) & ~std::uintptr_t{15});
    const auto status = hipMemcpyAsync(snapshot, kv, workspace_bytes - 15,
                                       hipMemcpyDeviceToDevice, resources.getStream());
    if (status != hipSuccess) {
        throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "Sparse attention K snapshot failed: %s",
                        hipGetErrorString(status));
    }
    return snapshot;
}

template<class Implementation>
std::uint64_t Bf16SparseAttnFwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    constexpr std::uint64_t flag_bytes = Implementation::kDuplicate576 ? 512 * sizeof(int) : 0;
    return flag_bytes + k_snapshot_workspace_bytes_;
}

template<class Implementation>
void Bf16SparseAttnFwdBase<Implementation>::configure(const SparseAttnFwdProblem& problem) {
    q_               = problem.getQAddress();
    kv_              = problem.getKvAddress();
    attn_sink_       = static_cast<const float*>(problem.getAttnSinkAddress());
    topk_indices_    = static_cast<const int*>(problem.getTopkIndicesAddress());
    topk_length_     = static_cast<const int*>(problem.getTopkLengthAddress());
    out_             = problem.getOutAddress();
    lse_             = static_cast<float*>(problem.getLseAddress());
    tokens_          = static_cast<int>(problem.getTokens());
    heads_           = static_cast<int>(problem.getHeads());
    head_dim_        = static_cast<int>(problem.getHeadDim());
    value_dim_       = static_cast<int>(problem.getValueDim());
    kv_tokens_       = static_cast<int>(problem.getKvTokens());
    selection_width_ = static_cast<int>(problem.getSelectionWidth());
    softmax_scale_   = *static_cast<const float*>(problem.getSoftmaxScaleAddress());
    k_snapshot_workspace_bytes_ = 0;
    const bool short_mla = (Implementation::kMla64 || Implementation::kMlaMasked) &&
        tokens_ < 1024 && (heads_ == 64 || heads_ == 128) &&
        (selection_width_ == 2048 || selection_width_ == 2051);
    bool long_csa = false;
    if constexpr (Implementation::kMla64) {
        const char* mode = std::getenv("USE_DETERMINISTIC");
        long_csa = tokens_ == 4096 && kv_tokens_ == 36992 && heads_ == 64 &&
            head_dim_ == 512 && value_dim_ == 512 && selection_width_ == 640 &&
            (!mode || std::strcmp(mode, "1") != 0);
    }
    if ((short_mla || Implementation::kDuplicate576 || long_csa) && sparse_attn_fwd::isDeviceArch(getCurrentDeviceId(), {"gfx936", "gfx938"})) {
        // Direct LDS gathering can overlap another call that reads the same K.
        k_snapshot_workspace_bytes_ = static_cast<std::uint64_t>(kv_tokens_) * head_dim_ * sizeof(std::uint16_t) + 15;
    }
    if constexpr (!Implementation::kDuplicate576) {
        launch_ = bindBf16SparseAttnFwd<Implementation>(head_dim_, selection_width_);
    }
}

template<class Implementation>
void Bf16SparseAttnFwdBase<Implementation>::executeImpl(const Resources& resources) {
    constexpr std::uint64_t flag_bytes = Implementation::kDuplicate576 ? 512 * sizeof(int) : 0;
    const auto* kv = snapshotBf16SparseAttnKv(resources, kv_, k_snapshot_workspace_bytes_, flag_bytes);
    bool launched;
    if constexpr (Implementation::kDuplicate576) {
        launched = launchBf16SparseAttnFwdDuplicate576(resources.getStream(), q_, kv, attn_sink_, topk_indices_,
                                                       topk_length_, out_, lse_, tokens_, kv_tokens_, selection_width_,
                                                       softmax_scale_, static_cast<int*>(resources.getWorkspace()));
    } else {
        launched = launch_(resources.getStream(), q_, kv, attn_sink_, topk_indices_, out_, lse_, topk_length_, tokens_,
                           heads_, head_dim_, value_dim_, kv_tokens_, selection_width_, softmax_scale_);
    }
    if (!launched) {
        throw Exception(FTRAIN_STATUS_INTERNAL_ERROR,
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
}  // namespace ftrain
