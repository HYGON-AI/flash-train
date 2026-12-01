// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>

#include <hip/hip_runtime_api.h>

#include "flash_train/error.hpp"
#include "flash_train/primitive/hygon/proj_rms_fwd/bf16_proj_rms_fwd.hpp"

// Device capability and shape applicability belong to host-side configuration.
namespace ftrain {
namespace proj_rms_fwd {
namespace {

std::string_view architectureName(std::string_view name) noexcept {
    return name.substr(0, name.find(':'));
}

}  // namespace

bool isDeviceArch(FTrainDeviceId device, std::initializer_list<std::string_view> targets) noexcept {
    hipDeviceProp_t properties{};
    if (hipGetDeviceProperties(&properties, static_cast<int>(device)) != hipSuccess) { return false; }
    const auto arch = architectureName(properties.gcnArchName);
    for (auto target : targets) {
        if (arch == target) { return true; }
    }
    return false;
}

}  // namespace proj_rms_fwd
namespace {
template<class Implementation>
static size_t proj_rms_fwd_workspace_bytes(int M, int N, int K, bool compute_h) {
    size_t bytes = 0;
    {
        const int n_tiles = (N + 15) / 16;
        const int split   = Implementation::kSplit;
        if (split > 1) {
            bytes = (size_t)split * M * (N + 1) * sizeof(float) + (size_t)((M + (64) - 1) / (64)) * sizeof(int);
        }
    }
    return bytes;
}
}  // namespace

template<class Implementation>
std::uint64_t bf16ProjRmsFwdWorkspaceBytes(int rows, int outputs, int reduction, bool compute_h) {
    return proj_rms_fwd_workspace_bytes<Implementation>(rows, outputs, reduction, compute_h);
}

namespace {

bool hasInt32Indexing(const ProjRmsFwdProblem& problem) noexcept {
    for (const auto* dims : {&problem.getXDims(), &problem.getWeightDims(), &problem.getProjDims(), &problem.getRDims(),
                             &problem.getEpsDims()}) {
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

}  // namespace

template<class Implementation>
const char* Bf16ProjRmsFwdBase<Implementation>::getName() const noexcept {
    return Implementation::kName;
}

template<class Implementation>
std::unique_ptr<PrimitiveBase> Bf16ProjRmsFwdBase<Implementation>::clone() const {
    return std::make_unique<Implementation>(static_cast<const Implementation&>(*this));
}

template<class Implementation>
Result Bf16ProjRmsFwdBase<Implementation>::isApplicable(const ProjRmsFwdProblem& problem,
                                                        const Constraints& constraints) const {
    if (!proj_rms_fwd::isDeviceArch(constraints.getDeviceId(), {"gfx936", "gfx938"})) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "MMAC primitive requires gfx936 or gfx938");
    }
    if constexpr (Implementation::kMaskedSplit) {
        if (!problem.requiresMaskedLoads() || !proj_rms_fwd::isDeviceArch(constraints.getDeviceId(), {"gfx938"}) ||
            problem.getReduction() < Implementation::kSplit * problem.getFragmentColumns()) {
            return Result(FTRAIN_STATUS_UNSUPPORTED, "Masked Split-K requires gfx938 and a fragment per split");
        }
    } else if constexpr (Implementation::kSplit > 1) {
        if (problem.requiresMaskedLoads() ||
            problem.getReduction() % (Implementation::kSplit * problem.getFragmentColumns()) != 0) {
            return Result(FTRAIN_STATUS_UNSUPPORTED, "Split-K requires aligned vector operands and full fragments");
        }
    }

    if (problem.getRows() == 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "this implementation requires nonempty rows");
    }

    if (!hasInt32Indexing(problem)) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "kernel requires signed 32-bit indexing");
    }
    // MMAC chunks round K up and form signed int indices within the padded tile.
    constexpr std::uint64_t chunk = 128;
    if (problem.getReduction() > std::numeric_limits<std::int32_t>::max() - (chunk - 1)) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "padded reduction exceeds signed 32-bit indexing");
    }
    if (problem.getOutputs() == 0 || problem.getOutputs() > 32 || problem.getReduction() == 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "shape exceeds this kernel implementation's tile limits");
    }

    if (problem.getComputeType() != FTRAIN_NUMERIC_TYPE_BF16) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "compute type does not match this implementation");
    }
    if (problem.getXNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getWeightNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getProjNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getRNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getEpsNumericType() != FTRAIN_NUMERIC_TYPE_FP32) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand has an unsupported numeric type");
    }
    if (problem.getXIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getWeightIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getProjIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getRIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getEpsIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand is not continuously indexed");
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getXAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getWeightAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getProjAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getRAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getEpsAddress()) % alignof(float) != 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand address is not aligned for its element type");
    }
    if (problem.getXAddress() == nullptr || problem.getWeightAddress() == nullptr ||
        problem.getProjAddress() == nullptr || problem.getRAddress() == nullptr || problem.getEpsAddress() == nullptr) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "a required operand address is null");
    }
    return Result{};
}

template<class Implementation>
std::uint64_t Bf16ProjRmsFwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
void Bf16ProjRmsFwdBase<Implementation>::configure(const ProjRmsFwdProblem& problem) {
    x_               = problem.getXAddress();
    weight_          = problem.getWeightAddress();
    proj_            = problem.getProjAddress();
    r_               = problem.getRAddress();
    rows_            = static_cast<int>(problem.getRows());
    outputs_         = static_cast<int>(problem.getOutputs());
    reduction_       = static_cast<int>(problem.getReduction());
    eps_             = problem.getEps();
    workspace_bytes_ = bf16ProjRmsFwdWorkspaceBytes<Implementation>(rows_, outputs_, reduction_, false);
}

template<class Implementation>
void Bf16ProjRmsFwdBase<Implementation>::executeImpl(const Resources& resources) {
    const bool launched = launchBf16ProjRmsFwd<Implementation>(resources.getStream(), x_, weight_, proj_, r_, rows_,
                                                               outputs_, reduction_, eps_, resources.getWorkspace());
    if (!launched) {
        throw Exception(FTRAIN_STATUS_INTERNAL_ERROR,
                        "ProjRmsForward kernel rejected a shape its applicability check accepted");
    }
}

template class Bf16ProjRmsFwdBase<Bf16ProjRmsFwd>;
template class Bf16ProjRmsFwdBase<Bf16ProjRmsFwdSplit2>;
template class Bf16ProjRmsFwdBase<Bf16ProjRmsFwdSplit4>;
template class Bf16ProjRmsFwdBase<Bf16ProjRmsFwdSplit8>;
template class Bf16ProjRmsFwdBase<Bf16ProjRmsFwdMaskedSplit<4>>;
template class Bf16ProjRmsFwdBase<Bf16ProjRmsFwdMaskedSplit<8>>;
template class Bf16ProjRmsFwdBase<Bf16ProjRmsFwdMaskedSplit<16>>;
}  // namespace ftrain
