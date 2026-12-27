// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/csa_compressor_bwd/bf16_csa_compressor_bwd.hpp"

namespace ftrain {
namespace dsa {
namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation>
Bf16CSACompressorBwdLaunch bindBf16CSACompressorBwd(int coff) {
    constexpr int capacity = Implementation::kCapacity;
    constexpr int dim      = Implementation::kDim;
    return coff == 2 ? &launchBf16CSACompressorBwd<Implementation, capacity, dim, true>
                     : &launchBf16CSACompressorBwd<Implementation, capacity, dim, false>;
}

bool supportsParameters(const CSACompressorBwdProblem& problem) noexcept {
    return (problem.getRatio() == 2 || problem.getRatio() == 4 || problem.getRatio() == 128) &&
           (problem.getCoff() == 1 || problem.getCoff() == 2);
}

// Byte sizes of the accumulator outputs the launch owns.
std::uint64_t byteSize(std::uint64_t elements, std::uint64_t element_bytes) noexcept {
    return elements * element_bytes;
}

}  // namespace

template<class Implementation>
bool Bf16CSACompressorBwdBase<Implementation>::isApplicable(const CSACompressorBwdProblem& problem) {
    if (problem.usesOrderedBackward() != Implementation::kOrdered) { return false; }
    if (!(Implementation::kOrdered || Implementation::kSerial ||
          (Implementation::kCached && problem.getRatio() * problem.getCoff() <= Implementation::kCapacity) ||
          (Implementation::kTiled && problem.getRatio() * problem.getCoff() <= Implementation::kCapacity) ||
          (Implementation::kR128 && problem.getRatio() == 128 &&
           (problem.getHeadDim() == 128 || problem.getHeadDim() == 512)) ||
          (Implementation::kR128Wide && problem.getRatio() == 128 && problem.getHeadDim() == 512) ||
          ((Implementation::kShortRows1 || Implementation::kShortRows4) &&
           problem.getRatio() == Implementation::kShortRatio))) {
        return false;
    }

    // Padding rows in this kernel gather the first ratio tokens.
    if (problem.getTotalTokens() < static_cast<std::uint64_t>(problem.getRatio())) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return false; }
    if (!problem.hasInt32Indexing()) { return false; }
    if (reinterpret_cast<std::uintptr_t>(problem.getKvMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getScoreMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getApeMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getCuSeqLensMemory()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getCuSeqLensCompMemory()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradCompressedMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradKvMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradScoreMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradApeMemory()) % alignof(float) != 0) {
        return false;
    }
    if (!supportsParameters(problem)) { return false; }
    // A zero-row request still zeroes the accumulators but launches nothing.
    if (problem.getTotalCompressed() != 0 && problem.getGradCompressedMemory() == nullptr) { return false; }
    return true;
}

template<class Implementation>
std::uint64_t Bf16CSACompressorBwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
Bf16CSACompressorBwdBase<Implementation>::Bf16CSACompressorBwdBase(const CSACompressorBwdProblem& problem) {
    kv_              = problem.getKvMemory();
    score_           = problem.getScoreMemory();
    ape_             = static_cast<const float*>(problem.getApeMemory());
    cu_seqlens_      = static_cast<const int*>(problem.getCuSeqLensMemory());
    cu_seqlens_comp_ = static_cast<const int*>(problem.getCuSeqLensCompMemory());
    grad_compressed_ = problem.getGradCompressedMemory();
    grad_kv_         = problem.getGradKvMemory();
    grad_score_      = problem.getGradScoreMemory();
    grad_ape_        = static_cast<float*>(problem.getGradApeMemory());
    total_comp_      = static_cast<int>(problem.getTotalCompressed());
    num_sequences_   = static_cast<int>(problem.getNumSequences());
    ratio_           = static_cast<int>(problem.getRatio());
    head_dim_        = static_cast<int>(problem.getHeadDim());
    coff_            = static_cast<int>(problem.getCoff());
    if constexpr (!Implementation::kOrdered) launch_ = bindBf16CSACompressorBwd<Implementation>(coff_);
    total_tokens_             = static_cast<int>(problem.getTotalTokens());
    const std::uint64_t width = static_cast<std::uint64_t>(problem.getWidth());
    grad_kv_bytes_            = byteSize(static_cast<std::uint64_t>(total_tokens_) * width, 2);
    grad_score_bytes_         = grad_kv_bytes_;
    grad_ape_bytes_           = byteSize(static_cast<std::uint64_t>(problem.getRatio()) * width, sizeof(float));
    if constexpr (Implementation::kOrdered) {
        const int group  = csaOrderedGroupSize(ratio_, total_comp_, head_dim_);
        workspace_bytes_ = ((std::uint64_t(total_comp_) + group - 1) / group) * grad_ape_bytes_;
    }
}

template<class Implementation>
void Bf16CSACompressorBwdBase<Implementation>::execute([[maybe_unused]] void* workspace, uint64_t,
                                                       hipStream_t stream) const {
    // The accumulators start at exact zero: never-consumed positions must read
    // back as zero, and the atomic additions must not add into stale data.
    if (total_comp_ == 0) {
        bf16CSACompressorBwdZeroWorkspace(stream, grad_kv_, grad_kv_bytes_);
        bf16CSACompressorBwdZeroWorkspace(stream, grad_score_, grad_score_bytes_);
        bf16CSACompressorBwdZeroWorkspace(stream, grad_ape_, grad_ape_bytes_);
        return;
    }
    bool launched;
    if constexpr (Implementation::kOrdered) {
        const auto launch =
            coff_ == 2 ? launchBf16CSACompressorBwdOrdered<true> : launchBf16CSACompressorBwdOrdered<false>;
        launched = launch(stream,
                          kv_,
                          score_,
                          ape_,
                          cu_seqlens_,
                          cu_seqlens_comp_,
                          grad_compressed_,
                          grad_kv_,
                          grad_score_,
                          grad_ape_,
                          static_cast<float*>(workspace),
                          total_comp_,
                          num_sequences_,
                          ratio_,
                          head_dim_,
                          total_tokens_);
    } else {
        bf16CSACompressorBwdZeroWorkspace(stream, grad_ape_, grad_ape_bytes_);
        launched = launch_(stream,
                           kv_,
                           score_,
                           ape_,
                           cu_seqlens_,
                           cu_seqlens_comp_,
                           grad_compressed_,
                           grad_kv_,
                           grad_score_,
                           grad_ape_,
                           total_comp_,
                           num_sequences_,
                           ratio_,
                           head_dim_,
                           coff_,
                           total_tokens_);
    }
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "CSACompressorBwd kernel rejected a shape its applicability check accepted");
    }
}

template class Bf16CSACompressorBwdBase<Bf16CSACompressorBwd>;
template class Bf16CSACompressorBwdBase<Bf16CSACompressorBwdOrdered>;
template class Bf16CSACompressorBwdBase<Bf16CSACompressorBwdCached>;
template class Bf16CSACompressorBwdBase<Bf16CSACompressorBwdTiled>;
template class Bf16CSACompressorBwdBase<Bf16CSACompressorBwdR128>;
template class Bf16CSACompressorBwdBase<Bf16CSACompressorBwdR128Wide>;
template class Bf16CSACompressorBwdBase<Bf16CSACompressorBwdShortRows1>;
template class Bf16CSACompressorBwdBase<Bf16CSACompressorBwdShortRows4>;
template class Bf16CSACompressorBwdBase<Bf16CSACompressorBwdShortR2Rows4>;
template class Bf16CSACompressorBwdBase<Bf16CSACompressorBwdCachedCapacity2>;
template class Bf16CSACompressorBwdBase<Bf16CSACompressorBwdCachedCapacity8>;
template class Bf16CSACompressorBwdBase<Bf16CSACompressorBwdCachedCapacity16>;
template class Bf16CSACompressorBwdBase<Bf16CSACompressorBwdCachedCapacity32>;
template class Bf16CSACompressorBwdBase<Bf16CSACompressorBwdCachedCapacity64>;
template class Bf16CSACompressorBwdBase<Bf16CSACompressorBwdTiledCapacity128>;
template class Bf16CSACompressorBwdBase<Bf16CSACompressorBwdTiledCapacity160>;
template class Bf16CSACompressorBwdBase<Bf16CSACompressorBwdTiledCapacity256>;
template class Bf16CSACompressorBwdBase<Bf16CSACompressorBwdTiledCapacity256Dim16>;
template class Bf16CSACompressorBwdBase<Bf16CSACompressorBwdTiledCapacity256Dim8>;
template class Bf16CSACompressorBwdBase<Bf16CSACompressorBwdTiledCapacity256Dim4>;

}  // namespace dsa
}  // namespace ftrain
