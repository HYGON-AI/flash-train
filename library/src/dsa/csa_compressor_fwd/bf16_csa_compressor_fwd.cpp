// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/csa_compressor_fwd/bf16_csa_compressor_fwd.hpp"

namespace ftrain {
namespace dsa {
namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation>
Bf16CSACompressorFwdLaunch bindBf16CSACompressorFwd(int coff) {
    constexpr int capacity = Implementation::kCapacity;
    constexpr int dim      = Implementation::kDim;
    return coff == 2 ? &launchBf16CSACompressorFwd<Implementation, capacity, dim, true>
                     : &launchBf16CSACompressorFwd<Implementation, capacity, dim, false>;
}

bool supportsParameters(const CSACompressorFwdProblem& problem) noexcept {
    return (problem.getRatio() == 2 || problem.getRatio() == 4 || problem.getRatio() == 128) &&
           (problem.getCoff() == 1 || problem.getCoff() == 2);
}

}  // namespace

template<class Implementation>
bool Bf16CSACompressorFwdBase<Implementation>::isApplicable(const CSACompressorFwdProblem& problem) {
    if (!(Implementation::kSerial ||
          (Implementation::kCached && problem.getRatio() * problem.getCoff() <= Implementation::kCapacity) ||
          (Implementation::kTiled && problem.getRatio() * problem.getCoff() <= Implementation::kCapacity) ||
          ((Implementation::kR128 || Implementation::kR128WindowMajor) && problem.getRatio() == 128 &&
           (problem.getHeadDim() == 128 || problem.getHeadDim() == 512)))) {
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
        reinterpret_cast<std::uintptr_t>(problem.getCompressedMemory()) % alignof(std::uint16_t) != 0) {
        return false;
    }
    if (!supportsParameters(problem)) { return false; }
    // A zero-row request writes nothing; the caller reads the empty output
    // rather than a launch, matching the operator's upstream contract.
    if (problem.getTotalComp() == 0) { return true; }
    return true;
}

template<class Implementation>
std::uint64_t Bf16CSACompressorFwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return 0;
}

template<class Implementation>
Bf16CSACompressorFwdBase<Implementation>::Bf16CSACompressorFwdBase(const CSACompressorFwdProblem& problem) {
    kv_              = problem.getKvMemory();
    score_           = problem.getScoreMemory();
    ape_             = static_cast<const float*>(problem.getApeMemory());
    cu_seqlens_      = static_cast<const int*>(problem.getCuSeqLensMemory());
    cu_seqlens_comp_ = static_cast<const int*>(problem.getCuSeqLensCompMemory());
    compressed_      = problem.getCompressedMemory();
    total_comp_      = static_cast<int>(problem.getTotalComp());
    num_sequences_   = static_cast<int>(problem.getNumSequences());
    ratio_           = static_cast<int>(problem.getRatio());
    head_dim_        = static_cast<int>(problem.getHeadDim());
    coff_            = static_cast<int>(problem.getCoff());
    launch_          = bindBf16CSACompressorFwd<Implementation>(coff_);
    total_tokens_    = static_cast<int>(problem.getTotalTokens());
}

template<class Implementation>
void Bf16CSACompressorFwdBase<Implementation>::execute(void*, uint64_t, hipStream_t stream) const {
    if (total_comp_ == 0) { return; }
    const bool launched = launch_(stream,
                                  kv_,
                                  score_,
                                  ape_,
                                  cu_seqlens_,
                                  cu_seqlens_comp_,
                                  compressed_,
                                  total_comp_,
                                  num_sequences_,
                                  ratio_,
                                  head_dim_,
                                  coff_,
                                  total_tokens_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "CSACompressorFwd kernel rejected a shape its applicability check accepted");
    }
}

template class Bf16CSACompressorFwdBase<Bf16CSACompressorFwd>;
template class Bf16CSACompressorFwdBase<Bf16CSACompressorFwdCached>;
template class Bf16CSACompressorFwdBase<Bf16CSACompressorFwdTiled>;
template class Bf16CSACompressorFwdBase<Bf16CSACompressorFwdR128>;
template class Bf16CSACompressorFwdBase<Bf16CSACompressorFwdR128WindowMajor>;
template class Bf16CSACompressorFwdBase<Bf16CSACompressorFwdCachedCapacity2>;
template class Bf16CSACompressorFwdBase<Bf16CSACompressorFwdCachedCapacity8>;
template class Bf16CSACompressorFwdBase<Bf16CSACompressorFwdCachedCapacity16>;
template class Bf16CSACompressorFwdBase<Bf16CSACompressorFwdCachedCapacity32>;
template class Bf16CSACompressorFwdBase<Bf16CSACompressorFwdCachedCapacity64>;
template class Bf16CSACompressorFwdBase<Bf16CSACompressorFwdTiledCapacity128>;
template class Bf16CSACompressorFwdBase<Bf16CSACompressorFwdTiledCapacity160>;
template class Bf16CSACompressorFwdBase<Bf16CSACompressorFwdTiledCapacity256>;
template class Bf16CSACompressorFwdBase<Bf16CSACompressorFwdTiledCapacity256Dim16>;
template class Bf16CSACompressorFwdBase<Bf16CSACompressorFwdTiledCapacity256Dim8>;
template class Bf16CSACompressorFwdBase<Bf16CSACompressorFwdTiledCapacity256Dim4>;

}  // namespace dsa
}  // namespace ftrain
