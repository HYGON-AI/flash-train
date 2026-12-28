// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/sinkhorn_fwd/fp16_sinkhorn_fwd.hpp"

namespace ftrain {
namespace mhc {
namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation, int SIZE>
Fp16SinkhornFwdLaunch bindIterations(int iterations) {
    switch (iterations) {
        case 3: return &launchFp16SinkhornFwd<Implementation, SIZE, 3>;
        case 5: return &launchFp16SinkhornFwd<Implementation, SIZE, 5>;
        case 7: return &launchFp16SinkhornFwd<Implementation, SIZE, 7>;
        case 10: return &launchFp16SinkhornFwd<Implementation, SIZE, 10>;
        case 15: return &launchFp16SinkhornFwd<Implementation, SIZE, 15>;
        case 20: return &launchFp16SinkhornFwd<Implementation, SIZE, 20>;
        default: return &launchFp16SinkhornFwd<Implementation, SIZE, 0>;
    }
}

template<class Implementation>
Fp16SinkhornFwdLaunch bindFp16SinkhornFwd(int size, int iterations) {
    if constexpr (Implementation::kWave) {
        if (size == 4) return bindIterations<Implementation, 4>(iterations);
        return bindIterations<Implementation, 8>(iterations);
    } else {
        return &launchFp16SinkhornFwd<Implementation, 0, 0>;
    }
}

bool supportsShape(const SinkhornFwdProblem& problem) noexcept { return problem.getMatrixSize() <= 32; }

}  // namespace

template<class Implementation>
bool Fp16SinkhornFwdBase<Implementation>::isApplicable(const SinkhornFwdProblem& problem) {
    if (!(!Implementation::kWave || ((problem.getMatrixSize() == 4 || problem.getMatrixSize() == 8)))) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }
    if (!supportsShape(problem)) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_FP16) { return false; }
    if (problem.getLogitsDataType() != FTRAIN_DATA_TYPE_FP16 || problem.getOutputDataType() != FTRAIN_DATA_TYPE_FP16 ||
        problem.getMInitDataType() != FTRAIN_DATA_TYPE_FP32) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getLogitsMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getOutputMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getMInitMemory()) % alignof(float) != 0) {
        return false;
    }
    if (problem.hasEmptyOutput()) { return true; }
    return true;
}

template<class Implementation>
std::uint64_t Fp16SinkhornFwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return 0;
}

template<class Implementation>
Fp16SinkhornFwdBase<Implementation>::Fp16SinkhornFwdBase(const SinkhornFwdProblem& problem) {
    logits_         = problem.getLogitsMemory();
    output_         = problem.getOutputMemory();
    m_init_         = static_cast<float*>(problem.getMInitMemory());
    batch_          = static_cast<int>(problem.getBatch());
    matrix_size_    = static_cast<int>(problem.getMatrixSize());
    num_iterations_ = static_cast<int>(problem.getNumIterations());
    eps_            = problem.getEps();
    launch_         = bindFp16SinkhornFwd<Implementation>(matrix_size_, num_iterations_);
}

template<class Implementation>
void Fp16SinkhornFwdBase<Implementation>::execute(void*, uint64_t, hipStream_t stream) const {
    if (batch_ == 0) { return; }
    const bool launched = launch_(stream, logits_, output_, m_init_, batch_, matrix_size_, num_iterations_, eps_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "SinkhornFwd kernel rejected a shape its applicability check accepted");
    }
}

template class Fp16SinkhornFwdBase<Fp16SinkhornFwd>;
template class Fp16SinkhornFwdBase<Fp16SinkhornFwdWave>;
}  // namespace mhc
}  // namespace ftrain
