// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/sinkhorn_bwd/bf16_sinkhorn_bwd.hpp"

namespace ftrain {
namespace mhc {
namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation, int SIZE>
Bf16SinkhornBwdLaunch bindIterations(int iterations) {
    switch (iterations) {
        case 3: return &launchBf16SinkhornBwd<Implementation, SIZE, 3>;
        case 5: return &launchBf16SinkhornBwd<Implementation, SIZE, 5>;
        case 7: return &launchBf16SinkhornBwd<Implementation, SIZE, 7>;
        case 10: return &launchBf16SinkhornBwd<Implementation, SIZE, 10>;
        case 15: return &launchBf16SinkhornBwd<Implementation, SIZE, 15>;
        case 20: return &launchBf16SinkhornBwd<Implementation, SIZE, 20>;
        default: FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured Sinkhorn iteration count is not instantiated");
    }
}

template<class Implementation>
Bf16SinkhornBwdLaunch bindBf16SinkhornBwd(int size, int iterations) {
    if constexpr (Implementation::kWave) {
        if (size == 4) return bindIterations<Implementation, 4>(iterations);
        return bindIterations<Implementation, 8>(iterations);
    } else {
        return &launchBf16SinkhornBwd<Implementation, 0, 0>;
    }
}

bool supportsShape(const SinkhornBwdProblem& problem) noexcept {
    const auto size = problem.getMatrixSize();
    return size <= 32 && (size * size * 3 + size * 2 +
                          static_cast<std::uint64_t>(problem.getNumIterations()) * (2 * size + 2 * size * size)) *
                                 sizeof(float) <=
                             65536;
}

}  // namespace

template<class Implementation>
bool Bf16SinkhornBwdBase<Implementation>::isApplicable(const SinkhornBwdProblem& problem) {
    if (!(!Implementation::kWave || ((problem.getMatrixSize() == 4 || problem.getMatrixSize() == 8) &&
                                     (problem.getNumIterations() == 3 || problem.getNumIterations() == 5 ||
                                      problem.getNumIterations() == 7 || problem.getNumIterations() == 10 ||
                                      problem.getNumIterations() == 15 || problem.getNumIterations() == 20)))) {
        return false;
    }

    if (!problem.hasInt32Indexing()) { return false; }
    if (!supportsShape(problem)) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return false; }
    if (problem.getGradOutputDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getMInitDataType() != FTRAIN_DATA_TYPE_FP32 ||
        problem.getGradLogitsDataType() != FTRAIN_DATA_TYPE_BF16) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getGradOutputMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getMInitMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradLogitsMemory()) % alignof(std::uint16_t) != 0) {
        return false;
    }
    if (problem.hasEmptyOutput()) { return true; }
    return true;
}

template<class Implementation>
std::uint64_t Bf16SinkhornBwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return 0;
}

template<class Implementation>
Bf16SinkhornBwdBase<Implementation>::Bf16SinkhornBwdBase(const SinkhornBwdProblem& problem) {
    grad_output_    = problem.getGradOutputMemory();
    m_init_         = static_cast<const float*>(problem.getMInitMemory());
    grad_logits_    = problem.getGradLogitsMemory();
    batch_          = static_cast<int>(problem.getBatch());
    matrix_size_    = static_cast<int>(problem.getMatrixSize());
    num_iterations_ = static_cast<int>(problem.getNumIterations());
    eps_            = problem.getEps();
    launch_         = bindBf16SinkhornBwd<Implementation>(matrix_size_, num_iterations_);
}

template<class Implementation>
void Bf16SinkhornBwdBase<Implementation>::execute(void*, uint64_t, hipStream_t stream) const {
    if (batch_ == 0) { return; }
    const bool launched =
        launch_(stream, grad_output_, m_init_, grad_logits_, batch_, matrix_size_, num_iterations_, eps_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "SinkhornBwd kernel rejected a shape its applicability check accepted");
    }
}

template class Bf16SinkhornBwdBase<Bf16SinkhornBwd>;
template class Bf16SinkhornBwdBase<Bf16SinkhornBwdWave>;
}  // namespace mhc
}  // namespace ftrain
