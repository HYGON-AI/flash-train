// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_SINKHORN_BWD_GENERIC_SINKHORN_BWD_HPP_
#define FTRAIN_MHC_SINKHORN_BWD_GENERIC_SINKHORN_BWD_HPP_

#include <cstdint>

#include "flash_train/mhc/sinkhorn_bwd.hpp"

namespace ftrain {
namespace mhc {

// The Sinkhorn backward for any problem whose grad_output and m_init it can read: a block per matrix
// with the adjoint in shared memory, each iteration undone from the factors replayed off m_init, a
// thread per row or column, in FP32 and 64-bit offsets. A Plan takes it first, before the finds add
// theirs.
class GenericSinkhornBwd final : public Primitive {
  public:
    static const char* name() { return "GenericSinkhornBwd"; }

    // Whether grad_output and grad_logits are each in FP32, FP16 or BF16, and the adjoint matrix with
    // its factor vectors fits the block's shared memory.
    static bool isApplicable(const SinkhornBwdProblem& problem);

    explicit GenericSinkhornBwd(const SinkhornBwdProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const void* grad_output_;
    const float* m_init_;
    void* grad_logits_;
    FTrainDataType grad_output_type_;
    FTrainDataType grad_logits_type_;
    std::uint64_t batch_;
    std::uint64_t size_;
    std::uint64_t iterations_;
    float eps_;
};

}  // namespace mhc
}  // namespace ftrain

#endif
