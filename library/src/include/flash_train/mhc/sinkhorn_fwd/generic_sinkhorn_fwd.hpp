// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_SINKHORN_FWD_GENERIC_SINKHORN_FWD_HPP_
#define FTRAIN_MHC_SINKHORN_FWD_GENERIC_SINKHORN_FWD_HPP_

#include <cstdint>

#include "flash_train/mhc/sinkhorn_fwd.hpp"

namespace ftrain {
namespace mhc {

// The Sinkhorn forward for any problem whose logits, output and m_init it can read: a block per matrix
// running the iterations in m_init and restoring it, a thread per row or column, in FP32 and 64-bit
// offsets. A Plan takes it first, before the finds add theirs.
class GenericSinkhornFwd final : public Primitive {
  public:
    static const char* name() { return "GenericSinkhornFwd"; }

    // Whether logits and output are each in FP32, FP16 or BF16.
    static bool isApplicable(const SinkhornFwdProblem& problem);

    explicit GenericSinkhornFwd(const SinkhornFwdProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const void* logits_;
    void* output_;
    float* m_init_;
    FTrainDataType logits_type_;
    FTrainDataType output_type_;
    std::uint64_t batch_;
    std::uint64_t size_;
    std::uint64_t iterations_;
    float eps_;
};

}  // namespace mhc
}  // namespace ftrain

#endif
