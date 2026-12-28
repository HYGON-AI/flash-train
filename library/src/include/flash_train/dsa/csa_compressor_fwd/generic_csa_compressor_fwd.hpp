// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_CSA_COMPRESSOR_FWD_GENERIC_CSA_COMPRESSOR_FWD_HPP_
#define FTRAIN_DSA_CSA_COMPRESSOR_FWD_GENERIC_CSA_COMPRESSOR_FWD_HPP_

#include <cstdint>

#include "flash_train/dsa/csa_compressor_fwd.hpp"

namespace ftrain {
namespace dsa {

// The CSA compressor forward for any problem the constructor takes: a plain kernel with a block to a
// compressed block, its threads to the head's columns, the window's softmax over its entries weighing
// their values into the output, in 64-bit offsets. A Plan takes it first, before the finds add theirs.
class GenericCSACompressorFwd final : public Primitive {
  public:
    static const char* name() { return "GenericCSACompressorFwd"; }

    // Takes every problem: the constructor has fixed every operand's dtype.
    static bool isApplicable(const CSACompressorFwdProblem& problem);

    explicit GenericCSACompressorFwd(const CSACompressorFwdProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const void* kv_;
    const void* score_;
    const float* ape_;
    const int* cu_seqlens_;
    const int* cu_seqlens_comp_;
    void* compressed_;
    uint64_t blocks_;
    uint64_t sequences_;
    uint64_t tokens_;
    uint64_t head_dim_;
    uint64_t width_;
    uint64_t ratio_;
    uint64_t coff_;
};

}  // namespace dsa
}  // namespace ftrain

#endif
