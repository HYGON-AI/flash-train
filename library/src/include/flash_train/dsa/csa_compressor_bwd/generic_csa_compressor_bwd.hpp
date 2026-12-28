// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_CSA_COMPRESSOR_BWD_GENERIC_CSA_COMPRESSOR_BWD_HPP_
#define FTRAIN_DSA_CSA_COMPRESSOR_BWD_GENERIC_CSA_COMPRESSOR_BWD_HPP_

#include <cstdint>

#include "flash_train/dsa/csa_compressor_bwd.hpp"

namespace ftrain {
namespace dsa {

// The CSA compressor backward for any problem the constructor takes: a plain kernel whose blocks take
// compressed blocks in groups, a lane to a block, walking each window twice for the gradients of the
// tokens' slots and for the position bias's, which a second kernel sums over the groups in their order;
// all in 64-bit offsets and bitwise reproducible. A Plan takes it first, before the finds add theirs.
class GenericCSACompressorBwd final : public Primitive {
  public:
    static const char* name() { return "GenericCSACompressorBwd"; }

    // Takes every problem: the constructor has fixed every operand's dtype.
    static bool isApplicable(const CSACompressorBwdProblem& problem);

    explicit GenericCSACompressorBwd(const CSACompressorBwdProblem& problem);

    // The bytes of workspace execute reads for the call.
    uint64_t getRequiredWorkspaceBytes() const override;

    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const void* kv_;
    const void* score_;
    const float* ape_;
    const int* cu_seqlens_;
    const int* cu_seqlens_comp_;
    const void* grad_compressed_;
    void* grad_kv_;
    void* grad_score_;
    float* grad_ape_;
    uint64_t blocks_;
    uint64_t groups_;
    uint64_t sequences_;
    uint64_t tokens_;
    uint64_t head_dim_;
    uint64_t width_;
    uint64_t ratio_;
    uint64_t coff_;
    uint64_t workspace_bytes_;
};

}  // namespace dsa
}  // namespace ftrain

#endif
