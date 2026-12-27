// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_THD_COMPRESSOR_COMPACT_BWD_GENERIC_THD_COMPRESSOR_COMPACT_BWD_HPP_
#define FTRAIN_DSA_THD_COMPRESSOR_COMPACT_BWD_GENERIC_THD_COMPRESSOR_COMPACT_BWD_HPP_

#include <cstdint>

#include "flash_train/dsa/thd_compressor_compact_bwd.hpp"

namespace ftrain {
namespace dsa {

// The THD compressor's compact backward for any problem the constructor takes: a plain kernel with one
// block to a destination row, which finds the compact row holding its token as develop's kernel does
// without its parallel prefix, and copies the row in 16-bit words, zeros where there is none. A Plan
// takes it first, before the finds add theirs.
class GenericThdCompressorCompactBwd final : public Primitive {
  public:
    static const char* name() { return "GenericThdCompressorCompactBwd"; }

    // Whether grad_compact is in FP32, FP16 or BF16.
    static bool isApplicable(const ThdCompressorCompactBwdProblem& problem);

    explicit GenericThdCompressorCompactBwd(const ThdCompressorCompactBwdProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const std::uint8_t* grad_compact_;
    const int32_t* cu_seqlens_;
    std::uint8_t* grad_hidden_;
    std::uint8_t* grad_halo_;
    int num_sequences_;
    int global_start_;
    int local_rows_;
    int ratio_;
    int compressor_halo_;
    int halo_rows_;
    int capacity_;
    std::int64_t row_bytes_;
};

}  // namespace dsa
}  // namespace ftrain

#endif
