// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_THD_COMPRESSOR_COMPACT_FWD_GENERIC_THD_COMPRESSOR_COMPACT_FWD_HPP_
#define FTRAIN_DSA_THD_COMPRESSOR_COMPACT_FWD_GENERIC_THD_COMPRESSOR_COMPACT_FWD_HPP_

#include <cstdint>

#include "flash_train/dsa/thd_compressor_compact_fwd.hpp"

namespace ftrain {
namespace dsa {

// The THD compressor's compact forward for any problem the constructor takes: a plain kernel with one
// block to a compact row, which finds the row's source as develop's kernel does without its prefix,
// walking the sequences, and copies the row in 16-bit words. A Plan takes it first, before the finds
// add theirs.
class GenericThdCompressorCompactFwd final : public Primitive {
  public:
    static const char* name() { return "GenericThdCompressorCompactFwd"; }

    // Whether hidden is in FP32, FP16 or BF16.
    static bool isApplicable(const ThdCompressorCompactFwdProblem& problem);

    explicit GenericThdCompressorCompactFwd(const ThdCompressorCompactFwdProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const std::uint8_t* hidden_;
    const std::uint8_t* halo_;
    const int32_t* cu_seqlens_;
    std::uint8_t* compact_;
    int32_t* group_ids_;
    int32_t* positions_;
    int32_t* local_cu_;
    int32_t* local_cu_comp_;
    int32_t* global_cu_comp_;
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
