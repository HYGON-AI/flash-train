// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_INDEXER_FWD_GENERIC_INDEXER_FWD_HPP_
#define FTRAIN_DSA_INDEXER_FWD_GENERIC_INDEXER_FWD_HPP_

#include <cstdint>

#include "flash_train/dsa/indexer_fwd.hpp"

namespace ftrain {
namespace dsa {

// The Indexer forward for any problem whose q, k and w it can read: a plain kernel with one wave
// per score, in 64-bit offsets. A Plan takes it first, before the finds add theirs.
class GenericIndexerFwd final : public Primitive {
  public:
    static const char* name() { return "GenericIndexerFwd"; }

    // Whether q, k and w are each in FP32, FP16 or BF16.
    static bool isApplicable(const IndexerFwdProblem& problem);

    explicit GenericIndexerFwd(const IndexerFwdProblem& problem);

    uint64_t getRequiredWorkspaceBytes() const override { return 0; }

    void execute(void*, uint64_t, hipStream_t stream) const override;

    const char* getName() const noexcept override { return name(); }

  private:
    const void* q_;
    const void* k_;
    const void* w_;
    float* scores_;
    uint64_t query_length_;
    uint64_t key_length_;
    uint64_t heads_;
    uint64_t head_dim_;
    uint64_t ratio_;
    float scale_;
    FTrainDataType query_type_;
    FTrainDataType key_type_;
    FTrainDataType weights_type_;
    uint64_t rows_;
};

}  // namespace dsa
}  // namespace ftrain

#endif
