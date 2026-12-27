// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_INDEXER_FWD_THD_BF16_INDEXER_FWD_THD_HPP_
#define FTRAIN_DSA_INDEXER_FWD_THD_BF16_INDEXER_FWD_THD_HPP_

#include <cstdint>

#include "flash_train/dsa/indexer_fwd_thd.hpp"

namespace ftrain {
namespace dsa {

inline constexpr int kBf16IndexerFwdThdTileColumns = 1024;

template<class Implementation>
bool bf16IndexerFwdThdLaunchFits(int heads, int width, int keys);

bool bf16IndexerFwdThdDenseMmacSupported();
using Bf16IndexerFwdThdLaunch = bool (*)(hipStream_t stream, const void* q, const void* k, const void* w, float* scores,
                                         const int* cu_seqlens_q, const int* cu_seqlens_kv, const int* q_causal_offsets,
                                         int total_q, int total_k, int max_seqlen_kv, int query_heads, int kv_heads,
                                         int head_dim, int num_sequences, int ratio, float sm_scale);
// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<class Implementation, int WIDTH, int HEADS>
bool launchBf16IndexerFwdThd(hipStream_t stream, const void* q, const void* k, const void* w, float* scores,
                             const int* cu_seqlens_q, const int* cu_seqlens_kv, const int* q_causal_offsets,
                             int total_q, int total_k, int max_seqlen_kv, int query_heads, int kv_heads, int head_dim,
                             int num_sequences, int ratio, float sm_scale);

// One dtype chain of the IndexerFwdThd family: the ported packed-batch MMAC
// indexer forward, no workspace.
template<class Implementation>
class Bf16IndexerFwdThdBase : public Primitive {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr bool kStaged     = false;
    static constexpr bool kTiled      = false;
    static constexpr bool kMultiQuery = false;
    static constexpr bool kTransposed = false;

    static const char* name() noexcept { return Implementation::kName; }

    static bool isApplicable(const IndexerFwdThdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Bf16IndexerFwdThdBase(const IndexerFwdThdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    Bf16IndexerFwdThdLaunch launch_ = nullptr;

    const void* q_             = nullptr;
    const void* k_             = nullptr;
    const void* w_             = nullptr;
    const int* cu_seqlens_q_   = nullptr;
    const int* cu_seqlens_kv_  = nullptr;
    const int* causal_offsets_ = nullptr;
    float* scores_             = nullptr;
    int total_q_               = 0;
    int total_k_               = 0;
    int max_seqlen_kv_         = 0;
    int query_heads_           = 0;
    int head_dim_              = 0;
    int num_sequences_         = 0;
    int ratio_                 = 0;
    float sm_scale_            = 0.0F;
};

class Bf16IndexerFwdThd final : public Bf16IndexerFwdThdBase<Bf16IndexerFwdThd> {
  public:
    using Bf16IndexerFwdThdBase<Bf16IndexerFwdThd>::Bf16IndexerFwdThdBase;
    static constexpr const char* kName = "Bf16IndexerFwdThd";
    static constexpr bool kStaged      = true;
};

class Bf16IndexerFwdThdTiled final : public Bf16IndexerFwdThdBase<Bf16IndexerFwdThdTiled> {
  public:
    using Bf16IndexerFwdThdBase<Bf16IndexerFwdThdTiled>::Bf16IndexerFwdThdBase;
    static constexpr const char* kName = "Bf16IndexerFwdThdTiled";
    static constexpr bool kStaged      = true;
    static constexpr bool kTiled       = true;
};

class Bf16IndexerFwdThdMultiQuery final : public Bf16IndexerFwdThdBase<Bf16IndexerFwdThdMultiQuery> {
  public:
    using Bf16IndexerFwdThdBase<Bf16IndexerFwdThdMultiQuery>::Bf16IndexerFwdThdBase;
    static constexpr const char* kName = "Bf16IndexerFwdThdMultiQuery";
    static constexpr bool kMultiQuery  = true;
};

class Bf16IndexerFwdThdTransposed final : public Bf16IndexerFwdThdBase<Bf16IndexerFwdThdTransposed> {
  public:
    using Bf16IndexerFwdThdBase<Bf16IndexerFwdThdTransposed>::Bf16IndexerFwdThdBase;
    static constexpr const char* kName = "Bf16IndexerFwdThdTransposed";
    static constexpr bool kTransposed  = true;
};

}  // namespace dsa
}  // namespace ftrain

#endif
