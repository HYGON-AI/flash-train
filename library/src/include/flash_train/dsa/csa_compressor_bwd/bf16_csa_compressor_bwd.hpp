// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_CSA_COMPRESSOR_BWD_BF16_CSA_COMPRESSOR_BWD_HPP_
#define FTRAIN_DSA_CSA_COMPRESSOR_BWD_BF16_CSA_COMPRESSOR_BWD_HPP_

#include <cstdint>

#include "flash_train/dsa/csa_compressor_bwd.hpp"

namespace ftrain {
namespace dsa {

void bf16CSACompressorBwdZeroWorkspace(hipStream_t stream, void* memory, std::uint64_t bytes);
using Bf16CSACompressorBwdLaunch = bool (*)(hipStream_t stream, const void* kv, const void* score, const float* ape,
                                            const int* cu_seqlens, const int* cu_seqlens_comp,
                                            const void* grad_compressed, void* grad_kv, void* grad_score,
                                            float* grad_ape, int total_comp, int num_sequences, int ratio, int head_dim,
                                            int coff, int total_tokens);
inline int csaOrderedGroupSize(int ratio, int rows, int dim) noexcept {
    return (ratio == 2 || ratio == 4) && rows >= 64 && std::int64_t(rows) * ((dim + 127) / 128) >= 512 ? 4 : 1;
}

template<bool Overlap>
bool launchBf16CSACompressorBwdOrdered(hipStream_t stream, const void* kv, const void* score, const float* ape,
                                       const int* cu, const int* cuc, const void* go, void* gkv, void* gs, float* gape,
                                       float* partial, int rows, int num_sequences, int ratio, int dim,
                                       int total_tokens);

// Fixed launch implementations are defined and instantiated in the HIP translation unit.
template<class Implementation, int CAPACITY, int DIM, bool OVERLAP>
bool launchBf16CSACompressorBwd(hipStream_t stream, const void* kv, const void* score, const float* ape,
                                const int* cu_seqlens, const int* cu_seqlens_comp, const void* grad_compressed,
                                void* grad_kv, void* grad_score, float* grad_ape, int total_comp, int num_sequences,
                                int ratio, int head_dim, int coff, int total_tokens);

// The CSACompressorBwd Primitive: the ported fused gated-pooling backward.
//
// The kernel accumulates its outputs with atomics, so the launch owns them:
// executeImpl clears the key, score, and position-table gradients on the
// stream before the launch, which is what makes "never-consumed positions
// stay exact zero" true for the caller.
template<class Implementation>
class Bf16CSACompressorBwdBase : public Primitive {
  public:
    // Fixed primitive types select code at compile time; no runtime mode.
    static constexpr int kCapacity    = 1;
    static constexpr int kDim         = 16;
    static constexpr bool kSerial     = false;
    static constexpr bool kOrdered    = false;
    static constexpr bool kCached     = false;
    static constexpr bool kTiled      = false;
    static constexpr bool kR128       = false;
    static constexpr bool kR128Wide   = false;
    static constexpr bool kShortRows1 = false;
    static constexpr bool kShortRows4 = false;
    static constexpr int kShortRatio  = 4;

    static const char* name() noexcept { return Implementation::kName; }

    static bool isApplicable(const CSACompressorBwdProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Bf16CSACompressorBwdBase(const CSACompressorBwdProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    Bf16CSACompressorBwdLaunch launch_ = nullptr;

    const void* kv_                 = nullptr;
    const void* score_              = nullptr;
    const float* ape_               = nullptr;
    const int* cu_seqlens_          = nullptr;
    const int* cu_seqlens_comp_     = nullptr;
    const void* grad_compressed_    = nullptr;
    void* grad_kv_                  = nullptr;
    void* grad_score_               = nullptr;
    float* grad_ape_                = nullptr;
    std::uint64_t grad_kv_bytes_    = 0;
    std::uint64_t grad_score_bytes_ = 0;
    std::uint64_t grad_ape_bytes_   = 0;
    std::uint64_t workspace_bytes_  = 0;
    int total_comp_                 = 0;
    int num_sequences_              = 0;
    int ratio_                      = 0;
    int head_dim_                   = 0;
    int coff_                       = 0;
    int total_tokens_               = 0;
};

class Bf16CSACompressorBwd final : public Bf16CSACompressorBwdBase<Bf16CSACompressorBwd> {
  public:
    using Bf16CSACompressorBwdBase<Bf16CSACompressorBwd>::Bf16CSACompressorBwdBase;
    static constexpr const char* kName = "CSACompressorBwd";
    static constexpr bool kSerial      = true;
};

class Bf16CSACompressorBwdOrdered final : public Bf16CSACompressorBwdBase<Bf16CSACompressorBwdOrdered> {
  public:
    using Bf16CSACompressorBwdBase<Bf16CSACompressorBwdOrdered>::Bf16CSACompressorBwdBase;
    static constexpr const char* kName = "CSACompressorBwdOrdered";
    static constexpr bool kOrdered     = true;
};

class Bf16CSACompressorBwdCached final : public Bf16CSACompressorBwdBase<Bf16CSACompressorBwdCached> {
  public:
    using Bf16CSACompressorBwdBase<Bf16CSACompressorBwdCached>::Bf16CSACompressorBwdBase;
    static constexpr const char* kName = "CSACompressorBwdCached";
    static constexpr bool kCached      = true;
    static constexpr int kCapacity     = 4;
};

class Bf16CSACompressorBwdTiled final : public Bf16CSACompressorBwdBase<Bf16CSACompressorBwdTiled> {
  public:
    using Bf16CSACompressorBwdBase<Bf16CSACompressorBwdTiled>::Bf16CSACompressorBwdBase;
    static constexpr const char* kName = "CSACompressorBwdTiled";
    static constexpr bool kTiled       = true;
    static constexpr int kCapacity     = 64;
    static constexpr int kDim          = 32;
};

class Bf16CSACompressorBwdR128 final : public Bf16CSACompressorBwdBase<Bf16CSACompressorBwdR128> {
  public:
    using Bf16CSACompressorBwdBase<Bf16CSACompressorBwdR128>::Bf16CSACompressorBwdBase;
    static constexpr const char* kName = "CSACompressorBwdR128";
    static constexpr bool kR128        = true;
};

class Bf16CSACompressorBwdR128Wide final : public Bf16CSACompressorBwdBase<Bf16CSACompressorBwdR128Wide> {
  public:
    using Bf16CSACompressorBwdBase<Bf16CSACompressorBwdR128Wide>::Bf16CSACompressorBwdBase;
    static constexpr const char* kName = "CSACompressorBwdR128Wide";
    static constexpr bool kR128Wide    = true;
};

class Bf16CSACompressorBwdShortRows1 final : public Bf16CSACompressorBwdBase<Bf16CSACompressorBwdShortRows1> {
  public:
    using Bf16CSACompressorBwdBase<Bf16CSACompressorBwdShortRows1>::Bf16CSACompressorBwdBase;
    static constexpr const char* kName = "CSACompressorBwdShortRows1";
    static constexpr bool kShortRows1  = true;
};

class Bf16CSACompressorBwdShortRows4 final : public Bf16CSACompressorBwdBase<Bf16CSACompressorBwdShortRows4> {
  public:
    using Bf16CSACompressorBwdBase<Bf16CSACompressorBwdShortRows4>::Bf16CSACompressorBwdBase;
    static constexpr const char* kName = "CSACompressorBwdShortRows4";
    static constexpr bool kShortRows4  = true;
};

class Bf16CSACompressorBwdShortR2Rows4 final : public Bf16CSACompressorBwdBase<Bf16CSACompressorBwdShortR2Rows4> {
  public:
    using Bf16CSACompressorBwdBase<Bf16CSACompressorBwdShortR2Rows4>::Bf16CSACompressorBwdBase;
    static constexpr const char* kName = "CSACompressorBwdShortR2Rows4";
    static constexpr bool kShortRows4  = true;
    static constexpr int kShortRatio   = 2;
};

class Bf16CSACompressorBwdCachedCapacity8 final : public Bf16CSACompressorBwdBase<Bf16CSACompressorBwdCachedCapacity8> {
  public:
    using Bf16CSACompressorBwdBase<Bf16CSACompressorBwdCachedCapacity8>::Bf16CSACompressorBwdBase;
    static constexpr const char* kName = "CSACompressorBwdCachedCapacity8";
    static constexpr bool kCached      = true;
    static constexpr int kCapacity     = 8;
};

class Bf16CSACompressorBwdCachedCapacity2 final : public Bf16CSACompressorBwdBase<Bf16CSACompressorBwdCachedCapacity2> {
  public:
    using Bf16CSACompressorBwdBase<Bf16CSACompressorBwdCachedCapacity2>::Bf16CSACompressorBwdBase;
    static constexpr const char* kName = "CSACompressorBwdCachedCapacity2";
    static constexpr bool kCached      = true;
    static constexpr int kCapacity     = 2;
};

class Bf16CSACompressorBwdCachedCapacity16 final
    : public Bf16CSACompressorBwdBase<Bf16CSACompressorBwdCachedCapacity16> {
  public:
    using Bf16CSACompressorBwdBase<Bf16CSACompressorBwdCachedCapacity16>::Bf16CSACompressorBwdBase;
    static constexpr const char* kName = "CSACompressorBwdCachedCapacity16";
    static constexpr bool kCached      = true;
    static constexpr int kCapacity     = 16;
};

class Bf16CSACompressorBwdCachedCapacity32 final
    : public Bf16CSACompressorBwdBase<Bf16CSACompressorBwdCachedCapacity32> {
  public:
    using Bf16CSACompressorBwdBase<Bf16CSACompressorBwdCachedCapacity32>::Bf16CSACompressorBwdBase;
    static constexpr const char* kName = "CSACompressorBwdCachedCapacity32";
    static constexpr bool kCached      = true;
    static constexpr int kCapacity     = 32;
};

class Bf16CSACompressorBwdCachedCapacity64 final
    : public Bf16CSACompressorBwdBase<Bf16CSACompressorBwdCachedCapacity64> {
  public:
    using Bf16CSACompressorBwdBase<Bf16CSACompressorBwdCachedCapacity64>::Bf16CSACompressorBwdBase;
    static constexpr const char* kName = "CSACompressorBwdCachedCapacity64";
    static constexpr bool kCached      = true;
    static constexpr int kCapacity     = 64;
};

class Bf16CSACompressorBwdTiledCapacity128 final
    : public Bf16CSACompressorBwdBase<Bf16CSACompressorBwdTiledCapacity128> {
  public:
    using Bf16CSACompressorBwdBase<Bf16CSACompressorBwdTiledCapacity128>::Bf16CSACompressorBwdBase;
    static constexpr const char* kName = "CSACompressorBwdTiledCapacity128";
    static constexpr bool kTiled       = true;
    static constexpr int kCapacity     = 128;
    static constexpr int kDim          = 32;
};

class Bf16CSACompressorBwdTiledCapacity160 final
    : public Bf16CSACompressorBwdBase<Bf16CSACompressorBwdTiledCapacity160> {
  public:
    using Bf16CSACompressorBwdBase<Bf16CSACompressorBwdTiledCapacity160>::Bf16CSACompressorBwdBase;
    static constexpr const char* kName = "CSACompressorBwdTiledCapacity160";
    static constexpr bool kTiled       = true;
    static constexpr int kCapacity     = 160;
    static constexpr int kDim          = 32;
};

class Bf16CSACompressorBwdTiledCapacity256 final
    : public Bf16CSACompressorBwdBase<Bf16CSACompressorBwdTiledCapacity256> {
  public:
    using Bf16CSACompressorBwdBase<Bf16CSACompressorBwdTiledCapacity256>::Bf16CSACompressorBwdBase;
    static constexpr const char* kName = "CSACompressorBwdTiledCapacity256";
    static constexpr bool kTiled       = true;
    static constexpr int kCapacity     = 256;
    static constexpr int kDim          = 32;
};

class Bf16CSACompressorBwdTiledCapacity256Dim16 final
    : public Bf16CSACompressorBwdBase<Bf16CSACompressorBwdTiledCapacity256Dim16> {
  public:
    using Bf16CSACompressorBwdBase<Bf16CSACompressorBwdTiledCapacity256Dim16>::Bf16CSACompressorBwdBase;
    static constexpr const char* kName = "CSACompressorBwdTiledCapacity256Dim16";
    static constexpr bool kTiled       = true;
    static constexpr int kCapacity     = 256;
    static constexpr int kDim          = 16;
};

class Bf16CSACompressorBwdTiledCapacity256Dim8 final
    : public Bf16CSACompressorBwdBase<Bf16CSACompressorBwdTiledCapacity256Dim8> {
  public:
    using Bf16CSACompressorBwdBase<Bf16CSACompressorBwdTiledCapacity256Dim8>::Bf16CSACompressorBwdBase;
    static constexpr const char* kName = "CSACompressorBwdTiledCapacity256Dim8";
    static constexpr bool kTiled       = true;
    static constexpr int kCapacity     = 256;
    static constexpr int kDim          = 8;
};

class Bf16CSACompressorBwdTiledCapacity256Dim4 final
    : public Bf16CSACompressorBwdBase<Bf16CSACompressorBwdTiledCapacity256Dim4> {
  public:
    using Bf16CSACompressorBwdBase<Bf16CSACompressorBwdTiledCapacity256Dim4>::Bf16CSACompressorBwdBase;
    static constexpr const char* kName = "CSACompressorBwdTiledCapacity256Dim4";
    static constexpr bool kTiled       = true;
    static constexpr int kCapacity     = 256;
    static constexpr int kDim          = 4;
};

}  // namespace dsa
}  // namespace ftrain

#endif
