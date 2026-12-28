// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/mmac_device.hpp"
#include "flash_train/dsa/sparse_indexer_predict/bf16_sparse_indexer_predict.hpp"

#if FTRAIN_DSA_SUPPORTED_DEVICE
#    include <du_mma.h>
#endif

namespace hip_dsa_numeric {
// Small counter/accumulator resets are cheaper as a stream-ordered kernel
// than a graph memcpy/memset node. Large or byte-aligned regions keep HIP's memset.
static __global__ void zero_workspace_words(uint32_t* memory, uint64_t words) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < words) memory[i] = 0;
}
static inline hipError_t zero_workspace(void* memory, uint64_t bytes, hipStream_t stream) {
    if (bytes == 0) return hipSuccess;
    if (bytes <= 65536 && bytes % 4 == 0 && (reinterpret_cast<uintptr_t>(memory) & 3) == 0) {
        hipLaunchKernelGGL(zero_workspace_words,
                           dim3((bytes + 1023) / 1024),
                           dim3(256),
                           0,
                           stream,
                           static_cast<uint32_t*>(memory),
                           bytes / 4);
        return hipGetLastError();
    }
    return hipMemsetAsync(memory, 0, bytes, stream);
}

}  // namespace hip_dsa_numeric
namespace hip_dsa_mla64 {
using bf = __hip_bfloat16;
#if FTRAIN_DSA_SUPPORTED_DEVICE
using namespace du::dumma;
using AF   = DUFragment<matrix_a, 16, 16, 16, bf, row_major>;
using BC   = DUFragment<matrix_b, 16, 16, 16, bf, col_major>;
using BR   = DUFragment<matrix_b, 16, 16, 16, bf, row_major>;
using CF   = DUFragment<accumulator, 16, 16, 16, float>;
using Desc = int __attribute__((ext_vector_type(4)));

__device__ __forceinline__ void bar() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }
__device__ __forceinline__ void waitn(int n) {
    if (n == 3) asm volatile("s_waitcnt vmcnt(3)" ::: "memory");
    if (n == 2) asm volatile("s_waitcnt vmcnt(2)" ::: "memory");
    if (n == 1) asm volatile("s_waitcnt vmcnt(1)" ::: "memory");
    if (n == 0) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    bar();
}
__device__ __forceinline__ void ld(Desc desc, int off, bf* dst) {
    asm volatile(
        "s_mov_b32 m0, %1\n\ts_nop 0\n\tbuffer_load_dwordx4 %0, %2, 0 " "offen lds" ::"v"(off),
        "s"((unsigned)(size_t)dst),
        "s"(desc)
        : "m0", "memory");
}
#endif
}  // namespace hip_dsa_mla64
namespace hip_dsa_reduce {

#if FTRAIN_DSA_SUPPORTED_DEVICE
using float4_acc = float __attribute__((ext_vector_type(4)));

// Architecture-specific call signatures come from DTK's du_mma.hpp.
// Use full FP32 operands;
// converting the partial sums to BF16 would change the normalization precision.
__device__ __forceinline__ float4_acc mmac_sum(float a, float b) {
#    if defined(__gfx938__)
    return __builtin_hcu_mmac_16x16x4_f32_vstep_lts(a, b, float4_acc{0, 0, 0, 0}, 0, false);
#    else
    return __builtin_amdgcn_mmac_f32_16x16x4f32(a, b, float4_acc{0, 0, 0, 0});
#    endif
}
#endif

// All 64 lanes must participate. First, ones @ x reduces the four K groups
// for each of the 16 columns. Each lane sums columns {g,g+4,g+8,g+12}.
// Then partials @ ones reduces those four column groups and broadcasts the
// wave total. FP32 addition order differs from the shuffle tree.
__device__ __forceinline__ float sum_wave64(float x) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    const float4_acc columns = mmac_sum(1.0f, x);
    const float partial      = (columns[0] + columns[1]) + (columns[2] + columns[3]);
    return mmac_sum(partial, 1.0f)[0];
#else
#    pragma unroll
    for (int offset = 32; offset; offset >>= 1) x += __shfl_xor(x, offset, 64);
    return x;
#endif
}

// Requires a 256-thread block and four scratch floats that are no longer in
// use. Call uniformly; do not overwrite scratch until every lane consumes it.
__device__ __forceinline__ float sum_block256(float x, float* scratch) {
    const float wave_sum = sum_wave64(x);
    if ((threadIdx.x & 63) == 0) scratch[threadIdx.x >> 6] = wave_sum;
    __syncthreads();
    return (scratch[0] + scratch[1]) + (scratch[2] + scratch[3]);
}

}  // namespace hip_dsa_reduce

namespace hip_dsa_index_predict_single {
using namespace hip_dsa_mla64;
#if FTRAIN_DSA_SUPPORTED_DEVICE
using saf_f2 = float __attribute__((ext_vector_type(2)));
__device__ __forceinline__ saf_f2 saf_pk_mul(saf_f2 a, saf_f2 b) {
    saf_f2 c;
    asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(c) : "v"(a), "v"(b));
    return c;
}
__device__ __forceinline__ saf_f2 saf_pk_add(saf_f2 a, saf_f2 b) {
    saf_f2 c;
    asm volatile("v_pk_add_f32 %0, %1, %2" : "=v"(c) : "v"(a), "v"(b));
    return c;
}
__device__ __forceinline__ saf_f2 saf_pk_fma(saf_f2 a, saf_f2 b, saf_f2 c) {
    saf_f2 d;
    asm volatile("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c));
    return d;
}
__device__ __forceinline__ saf_f2 saf_exp_pair(saf_f2 x) {
#    pragma clang fp contract(off)
    const float hi = __uint_as_float(0x3fb8aa3bu), lo = __uint_as_float(0x32a5705fu);
    const saf_f2 y = saf_pk_mul(x, (saf_f2){hi, hi});
    const saf_f2 n = {__builtin_rintf(y[0]), __builtin_rintf(y[1])};
    // First compensation retains scalar negate operands; packed negation would
    // cost two extra instructions. Pair the independent second FMA and finaladd.
    saf_f2 r       = {__builtin_fmaf(x[0], hi, -y[0]), __builtin_fmaf(x[1], hi, -y[1])};
    r              = saf_pk_fma(x, (saf_f2){lo, lo}, r);
    const saf_f2 f = saf_pk_add((saf_f2){y[0] - n[0], y[1] - n[1]}, r);
    saf_f2 z;
#    pragma unroll
    for (int i = 0; i < 2; i++) {
        int exponent;
        asm("v_cvt_i32_f32 %0, %1" : "=v"(exponent) : "v"(n[i]));
        float v = __builtin_amdgcn_ldexpf(__builtin_amdgcn_exp2f(f[i]), exponent);
        if (x[i] < __uint_as_float(0xc2ce8ed0u)) v = 0.f;
        if (x[i] > __uint_as_float(0x42b17218u)) v = INFINITY;
        z[i] = v;
    }
    return z;
}
// AITER Hygon hip_reduce.h uses row_ror:8 (0x128); warp_sort.h
// uses quad_perm 0xb1/0x4e and masked row_shl/shr:4 for exact XOR swaps.
// Compiler intrinsics retain dependency/hazard tracking. Reduction order
// stays XOR 8,4,2,1, and every floating-point addition is unchanged.
template<int MODE>
__device__ __forceinline__ float target_xor(float x, int off) {
    int bits = __builtin_bit_cast(int, x), y;
    if constexpr (MODE > 0) {
        if (off == 1) {
            y = __builtin_amdgcn_mov_dpp(bits, 0xb1, 0xf, 0xf, true);
            return __builtin_bit_cast(float, y);
        }
        if (off == 2) {
            y = __builtin_amdgcn_mov_dpp(bits, 0x4e, 0xf, 0xf, true);
            return __builtin_bit_cast(float, y);
        }
    }
    if constexpr (MODE == 2) {
        if (off == 8) {
            y = __builtin_amdgcn_mov_dpp(bits, 0x128, 0xf, 0xf, true);
            return __builtin_bit_cast(float, y);
        }
        if (off == 4) {
            y = __builtin_amdgcn_update_dpp(bits, bits, 0x104, 0xf, 0x5, true);
            y = __builtin_amdgcn_update_dpp(y, bits, 0x114, 0xf, 0xa, true);
            return __builtin_bit_cast(float, y);
        }
    }
    return __shfl_xor(x, off);
}

template<int H, int MODE, int NT = 256, bool WideGlobal = false, bool LongLocal = false, bool GlobalShared = false>
__global__ __launch_bounds__(NT, 1) void index_score(const bf* q, const bf* kv, const bf* weights, const int* idx,
                                                     float* out, float* denom, int T, int S, int K, int ratio,
                                                     float scale, const int* shared_groups = nullptr) {
    if (shared_groups && shared_groups[(blockIdx.x / T) * ((T + 3) / 4) + (blockIdx.x % T) / 4]) return;

    // H64 permits five resident CTAs with a 12 KiB ring; H128 is VGPR-limited.
    constexpr int D = 128;
    static_assert(!WideGlobal || (MODE == 3 && ((H == 32 && NT == 128) || (H == 64 && NT == 256))));
    static_assert(!LongLocal || (!WideGlobal && MODE == 3 && H == 64 && NT == 256));
#    if defined(__gfx936__)
    constexpr bool global_contract = WideGlobal || GlobalShared;
#    else
    constexpr bool global_contract = WideGlobal;
#    endif
    constexpr bool pipeline_wide_k = LongLocal || (WideGlobal && H == 64);
    constexpr int STAGES           = pipeline_wide_k ? 3 : 4;
    constexpr int ahead            = STAGES - 1;
    const int t = blockIdx.x, lane = threadIdx.x & 63, w = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6),
              r = lane & 15, g = lane >> 4, h = w * 16 + r, valid = MODE == 3 ? K : min((int(t % T) + 1) / ratio, S);
    constexpr int PH = H;

    kv += (size_t)(t / T) * S * D;
    __shared__ __align__(16) bf sm[STAGES * 2048];
    // The existing post-MMAC barrier retires all K readers before head sums.
    // The end-of-tile barrier retires sums readers before K staging resumes.
    float* sums                 = reinterpret_cast<float*>(sm);
    constexpr bool cache_scores = WideGlobal || LongLocal;
    __shared__ float cached_scores[cache_scores ? 512 : 1];
    float* row_scores           = cache_scores ? cached_scores : out + size_t(t) * K;
    const unsigned long long ka = (unsigned long long)kv;
    const Desc kd               = {(int)ka, (int)((ka >> 32) | 0x40000000u), (int)0x80000000u, 0x00020000};
    AF qf[((H + 63) / 64)][D / 16];
#    pragma unroll
    for (int hp = 0; hp < ((H + 63) / 64); hp++) {
        // Same aligned NN32 fragment pairing as attention forward.
        using QVec = unsigned int __attribute__((ext_vector_type(4)));
#    pragma unroll
        for (int j = 0; j < D / 32; j++) {
            QVec v = (H % 64 == 0 || h + hp * 64 < H)
                         ? *(const QVec*)(q + ((size_t)t * PH + h + hp * 64) * D + j * 32 + g * 8)
                         : QVec{0, 0, 0, 0};
            asm volatile("" : "+v"(v)::"memory");
            *(unsigned long long*)&qf[hp][j * 2].x[0]     = ((unsigned long long*)&v)[0];
            *(unsigned long long*)&qf[hp][j * 2 + 1].x[0] = ((unsigned long long*)&v)[1];
        }
    }
    float lse[((H + 63) / 64)];
#    pragma unroll
    for (int hp = 0; hp < ((H + 63) / 64); hp++)
        lse[hp] = (H % 64 == 0 || h + hp * 64 < H) ? (float)weights[(size_t)t * PH + h + hp * 64] : 0.f;
    float total = 0;
    for (int base = 0; base < valid; base += 64) {
        int pos = base + lane, ix = pos < valid ? (MODE == 3 ? idx[(size_t)t * K + pos] : pos) : -1;
        // Exact validity of this query tile; retain the separate K-gather index.
        const unsigned long long valid_mask = __ballot(ix >= 0 && ix < S);
        if (!valid_mask) {
            if (w == 0 && pos < valid) row_scores[pos] = -INFINITY;
            continue;
        }
        const int flat = lane * 8, unsw = flat ^ ((flat >> 6 & 7) << 3), row = w * 16 + unsw / 32, col = unsw % 32;
        // The tile's original lane-distributed indices also serve K gathering
        // and score masks, with no assumptions about other query rows.
        int key     = __shfl(ix, row);
        int key2    = __shfl(ix, row + 32);
        auto fetchk = [&](int j) {
            int off = (key >= 0 && key < S) ? key * (D * 2) + (j * 32 + col) * 2 : -1;
            ld(kd, off, sm + (j % STAGES) * 2048 + w * 512);
            if constexpr (NT == 128) {
                int off2 = (key2 >= 0 && key2 < S) ? key2 * (D * 2) + (j * 32 + col) * 2 : -1;
                ld(kd, off2, sm + (j % STAGES) * 2048 + (w + 2) * 512);
            }
        };
        // Lane-only swizzled offsets for the four 16-dim fragment groups.  They do
        // not depend on the K stage or the key, so compute them once and keep them
        // opaque: without that the backend rematerialises the whole swizzle chain
        // (~10 VALU ops) for every one of the 64 LDS reads per tile, and VALU is
        // this kernel's binding pipe (measured 91-94 % utilisation).
        const int lane_r = lane & 15, lane_g = lane >> 4;
        int frag_a[4];
#    pragma unroll
        for (int k = 0; k < 4; k++) {
            int a      = (k * 16 + lane_r) * 32 + lane_g * 8;
            a         ^= (a >> 6 & 7) << 3;
            frag_a[k]  = a;
        }
        asm volatile("" ::"v"(frag_a[0]), "v"(frag_a[1]), "v"(frag_a[2]), "v"(frag_a[3]) : "memory");
        CF sc[((H + 63) / 64)][4];
#    pragma unroll
        for (int k = 0; k < 4; k++) {
#    pragma unroll
            for (int hp = 0; hp < ((H + 63) / 64); hp++) du_fill_fragment(sc[hp][k], 0.f);
        }
#    pragma unroll
        for (int j = 0; j < (pipeline_wide_k ? ahead : STAGES); j++) fetchk(j);
#    pragma unroll
        for (int j = 0; j < D / 32; j++) {
            if constexpr (pipeline_wide_k) {
                waitn(min(ahead - 1, D / 32 - 1 - j));
                if (j + ahead < D / 32) fetchk(j + ahead);
            } else if (j == 0) {
                waitn(0);
            }
#    pragma unroll
            for (int k = 0; k < 4; k++) {
                using U4 = unsigned int __attribute__((ext_vector_type(4)));
                U4 v     = *(const U4*)(sm + (j % STAGES) * 2048 + frag_a[k]);
                BC b0, b1;
                *(unsigned long long*)&b0.x[0] = ((unsigned long long*)&v)[0];
                *(unsigned long long*)&b1.x[0] = ((unsigned long long*)&v)[1];
#    pragma unroll
                for (int hp = 0; hp < ((H + 63) / 64); hp++) {
                    du_mma_sync(sc[hp][k], qf[hp][j * 2], b0, sc[hp][k]);
                    du_mma_sync(sc[hp][k], qf[hp][j * 2 + 1], b1, sc[hp][k]);
                }
            }
        }

        bar();
#    pragma unroll
        for (int k = 0; k < 4; k++) {
#    pragma unroll
            for (int z = 0; z < 4; z += 2) {
                const unsigned valid16 = (unsigned)(valid_mask >> (k * 16));
                const bool ok0 = (valid16 >> (g + 4 * z)) & 1u, ok1 = (valid16 >> (g + 4 * (z + 1))) & 1u;
                saf_f2 v = {0.f, 0.f};
#    pragma unroll
                for (int hp = 0; hp < ((H + 63) / 64); hp++) {
                    const float x = sc[hp][k].x[z] * scale, y = sc[hp][k].x[z + 1] * scale;
                    // Match the global gather primitive's ReLU on NaN.
                    const float vx  = (x > 0 || (!global_contract && isnan(x))) ? x : 0.f;
                    const float vy  = (y > 0 || (!global_contract && isnan(y))) ? y : 0.f;
                    v[0]           += (ok0 && h + hp * 64 < H) ? vx * lse[hp] : 0.f;
                    v[1]           += (ok1 && h + hp * 64 < H) ? vy * lse[hp] : 0.f;
                }
#    pragma unroll
                for (int off = 8; off; off >>= 1) {
                    v = saf_pk_add(v, (saf_f2){target_xor<2>(v[0], off), target_xor<2>(v[1], off)});
                }
                if (r == 0) {
                    sums[w * 64 + k * 16 + g + 4 * z]       = v[0];
                    sums[w * 64 + k * 16 + g + 4 * (z + 1)] = v[1];
                }
            }
        }
        bar();
        if (w == 0 && pos < valid) {
            float v;
            if constexpr (NT == 256)
                v = sums[lane] + sums[64 + lane] + sums[128 + lane] + sums[192 + lane];
            else
                v = sums[lane] + sums[64 + lane];
            row_scores[pos]  = (ix >= 0 && ix < S) ? v : -INFINITY;
            total           += v;
        }
        bar();
    }
    for (int k = valid + threadIdx.x; k < K; k += NT) row_scores[k] = -INFINITY;
    if constexpr (MODE != 0) {
        bar();
        if (w == 0) {
            float mx = -INFINITY;
            for (int j = lane; j < valid; j += 64) mx = fmaxf(mx, row_scores[j]);
            for (int off = 32; off; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off));
            float sum = 0.f;
            for (int j = lane; j < valid; j += 64) {
                const float e  = global_contract && mx == -INFINITY ? 0.f : expf(row_scores[j] - mx);
                sum           += e;
                if constexpr (MODE == 3) row_scores[j] = e;
            }
            for (int off = 32; off; off >>= 1) sum += __shfl_xor(sum, off);
            if constexpr (MODE == 1) {
                if (lane == 0) denom[t] = valid ? mx + logf(sum) : -INFINITY;
            }
            if constexpr (MODE == 3) {
                if constexpr (global_contract) {
                    const float inv_sum = 1.f / (sum + 1e-30f);
                    for (int j = lane; j < K; j += 64) out[size_t(t) * K + j] = row_scores[j] * inv_sum;
                } else {
                    for (int j = lane; j < K; j += 64)
                        out[size_t(t) * K + j] = (idx[size_t(t) * K + j] < 0 || idx[size_t(t) * K + j] >= S)
                                                     ? 0.f
                                                     : (j < valid ? row_scores[j] : 0.f) / sum;
                }
            }
        }
    }
}

#    if defined(__gfx936__) || defined(__gfx938__)
// Each wave owns 32 keys and computes both 16-head groups. The two waves
// read and write disjoint LDS regions, so only wave-local waits are needed.
__global__ __launch_bounds__(128, 1) void index_score_wave_local(const bf* q, const bf* kv, const bf* weights,
                                                                 const int* indices, float* output, int S, float scale,
                                                                 const int* shared_groups) {
    constexpr int H = 32, D = 128, K = 2048, StripeSize = 1024;
    constexpr int WaveStageSize = 1024, WaveLdsSize = 4 * WaveStageSize;
    const int t = blockIdx.x;
#        if __clang_major__ >= 22 && (defined(__gfx938__) || defined(__gfx936__))
    if (shared_groups) {
        const int state = shared_groups[t / 4];
        if ((state & 1) || (state & 12) == 12) return;
    }
#        else
    if (shared_groups && shared_groups[t / 4]) return;
#        endif
    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int r = lane & 15, g = lane >> 4;
    const auto* const row_indices = indices + size_t(t) * K;
    auto* const row_scores        = output + size_t(t) * K;
    __shared__ __align__(16) bf sm[2 * WaveLdsSize];
    bf* const wave_lds          = sm + wave * WaveLdsSize;
    auto* const sums            = reinterpret_cast<float*>(wave_lds);
    const unsigned long long ka = (unsigned long long)kv;
    const Desc kd               = {(int)ka, (int)((ka >> 32) | 0x40000000u), (int)0x80000000u, 0x00020000};
    using U4                    = unsigned int __attribute__((ext_vector_type(4)));

    AF qf[2][D / 16];
    float weight[2];
#        pragma unroll
    for (int h_group = 0; h_group < 2; ++h_group) {
        const int h = h_group * 16 + r;
#        pragma unroll
        for (int j = 0; j < D / 32; ++j) {
            U4 value = *reinterpret_cast<const U4*>(q + (size_t(t) * H + h) * D + j * 32 + g * 8);
            asm volatile("" : "+v"(value)::"memory");
            *reinterpret_cast<unsigned long long*>(&qf[h_group][j * 2].x[0]) =
                reinterpret_cast<const unsigned long long*>(&value)[0];
            *reinterpret_cast<unsigned long long*>(&qf[h_group][j * 2 + 1].x[0]) =
                reinterpret_cast<const unsigned long long*>(&value)[1];
        }
        weight[h_group] = (float)weights[size_t(t) * H + h];
    }

    const int flat       = lane * 8;
    const int unswizzled = flat ^ ((flat >> 6 & 7) << 3);
    const int load_row = unswizzled / 32, load_col = unswizzled % 32;
    int frag_a[2];
#        pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        const int a  = (tile * 16 + r) * 32 + g * 8;
        frag_a[tile] = a ^ ((a >> 6 & 7) << 3);
    }
    asm volatile("" ::"v"(frag_a[0]), "v"(frag_a[1]) : "memory");

    const int stripe_start = blockIdx.y * StripeSize;
    for (int base = stripe_start; base < stripe_start + StripeSize; base += 64) {
        const int position        = base + wave * 32 + (lane & 31);
        const int index           = row_indices[position];
        const bool valid          = index >= 0 && index < S;
        const unsigned valid_mask = (unsigned)__ballot(valid);
        if (!valid_mask) {
            if (lane < 32) row_scores[position] = -INFINITY;
            continue;
        }

        const int key0     = __shfl(index, load_row);
        const int key1     = __shfl(index, load_row + 16);
        const int row_off0 = (key0 >= 0 && key0 < S) ? key0 * (D * 2) + load_col * 2 : -1;
        const int row_off1 = (key1 >= 0 && key1 < S) ? key1 * (D * 2) + load_col * 2 : -1;
#        pragma unroll
        for (int j = 0; j < D / 32; ++j) {
            ld(kd, row_off0 < 0 ? -1 : row_off0 + j * 64, wave_lds + j * WaveStageSize);
            ld(kd, row_off1 < 0 ? -1 : row_off1 + j * 64, wave_lds + j * WaveStageSize + 512);
        }
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");

        CF scores[2][2];
#        pragma unroll
        for (int h_group = 0; h_group < 2; ++h_group) {
#        pragma unroll
            for (int tile = 0; tile < 2; ++tile) du_fill_fragment(scores[h_group][tile], 0.f);
        }
#        pragma unroll
        for (int j = 0; j < D / 32; ++j) {
#        pragma unroll
            for (int tile = 0; tile < 2; ++tile) {
                const U4 value = *reinterpret_cast<const U4*>(wave_lds + j * WaveStageSize + frag_a[tile]);
                BC b0, b1;
                *reinterpret_cast<unsigned long long*>(&b0.x[0]) =
                    reinterpret_cast<const unsigned long long*>(&value)[0];
                *reinterpret_cast<unsigned long long*>(&b1.x[0]) =
                    reinterpret_cast<const unsigned long long*>(&value)[1];
#        pragma unroll
                for (int h_group = 0; h_group < 2; ++h_group) {
                    auto& score = scores[h_group][tile];
                    du_mma_sync(score, qf[h_group][j * 2], b0, score);
                    du_mma_sync(score, qf[h_group][j * 2 + 1], b1, score);
                }
            }
        }

#        pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
#        pragma unroll
            for (int z = 0; z < 4; z += 2) {
                const int slot0   = tile * 16 + g + 4 * z;
                const int slot1   = slot0 + 4;
                const bool valid0 = (valid_mask >> slot0) & 1u;
                const bool valid1 = (valid_mask >> slot1) & 1u;
                saf_f2 partial[2];
#        pragma unroll
                for (int h_group = 0; h_group < 2; ++h_group) {
                    auto& v         = partial[h_group];
                    v               = {0.f, 0.f};
                    const float x   = scores[h_group][tile].x[z] * scale;
                    const float y   = scores[h_group][tile].x[z + 1] * scale;
                    const float vx  = (x > 0 || isnan(x)) ? x : 0.f;
                    const float vy  = (y > 0 || isnan(y)) ? y : 0.f;
                    v[0]           += valid0 ? vx * weight[h_group] : 0.f;
                    v[1]           += valid1 ? vy * weight[h_group] : 0.f;
#        pragma unroll
                    for (int offset = 8; offset; offset >>= 1)
                        v = saf_pk_add(v, (saf_f2){target_xor<2>(v[0], offset), target_xor<2>(v[1], offset)});
                }
                const auto both_heads = saf_pk_add(partial[0], partial[1]);
                if (r == 0) {
                    sums[slot0] = both_heads[0];
                    sums[slot1] = both_heads[1];
                }
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        if (lane < 32) row_scores[position] = valid ? sums[lane] : -INFINITY;
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    }
}
#    else
__global__ void index_score_wave_local(const bf*, const bf*, const bf*, const int*, float*, int, float, const int*) {}
#    endif

#    if __clang_major__ >= 22
__global__ __launch_bounds__(512, 1) void index_score_bitmap_selected(const bf* q, const bf* kv, const bf* weights,
                                                                      const int* indices, float* output,
                                                                      int* shared_groups) {
#        if defined(__gfx938__) || defined(__gfx936__)
    constexpr int Heads = 32, Width = 128, Keys = 4096, Slots = 2048;
    constexpr int WaveSize = 64, Rows = 8, StageSize = 2048;
    const int group        = 511 - blockIdx.x;
    const int first_group  = group * 2;
    const int first_state  = shared_groups[first_group];
    const int second_state = shared_groups[first_group + 1];
    if (first_state && second_state) return;
    const int lane         = threadIdx.x & 63;
    const int wave         = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const bool needs_score = (wave < 4 ? first_state : second_state) == 0;
    const int head = lane & 15, fragment_group = lane >> 4;
    const int row          = group * Rows + wave;
    const int* row_indices = indices + size_t(row) * Slots;
    float* row_scores      = output + size_t(row) * Slots;

    __shared__ unsigned members[Rows][Keys / 32];
    __shared__ int limits[Rows];
    __shared__ __align__(16) bf staging[4 * StageSize];

    for (int word = lane; word < Keys / 32; word += WaveSize) members[wave][word] = 0;
    __syncthreads();
    int limit      = 0;
    bool duplicate = false;
    for (int slot = lane; needs_score && slot < Slots; slot += WaveSize) {
        const int key = row_indices[slot];
        if (key >= 0 && key < Keys) {
            const unsigned bit       = 1u << (key & 31);
            const unsigned previous  = atomicOr(&members[wave][key >> 5], bit);
            duplicate               |= (previous & bit) != 0;
            limit                    = max(limit, key + 1);
        }
    }
    for (int offset = 32; offset; offset >>= 1) limit = max(limit, __shfl_xor(limit, offset));
    const bool repeated = __any(duplicate);
    if (lane == 0) limits[wave] = repeated || !needs_score ? -1 : limit;
    __syncthreads();
    const bool first_ready  = (limits[0] | limits[1] | limits[2] | limits[3]) >= 0;
    const bool second_ready = (limits[4] | limits[5] | limits[6] | limits[7]) >= 0;
    if (!first_ready && !second_ready) return;
    const int first_limit  = max(max(limits[0], limits[1]), max(limits[2], limits[3]));
    const int second_limit = max(max(limits[4], limits[5]), max(limits[6], limits[7]));
    const int loop_limit   = max(first_ready ? first_limit : 0, second_ready ? second_limit : 0);
    const bool ready       = wave < 4 ? first_ready : second_ready;
    // Retire all reads before reusing limits for the final nonfinite flags.
    // Nonempty tiles already synchronize before that reuse.
    if (loop_limit == 0) __syncthreads();

    const unsigned long long address = reinterpret_cast<unsigned long long>(kv);
    const Desc descriptor = {(int)address, (int)((address >> 32) | 0x40000000u), (int)0x80000000u, 0x00020000};
    using U4              = unsigned int __attribute__((ext_vector_type(4)));
    BC query[2][Width / 16];
    float weight[2][4];
#            pragma unroll
    for (int hp = 0; hp < Heads / 16; ++hp) {
        const int h = head + hp * 16;
        const auto* vector_ptr =
            reinterpret_cast<const U4*>(q + (size_t(row) * Heads + h) * Width + fragment_group * 8);
        U4 v0 = vector_ptr[0], v1 = vector_ptr[4], v2 = vector_ptr[8], v3 = vector_ptr[12];
        asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3)::"memory");
        const U4 vectors[4] = {v0, v1, v2, v3};
#            pragma unroll
        for (int j = 0; j < 4; ++j) {
            *reinterpret_cast<unsigned long long*>(&query[hp][2 * j].x[0]) =
                reinterpret_cast<const unsigned long long*>(&vectors[j])[0];
            *reinterpret_cast<unsigned long long*>(&query[hp][2 * j + 1].x[0]) =
                reinterpret_cast<const unsigned long long*>(&vectors[j])[1];
        }
        const float local = (float)weights[size_t(row) * Heads + h];
#            pragma unroll
        for (int z = 0; z < 4; ++z) weight[hp][z] = __shfl(local, fragment_group + 4 * z);
    }
    const int flat       = lane * 8;
    const int unswizzled = flat ^ ((flat >> 6 & 7) << 3);
    const int load_row   = wave * 16 + unswizzled / 32;
    const int load_col   = unswizzled % 32;
    int fragments[4];
#            pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        const int offset = (tile * 16 + head) * 32 + fragment_group * 8;
        fragments[tile]  = offset ^ ((offset >> 6 & 7) << 3);
    }
    asm volatile("" ::"v"(fragments[0]), "v"(fragments[1]), "v"(fragments[2]), "v"(fragments[3]) : "memory");

    bool exceptional = false;
    unsigned written = 0;
    for (int base = 0; base < loop_limit; base += WaveSize) {
        if (wave < 4) {
            const int source = base + load_row;
#            pragma unroll
            for (int stage = 0; stage < 4; ++stage) {
                const int offset = source < loop_limit ? source * (Width * 2) + stage * 64 + load_col * 2 : -1;
                ld(descriptor, offset, staging + stage * StageSize + wave * 512);
            }
        }
        waitn(0);
        CF dots[2][4];
#            pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            du_fill_fragment(dots[0][tile], 0.f);
            du_fill_fragment(dots[1][tile], 0.f);
        }
#            pragma unroll
        for (int stage = 0; stage < 4; ++stage) {
#            pragma unroll
            for (int tile = 0; tile < 4; tile += 2) {
                AF packed[2][2];
#            pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const auto vec = *reinterpret_cast<const U4*>(staging + stage * StageSize + fragments[tile + pair]);
                    *reinterpret_cast<unsigned long long*>(&packed[pair][0].x[0]) =
                        reinterpret_cast<const unsigned long long*>(&vec)[0];
                    *reinterpret_cast<unsigned long long*>(&packed[pair][1].x[0]) =
                        reinterpret_cast<const unsigned long long*>(&vec)[1];
                }
#            pragma unroll
                for (int half = 0; half < 2; ++half)
#            pragma unroll
                    for (int pair = 0; pair < 2; ++pair)
#            pragma unroll
                        for (int hp = 0; hp < 2; ++hp)
                            du_mma_sync(dots[hp][tile + pair],
                                        packed[pair][half],
                                        query[hp][stage * 2 + half],
                                        dots[hp][tile + pair]);
            }
        }
        bar();
        float* sums = reinterpret_cast<float*>(staging) + wave * 512;
#            pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const int permuted_group = fragment_group ^ (head >> 3);
            const int key_offset     = (permuted_group >> 1) * 256 + (tile * 16 + head) * 4 + (permuted_group & 1) * 2;
            saf_f2 head_sums;
#            pragma unroll
            for (int hp = 0; hp < 2; ++hp) {
                saf_f2 a01, a23;
#            pragma unroll
                for (int z = 0; z < 2; ++z) {
                    const float a = dots[hp][tile].x[z], b = dots[hp][tile].x[z + 2];
                    a01[z] = (a > 0 || isnan(a)) ? a : 0.f;
                    a23[z] = (b > 0 || isnan(b)) ? b : 0.f;
                }
                const auto pair = saf_pk_add(saf_pk_mul(a01, (saf_f2){weight[hp][0], weight[hp][1]}),
                                             saf_pk_mul(a23, (saf_f2){weight[hp][2], weight[hp][3]}));
                head_sums[hp]   = pair[0] + pair[1];
            }
            *reinterpret_cast<saf_f2*>(sums + key_offset) = head_sums;
        }
        bar();
        const unsigned low  = __builtin_amdgcn_readfirstlane(members[wave][base >> 5]);
        const unsigned high = __builtin_amdgcn_readfirstlane(members[wave][(base >> 5) + 1]);
        const unsigned word = lane < 32 ? low : high;
        if (ready && (word & (1u << (lane & 31)))) {
            using Float4                = float __attribute__((ext_vector_type(4)));
            const auto p0               = *reinterpret_cast<const Float4*>(sums + lane * 4);
            const auto p1               = *reinterpret_cast<const Float4*>(sums + 256 + lane * 4);
            const auto even             = saf_pk_add((saf_f2){p0[0], p0[1]}, (saf_f2){p1[0], p1[1]});
            const auto odd              = saf_pk_add((saf_f2){p0[2], p0[3]}, (saf_f2){p1[2], p1[3]});
            const auto heads            = saf_pk_add(even, odd);
            const float score           = heads[0] + heads[1];
            const unsigned rank         = __builtin_amdgcn_mbcnt_hi(high, __builtin_amdgcn_mbcnt_lo(low, 0));
            exceptional                |= !isfinite(score);
            row_scores[written + rank]  = score;
        }
        written += __popc(low) + __popc(high);
        bar();
    }

    const bool nonfinite = __any(exceptional);
    if (lane == 0) limits[wave] = nonfinite;
    __syncthreads();
    if (threadIdx.x == 0) {
        if (first_ready && !(limits[0] | limits[1] | limits[2] | limits[3])) shared_groups[first_group] = 12;
        if (second_ready && !(limits[4] | limits[5] | limits[6] | limits[7])) shared_groups[first_group + 1] = 12;
    }

    {
        const bool normalize = ready && !(wave < 4 ? limits[0] | limits[1] | limits[2] | limits[3]
                                                   : limits[4] | limits[5] | limits[6] | limits[7]);
        int* offsets         = reinterpret_cast<int*>(staging) + wave * (Keys / 32);

        if (normalize) {
            const unsigned low  = __popc(members[wave][lane]);
            const unsigned high = __popc(members[wave][lane + 64]);
            unsigned low_prefix = low, high_prefix = high;
#            pragma unroll
            for (int shift = 1; shift < WaveSize; shift <<= 1) {
                const unsigned previous_low  = __shfl_up(low_prefix, shift);
                const unsigned previous_high = __shfl_up(high_prefix, shift);
                if (lane >= shift) {
                    low_prefix  += previous_low;
                    high_prefix += previous_high;
                }
            }
            offsets[lane]      = low_prefix - low;
            offsets[lane + 64] = __shfl(low_prefix, 63) + high_prefix - high;
        }
        // Both the rank table and the compact logits must be visible to the gather.
        waitn(0);

        float scores[Slots / WaveSize];
        unsigned valid = 0;
        float peak     = -INFINITY;
        if (normalize) {
#            pragma unroll
            for (int chunk = 0; chunk < Slots / WaveSize; ++chunk) {
                const int key = row_indices[lane + chunk * WaveSize];
                float score   = -INFINITY;
                if (key >= 0 && key < Keys) {
                    const int word        = key >> 5;
                    const unsigned lower  = (1u << (key & 31)) - 1;
                    score                 = row_scores[offsets[word] + __popc(members[wave][word] & lower)];
                    valid                |= 1u << chunk;
                }
                scores[chunk] = score;
                peak          = fmaxf(peak, score);
            }
        }
        // Every lane reads its logits before any original slot can be overwritten.
        waitn(0);

        if (normalize) {
#            pragma unroll
            for (int shift = 32; shift; shift >>= 1) peak = fmaxf(peak, __shfl_xor(peak, shift));
            float sum = 0.f;
#            pragma unroll
            for (int chunk = 0; chunk < Slots / WaveSize; ++chunk) {
                scores[chunk]  = expf(scores[chunk] - peak);
                sum           += scores[chunk];
            }
#            pragma unroll
            for (int shift = 32; shift; shift >>= 1) sum += __shfl_xor(sum, shift);
#            pragma unroll
            for (int chunk = 0; chunk < Slots / WaveSize; ++chunk) {
                row_scores[lane + chunk * WaveSize] = (valid & (1u << chunk)) ? scores[chunk] / sum : 0.f;
            }
        }
    }
#        endif
}
#    endif

// A stripe writes logits into the output rows, as in the original CTA.
// Reuse the original first-wave reduction order once all stripes complete.
// Each lane keeps its 32 positions in registers across both reductions.
__global__ __launch_bounds__(64) void normalize_striped_scores(const int* indices, float* output, int T, int S,
                                                               const int* shared_groups) {
    constexpr int K = 2048;

    const int row = blockIdx.x, lane = threadIdx.x;
#    if __clang_major__ >= 22 && (defined(__gfx938__) || defined(__gfx936__))
    if (shared_groups) {
        const int state = shared_groups[(row / T) * ((T + 3) / 4) + (row % T) / 4];
        if (state == 1 || state == 3 || state == 12) return;
    }
#    else
    if (shared_groups && shared_groups[(row / T) * ((T + 3) / 4) + (row % T) / 4]) return;
#    endif
    auto* const row_scores        = output + size_t(row) * K;
    const auto* const row_indices = indices + size_t(row) * K;

    float scores[K / 64];
    float peak = -INFINITY;
#    pragma unroll
    for (int slot = 0; slot < K / 64; ++slot) {
        scores[slot] = row_scores[lane + slot * 64];
        peak         = fmaxf(peak, scores[slot]);
    }
    for (int offset = 32; offset; offset >>= 1) peak = fmaxf(peak, __shfl_xor(peak, offset));

    float sum = 0.f;
#    pragma unroll
    for (int slot = 0; slot < K / 64; ++slot) {
        scores[slot]  = expf(scores[slot] - peak);
        sum          += scores[slot];
    }
    for (int offset = 32; offset; offset >>= 1) sum += __shfl_xor(sum, offset);

#    pragma unroll
    for (int slot = 0; slot < K / 64; ++slot) {
        const int position   = lane + slot * 64;
        const int index      = row_indices[position];
        row_scores[position] = (index < 0 || index >= S) ? 0.f : scores[slot] / sum;
    }
}

#else
__global__ void index_score_wave_local(const bf*, const bf*, const bf*, const int*, float*, int, float, const int*) {}
#    if __clang_major__ >= 22
__global__ void index_score_bitmap_selected(const bf*, const bf*, const bf*, const int*, float*, int*) {}
#    endif
template<int H, int MODE, int NT = 256, bool WideGlobal = false, bool LongLocal = false, bool GlobalShared = false>
__global__ void index_score(const bf*, const bf*, const bf*, const int*, float*, float*, int, int, int, int, float,
                            const int* = nullptr) {}
__global__ void normalize_striped_scores(const int*, float*, int, int, const int*) {}
#endif
}  // namespace hip_dsa_index_predict_single
// Q-hoisted, ring-buffered dense teacher score. Derived from validated target576.
namespace hip_dsa_index_predict_shared {
using namespace hip_dsa_mla64;
#if FTRAIN_DSA_SUPPORTED_DEVICE
using saf_f2 = float __attribute__((ext_vector_type(2)));
__device__ __forceinline__ saf_f2 saf_pk_mul(saf_f2 a, saf_f2 b) {
    saf_f2 c;
    asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(c) : "v"(a), "v"(b));
    return c;
}
__device__ __forceinline__ saf_f2 saf_pk_add(saf_f2 a, saf_f2 b) {
    saf_f2 c;
    asm volatile("v_pk_add_f32 %0, %1, %2" : "=v"(c) : "v"(a), "v"(b));
    return c;
}
__device__ __forceinline__ saf_f2 saf_pk_fma(saf_f2 a, saf_f2 b, saf_f2 c) {
    saf_f2 d;
    asm volatile("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c));
    return d;
}
__device__ __forceinline__ saf_f2 saf_exp_pair(saf_f2 x) {
#    pragma clang fp contract(off)
    const float hi = __uint_as_float(0x3fb8aa3bu), lo = __uint_as_float(0x32a5705fu);
    const saf_f2 y = saf_pk_mul(x, (saf_f2){hi, hi});
    const saf_f2 n = {__builtin_rintf(y[0]), __builtin_rintf(y[1])};
    // First compensation retains scalar negate operands; packed negation would
    // cost two extra instructions. Pair the independent second FMA and finaladd.
    saf_f2 r       = {__builtin_fmaf(x[0], hi, -y[0]), __builtin_fmaf(x[1], hi, -y[1])};
    r              = saf_pk_fma(x, (saf_f2){lo, lo}, r);
    const saf_f2 f = saf_pk_add((saf_f2){y[0] - n[0], y[1] - n[1]}, r);
    saf_f2 z;
#    pragma unroll
    for (int i = 0; i < 2; i++) {
        int exponent;
        asm("v_cvt_i32_f32 %0, %1" : "=v"(exponent) : "v"(n[i]));
        float v = __builtin_amdgcn_ldexpf(__builtin_amdgcn_exp2f(f[i]), exponent);
        if (x[i] < __uint_as_float(0xc2ce8ed0u)) v = 0.f;
        if (x[i] > __uint_as_float(0x42b17218u)) v = INFINITY;
        z[i] = v;
    }
    return z;
}
// AITER Hygon hip_reduce.h uses row_ror:8 (0x128); warp_sort.h
// uses quad_perm 0xb1/0x4e and masked row_shl/shr:4 for exact XOR swaps.
// Compiler intrinsics retain dependency/hazard tracking. Reduction order
// stays XOR 8,4,2,1, and every floating-point addition is unchanged.
template<int MODE>
__device__ __forceinline__ float target_xor(float x, int off) {
    int bits = __builtin_bit_cast(int, x), y;
    if constexpr (MODE > 0) {
        if (off == 1) {
            y = __builtin_amdgcn_mov_dpp(bits, 0xb1, 0xf, 0xf, true);
            return __builtin_bit_cast(float, y);
        }
        if (off == 2) {
            y = __builtin_amdgcn_mov_dpp(bits, 0x4e, 0xf, 0xf, true);
            return __builtin_bit_cast(float, y);
        }
    }
    if constexpr (MODE == 2) {
        if (off == 8) {
            y = __builtin_amdgcn_mov_dpp(bits, 0x128, 0xf, 0xf, true);
            return __builtin_bit_cast(float, y);
        }
        if (off == 4) {
            y = __builtin_amdgcn_update_dpp(bits, bits, 0x104, 0xf, 0x5, true);
            y = __builtin_amdgcn_update_dpp(y, bits, 0x114, 0xf, 0xa, true);
            return __builtin_bit_cast(float, y);
        }
    }
    return __shfl_xor(x, off);
}

template<int H, int MODE, int NT = 256, bool THD = false, bool DIRECT = false, bool UNIT_SCALE_FULL_TILES = false,
         bool GlobalShared = false>
__global__ __launch_bounds__(NT, 1) void index_score(const bf* q, const bf* kv, const bf* weights, const int* idx,
                                                     float* out, float* denom, int T, int S, int K, int ratio,
                                                     float scale, const int* cuq = nullptr, const int* cuk = nullptr,
                                                     const int* offsets = nullptr, int nseq = 0,
                                                     const int* shared_groups = nullptr) {
    if constexpr (MODE == 3)
        if (!shared_groups[blockIdx.y * ((T + 3) / 4) + blockIdx.x]) return;
    if constexpr (MODE == 3) {
        const int flag = shared_groups[blockIdx.y * ((T + 3) / 4) + blockIdx.x];
        if constexpr (DIRECT) {
            if (!(flag & 2)) return;
        } else {
            if (flag & 2) return;
        }
    }

    // H64 permits five resident CTAs with a 12 KiB ring; H128 is VGPR-limited.
    constexpr int D      = 128;
    constexpr int STAGES = 4;
    constexpr int QGROUP = 4;
    // The classifier rechecks every index on every replay before this launch.
    // DIRECT is selected only for identical 0..K-1 rows with K<=S. Each key's
    // head sum is independent, and pos<K still guards every output store.
#    if FTRAIN_DSA_SUPPORTED_DEVICE
    constexpr bool unit_full_prefix = UNIT_SCALE_FULL_TILES && DIRECT && MODE == 3;
#    else
    constexpr bool unit_full_prefix = false;
#    endif
#    if defined(__gfx936__)
    constexpr bool suppress_nan_relu = GlobalShared;
#    else
    constexpr bool suppress_nan_relu = false;
#    endif
    constexpr bool PREFIX_PROOF = DIRECT && MODE == 3;

    const int lane = threadIdx.x & 63, w = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), r = lane & 15,
              g = lane >> 4;
    int group = blockIdx.x, qbase = blockIdx.y * T, kbase = blockIdx.y * S, offset = 0;
    if constexpr (THD) {
        int lo = 0, hi = nseq;
        while (lo + 1 < hi) {
            int mid = (lo + hi) / 2;
            if (cuq[mid] / 4 + mid <= group)
                lo = mid;
            else
                hi = mid;
        }
        group  -= cuq[lo] / 4 + lo;
        qbase   = cuq[lo];
        kbase   = cuk[lo];
        T       = cuq[lo + 1] - qbase;
        S       = cuk[lo + 1] - kbase;
        offset  = offsets ? offsets[lo] : 0;
        if (group * 4 >= T) return;
    }
    const int qgroup = w, qt = group * QGROUP + qgroup, t = qbase + qt, h = r;
    const int valid       = qt < T ? (MODE == 3 ? K : max(0, min((qt + offset + 1) / ratio, S))) : 0;
    const int loop_limit  = MODE == 3 ? K : max(0, min((min((group + 1) * QGROUP, T) + offset) / ratio, S));
    constexpr int PH      = H;
    kv                   += (size_t)kbase * D;
    __shared__ __align__(16) bf sm[STAGES * 2048];
    // The existing post-MMAC barrier retires all K readers before head sums.
    // The end-of-tile barrier retires sums readers before K staging resumes.
    float* sums                 = reinterpret_cast<float*>(sm);
    const unsigned long long ka = (unsigned long long)kv;
    const Desc kd               = {(int)ka, (int)((ka >> 32) | 0x40000000u), (int)0x80000000u, 0x00020000};
    BC qf[(H / 16)][D / 16];
#    pragma unroll
    for (int hp = 0; hp < (H / 16); hp++) {
        // Same aligned NN32 fragment pairing as attention forward.
        using QVec = unsigned int __attribute__((ext_vector_type(4)));
#    pragma unroll
        for (int j = 0; j < D / 32; j++) {
            QVec v = (qt < T && h + hp * 16 < H)
                         ? *(const QVec*)(q + ((size_t)t * PH + h + hp * 16) * D + j * 32 + g * 8)
                         : QVec{0, 0, 0, 0};
            asm volatile("" : "+v"(v)::"memory");
            *(unsigned long long*)&qf[hp][j * 2].x[0]     = ((unsigned long long*)&v)[0];
            *(unsigned long long*)&qf[hp][j * 2 + 1].x[0] = ((unsigned long long*)&v)[1];
        }
    }
    float lse[(H / 16)];
#    pragma unroll
    for (int hp = 0; hp < (H / 16); hp++)
        lse[hp] = (qt < T && h + hp * 16 < H) ? (float)weights[(size_t)t * PH + h + hp * 16] : 0.f;
    float weighted_heads[H / 16][4];
#    pragma unroll
    for (int hp = 0; hp < H / 16; hp++) {
#    pragma unroll
        for (int z = 0; z < 4; z++) weighted_heads[hp][z] = __shfl(lse[hp], g + 4 * z, 64);
    }
    float row_mx = -INFINITY;
    for (int base = 0; base < loop_limit; base += 64) {
        int pos = base + lane,
            ix  = pos < loop_limit ? (MODE == 3 && !DIRECT ? idx[(size_t)(qbase + group * 4) * K + pos] : pos) : -1;
        // Exact validity of this query tile; retain the separate K-gather index.
        const unsigned long long valid_mask = PREFIX_PROOF ? ~0ULL : __ballot(ix >= 0 && ix < S);
        if (!valid_mask) {
            if (qt < T && pos < K) out[(size_t)t * K + pos] = -INFINITY;
            continue;
        }
        const int flat = lane * 8, unsw = flat ^ ((flat >> 6 & 7) << 3), row = w * 16 + unsw / 32, col = unsw % 32;
        // The tile's original lane-distributed indices also serve K gathering
        // and score masks, with no assumptions about other query rows.
        int key     = DIRECT ? base + row : __shfl(ix, row);
        int key2    = DIRECT ? base + row + 32 : __shfl(ix, row + 32);
        auto fetchk = [&](int j) {
            int off = (unit_full_prefix || (key >= 0 && key < S)) ? key * (D * 2) + (j * 32 + col) * 2 : -1;
            ld(kd, off, sm + (j % STAGES) * 2048 + w * 512);
            if constexpr (NT == 128) {
                int off2 = (unit_full_prefix || (key2 >= 0 && key2 < S)) ? key2 * (D * 2) + (j * 32 + col) * 2 : -1;
                ld(kd, off2, sm + (j % STAGES) * 2048 + (w + 2) * 512);
            }
        };
        // Lane-only swizzled offsets for the four 16-dim fragment groups.  They do
        // not depend on the K stage or the key, so compute them once and keep them
        // opaque: without that the backend rematerialises the whole swizzle chain
        // (~10 VALU ops) for every one of the 64 LDS reads per tile, and VALU is
        // this kernel's binding pipe (measured 91-94 % utilisation).
        const int lane_r = lane & 15, lane_g = lane >> 4;
        int frag_a[4];
#    pragma unroll
        for (int k = 0; k < 4; k++) {
            int a      = (k * 16 + lane_r) * 32 + lane_g * 8;
            a         ^= (a >> 6 & 7) << 3;
            frag_a[k]  = a;
        }
        asm volatile("" ::"v"(frag_a[0]), "v"(frag_a[1]), "v"(frag_a[2]), "v"(frag_a[3]) : "memory");
        CF sc[(H / 16)][4];
#    pragma unroll
        for (int k = 0; k < 4; k++) {
#    pragma unroll
            for (int hp = 0; hp < (H / 16); hp++) du_fill_fragment(sc[hp][k], 0.f);
        }
#    pragma unroll
        for (int j = 0; j < STAGES; j++) fetchk(j);
#    pragma unroll
        for (int j = 0; j < D / 32; j++) {
            if (j == 0) waitn(0);
#    pragma unroll
            for (int keybase = 0; keybase < 4; keybase += 2) {
                AF kcache[2][2];
#    pragma unroll
                for (int key = 0; key < 2; key++) {
                    using U4   = unsigned int __attribute__((ext_vector_type(4)));
                    const U4 v = *(const U4*)(sm + (j % STAGES) * 2048 + frag_a[keybase + key]);
                    *(unsigned long long*)&kcache[key][0].x[0] = ((const unsigned long long*)&v)[0];
                    *(unsigned long long*)&kcache[key][1].x[0] = ((const unsigned long long*)&v)[1];
                }
#    pragma unroll
                for (int half = 0; half < 2; half++) {
#    pragma unroll
                    for (int key = 0; key < 2; key++) {
#    pragma unroll
                        for (int hp = 0; hp < H / 16; hp++)
                            du_mma_sync(
                                sc[hp][keybase + key], kcache[key][half], qf[hp][j * 2 + half], sc[hp][keybase + key]);
                    }
                }
            }
        }

        bar();
#    pragma unroll
        for (int k = 0; k < 4; k++) {
            const bool ok = PREFIX_PROOF || ((valid_mask >> (k * 16 + r)) & 1ULL);
            saf_f2 v01 = {0.f, 0.f}, v23 = {0.f, 0.f};
#    pragma unroll
            for (int hp = 0; hp < H / 16; hp++) {
                const saf_f2 scale2 = {scale, scale};
                const saf_f2 x01    = unit_full_prefix ? (saf_f2){sc[hp][k].x[0], sc[hp][k].x[1]}
                                                       : saf_pk_mul((saf_f2){sc[hp][k].x[0], sc[hp][k].x[1]}, scale2);
                const saf_f2 x23    = unit_full_prefix ? (saf_f2){sc[hp][k].x[2], sc[hp][k].x[3]}
                                                       : saf_pk_mul((saf_f2){sc[hp][k].x[2], sc[hp][k].x[3]}, scale2);
                saf_f2 a01, a23;
#    pragma unroll
                for (int z = 0; z < 2; z++) {
                    a01[z] = ok && (x01[z] > 0 || (!suppress_nan_relu && isnan(x01[z]))) ? x01[z] : 0.f;
                    a23[z] = ok && (x23[z] > 0 || (!suppress_nan_relu && isnan(x23[z]))) ? x23[z] : 0.f;
                }
                v01 = saf_pk_fma(a01, (saf_f2){weighted_heads[hp][0], weighted_heads[hp][1]}, v01);
                v23 = saf_pk_fma(a23, (saf_f2){weighted_heads[hp][2], weighted_heads[hp][3]}, v23);
            }
            const saf_f2 sum                                         = saf_pk_add(v01, v23);
            const float partial                                      = sum[0] + sum[1];
            sums[w * 256 + g * 64 + ((k * 16 + r) ^ ((g & 1) << 4))] = partial;
        }
        bar();
        if (qt < T && pos < K) {
            float v;
            const float p0 = sums[w * 256 + lane], p1 = sums[w * 256 + 64 + (lane ^ 16)];
            const float p2 = sums[w * 256 + 128 + lane], p3 = sums[w * 256 + 192 + (lane ^ 16)];
            v = (p0 + p2) + (p1 + p3);

            out[(size_t)t * K + pos] =
                (pos < valid && (PREFIX_PROOF || MODE != 3 || (ix >= 0 && ix < S))) ? v : -INFINITY;
            if (pos < valid) row_mx = fmaxf(row_mx, out[(size_t)t * K + pos]);
        }
        bar();
    }
    if (qt < T)
        for (int k = loop_limit + lane; k < K; k += 64) out[(size_t)t * K + k] = -INFINITY;
    if constexpr (MODE != 0) {
        bar();
        if (qt < T) {
            float mx = row_mx;
            for (int off = 32; off; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off));
            float sum = 0.f;
            if constexpr (MODE == 3 && DIRECT) {
                int j = lane;
                for (; j + 64 < valid; j += 128) {
                    const saf_f2 x = {out[(size_t)t * K + j] - mx, out[(size_t)t * K + j + 64] - mx};
                    const saf_f2 e = saf_exp_pair(x);
                    // Preserve each lane's original ascending-j FP32 sum order.
                    sum                         += e[0];
                    sum                         += e[1];
                    out[(size_t)t * K + j]       = e[0];
                    out[(size_t)t * K + j + 64]  = e[1];
                }
                if (j < valid) {
                    const float e           = expf(out[(size_t)t * K + j] - mx);
                    sum                    += e;
                    out[(size_t)t * K + j]  = e;
                }
            } else {
                for (int j = lane; j < valid; j += 64) {
                    float e  = suppress_nan_relu && mx == -INFINITY ? 0.f : expf(out[(size_t)t * K + j] - mx);
                    sum     += e;
                    if constexpr (MODE == 3) out[(size_t)t * K + j] = e;
                }
            }
            for (int off = 32; off; off >>= 1) sum += __shfl_xor(sum, off);
            if constexpr (MODE == 1) {
                if (lane == 0) denom[t] = valid ? mx + logf(sum) : -INFINITY;
            }
            if constexpr (MODE == 3) {
                const float inv = 1.0f / sum;
                if constexpr (DIRECT) {
                    for (int j = lane; j < K; j += 64) out[(size_t)t * K + j] = out[(size_t)t * K + j] * inv;
                } else {
                    for (int j = lane; j < K; j += 64)
                        out[(size_t)t * K + j] = (idx[(size_t)t * K + j] < 0 || idx[(size_t)t * K + j] >= S)
                                                     ? 0.f
                                                     : (j < valid ? out[(size_t)t * K + j] : 0.f) * inv;
                }
            }
        }
    }
}

#else
template<int H, int MODE, int NT = 256, bool THD = false, bool DIRECT = false, bool UNIT_SCALE_FULL_TILES = false,
         bool GlobalShared = false>
__global__ void index_score(const bf*, const bf*, const bf*, const int*, float*, float*, int, int, int, int, float,
                            const int* = nullptr, const int* = nullptr, const int* = nullptr, int = 0,
                            const int* = nullptr) {}
#endif
}  // namespace hip_dsa_index_predict_shared
// Prefix normalization for native H32/K2048.
namespace hip_dsa_index_predict_shared {
template<int H, int MODE, int NT = 256, bool THD = false, bool DIRECT = false, bool UNIT_SCALE_FULL_TILES = false>
__global__ __launch_bounds__(NT, 1) void index_score_norm_cache(const bf* q, const bf* kv, const bf* weights,
                                                                const int* idx, float* out, float* denom, int T, int S,
                                                                int K, int ratio, float scale, const int* cuq = nullptr,
                                                                const int* cuk = nullptr, const int* offsets = nullptr,
                                                                int nseq = 0, const int* shared_groups = nullptr) {
#if FTRAIN_DSA_SUPPORTED_DEVICE

    if constexpr (MODE == 3)
        if (!shared_groups[blockIdx.y * ((T + 3) / 4) + blockIdx.x]) return;
    if constexpr (MODE == 3) {
        const int flag = shared_groups[blockIdx.y * ((T + 3) / 4) + blockIdx.x];
        if constexpr (DIRECT) {
            if (!(flag & 2)) return;
        } else {
            if (flag & 2) return;
        }
    }

    // H64 permits five resident CTAs with a 12 KiB ring; H128 is VGPR-limited.
    constexpr int D      = 128;
    constexpr int STAGES = 4;
    constexpr int QGROUP = 4;
    // The classifier rechecks every index on every replay before this launch.
    // DIRECT is selected only for identical 0..K-1 rows with K<=S. Each key's
    // head sum is independent, and pos<K still guards every output store.
#    if FTRAIN_DSA_SUPPORTED_DEVICE
    constexpr bool unit_full_prefix = UNIT_SCALE_FULL_TILES && DIRECT && MODE == 3;
#    else
    constexpr bool unit_full_prefix = false;
#    endif
    constexpr bool PREFIX_PROOF = DIRECT && MODE == 3;

    const int lane = threadIdx.x & 63, w = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), r = lane & 15,
              g = lane >> 4;
    int group = blockIdx.x, qbase = blockIdx.y * T, kbase = blockIdx.y * S, offset = 0;
    if constexpr (THD) {
        int lo = 0, hi = nseq;
        while (lo + 1 < hi) {
            int mid = (lo + hi) / 2;
            if (cuq[mid] / 4 + mid <= group)
                lo = mid;
            else
                hi = mid;
        }
        group  -= cuq[lo] / 4 + lo;
        qbase   = cuq[lo];
        kbase   = cuk[lo];
        T       = cuq[lo + 1] - qbase;
        S       = cuk[lo + 1] - kbase;
        offset  = offsets ? offsets[lo] : 0;
        if (group * 4 >= T) return;
    }
    const int qgroup = w, qt = group * QGROUP + qgroup, t = qbase + qt, h = r;
    const int valid       = qt < T ? (MODE == 3 ? K : max(0, min((qt + offset + 1) / ratio, S))) : 0;
    const int loop_limit  = MODE == 3 ? K : max(0, min((min((group + 1) * QGROUP, T) + offset) / ratio, S));
    constexpr int PH      = H;
    kv                   += (size_t)kbase * D;
    __shared__ __align__(16) bf sm[STAGES * 2048];
    // The existing post-MMAC barrier retires all K readers before head sums.
    // The end-of-tile barrier retires sums readers before K staging resumes.
    float* sums                 = reinterpret_cast<float*>(sm);
    const unsigned long long ka = (unsigned long long)kv;
    const Desc kd               = {(int)ka, (int)((ka >> 32) | 0x40000000u), (int)0x80000000u, 0x00020000};
    BC qf[(H / 16)][D / 16];
#    pragma unroll
    for (int hp = 0; hp < (H / 16); hp++) {
        // Same aligned NN32 fragment pairing as attention forward.
        using QVec = unsigned int __attribute__((ext_vector_type(4)));
#    pragma unroll
        for (int j = 0; j < D / 32; j++) {
            QVec v = (qt < T && h + hp * 16 < H)
                         ? *(const QVec*)(q + ((size_t)t * PH + h + hp * 16) * D + j * 32 + g * 8)
                         : QVec{0, 0, 0, 0};
            asm volatile("" : "+v"(v)::"memory");
            *(unsigned long long*)&qf[hp][j * 2].x[0]     = ((unsigned long long*)&v)[0];
            *(unsigned long long*)&qf[hp][j * 2 + 1].x[0] = ((unsigned long long*)&v)[1];
        }
    }
    float lse[(H / 16)];
#    pragma unroll
    for (int hp = 0; hp < (H / 16); hp++)
        lse[hp] = (qt < T && h + hp * 16 < H) ? (float)weights[(size_t)t * PH + h + hp * 16] : 0.f;
    float weighted_heads[H / 16][4];
#    pragma unroll
    for (int hp = 0; hp < H / 16; hp++) {
#    pragma unroll
        for (int z = 0; z < 4; z++) weighted_heads[hp][z] = __shfl(lse[hp], g + 4 * z, 64);
    }
    float row_mx = -INFINITY;
    for (int base = 0; base < loop_limit; base += 64) {
        int pos = base + lane,
            ix  = pos < loop_limit ? (MODE == 3 && !DIRECT ? idx[(size_t)(qbase + group * 4) * K + pos] : pos) : -1;
        // Exact validity of this query tile; retain the separate K-gather index.
        const unsigned long long valid_mask = PREFIX_PROOF ? ~0ULL : __ballot(ix >= 0 && ix < S);
        if (!valid_mask) {
            if (qt < T && pos < K) out[(size_t)t * K + pos] = -INFINITY;
            continue;
        }
        const int flat = lane * 8, unsw = flat ^ ((flat >> 6 & 7) << 3), row = w * 16 + unsw / 32, col = unsw % 32;
        // The tile's original lane-distributed indices also serve K gathering
        // and score masks, with no assumptions about other query rows.
        int key     = DIRECT ? base + row : __shfl(ix, row);
        int key2    = DIRECT ? base + row + 32 : __shfl(ix, row + 32);
        auto fetchk = [&](int j) {
            int off = (unit_full_prefix || (key >= 0 && key < S)) ? key * (D * 2) + (j * 32 + col) * 2 : -1;
            ld(kd, off, sm + (j % STAGES) * 2048 + w * 512);
            if constexpr (NT == 128) {
                int off2 = (unit_full_prefix || (key2 >= 0 && key2 < S)) ? key2 * (D * 2) + (j * 32 + col) * 2 : -1;
                ld(kd, off2, sm + (j % STAGES) * 2048 + (w + 2) * 512);
            }
        };
        // Lane-only swizzled offsets for the four 16-dim fragment groups.  They do
        // not depend on the K stage or the key, so compute them once and keep them
        // opaque: without that the backend rematerialises the whole swizzle chain
        // (~10 VALU ops) for every one of the 64 LDS reads per tile, and VALU is
        // this kernel's binding pipe (measured 91-94 % utilisation).
        const int lane_r = lane & 15, lane_g = lane >> 4;
        int frag_a[4];
#    pragma unroll
        for (int k = 0; k < 4; k++) {
            int a      = (k * 16 + lane_r) * 32 + lane_g * 8;
            a         ^= (a >> 6 & 7) << 3;
            frag_a[k]  = a;
        }
        asm volatile("" ::"v"(frag_a[0]), "v"(frag_a[1]), "v"(frag_a[2]), "v"(frag_a[3]) : "memory");
        CF sc[(H / 16)][4];
#    pragma unroll
        for (int k = 0; k < 4; k++) {
#    pragma unroll
            for (int hp = 0; hp < (H / 16); hp++) du_fill_fragment(sc[hp][k], 0.f);
        }
#    pragma unroll
        for (int j = 0; j < STAGES; j++) fetchk(j);
#    pragma unroll
        for (int j = 0; j < D / 32; j++) {
            if (j == 0) waitn(0);
#    pragma unroll
            for (int keybase = 0; keybase < 4; keybase += 2) {
                AF kcache[2][2];
#    pragma unroll
                for (int key = 0; key < 2; key++) {
                    using U4   = unsigned int __attribute__((ext_vector_type(4)));
                    const U4 v = *(const U4*)(sm + (j % STAGES) * 2048 + frag_a[keybase + key]);
                    *(unsigned long long*)&kcache[key][0].x[0] = ((const unsigned long long*)&v)[0];
                    *(unsigned long long*)&kcache[key][1].x[0] = ((const unsigned long long*)&v)[1];
                }
#    pragma unroll
                for (int half = 0; half < 2; half++) {
#    pragma unroll
                    for (int key = 0; key < 2; key++) {
#    pragma unroll
                        for (int hp = 0; hp < H / 16; hp++)
                            du_mma_sync(
                                sc[hp][keybase + key], kcache[key][half], qf[hp][j * 2 + half], sc[hp][keybase + key]);
                    }
                }
            }
        }

        bar();
#    pragma unroll
        for (int k = 0; k < 4; k++) {
            const bool ok = PREFIX_PROOF || ((valid_mask >> (k * 16 + r)) & 1ULL);
            saf_f2 v01 = {0.f, 0.f}, v23 = {0.f, 0.f};
#    pragma unroll
            for (int hp = 0; hp < H / 16; hp++) {
                const saf_f2 scale2 = {scale, scale};
                const saf_f2 x01    = unit_full_prefix ? (saf_f2){sc[hp][k].x[0], sc[hp][k].x[1]}
                                                       : saf_pk_mul((saf_f2){sc[hp][k].x[0], sc[hp][k].x[1]}, scale2);
                const saf_f2 x23    = unit_full_prefix ? (saf_f2){sc[hp][k].x[2], sc[hp][k].x[3]}
                                                       : saf_pk_mul((saf_f2){sc[hp][k].x[2], sc[hp][k].x[3]}, scale2);
                saf_f2 a01, a23;
#    pragma unroll
                for (int z = 0; z < 2; z++) {
                    a01[z] = ok && (x01[z] > 0 || isnan(x01[z])) ? x01[z] : 0.f;
                    a23[z] = ok && (x23[z] > 0 || isnan(x23[z])) ? x23[z] : 0.f;
                }
                v01 = saf_pk_fma(a01, (saf_f2){weighted_heads[hp][0], weighted_heads[hp][1]}, v01);
                v23 = saf_pk_fma(a23, (saf_f2){weighted_heads[hp][2], weighted_heads[hp][3]}, v23);
            }
            const saf_f2 sum                                         = saf_pk_add(v01, v23);
            const float partial                                      = sum[0] + sum[1];
            sums[w * 256 + g * 64 + ((k * 16 + r) ^ ((g & 1) << 4))] = partial;
        }
        bar();
        if (qt < T && pos < K) {
            float v;
            const float p0 = sums[w * 256 + lane], p1 = sums[w * 256 + 64 + (lane ^ 16)];
            const float p2 = sums[w * 256 + 128 + lane], p3 = sums[w * 256 + 192 + (lane ^ 16)];
            v = (p0 + p2) + (p1 + p3);

            out[(size_t)t * K + pos] =
                (pos < valid && (PREFIX_PROOF || MODE != 3 || (ix >= 0 && ix < S))) ? v : -INFINITY;
            if (pos < valid) row_mx = fmaxf(row_mx, out[(size_t)t * K + pos]);
        }
        bar();
    }
    if (qt < T)
        for (int k = loop_limit + lane; k < K; k += 64) out[(size_t)t * K + k] = -INFINITY;
    if constexpr (MODE != 0) {
        bar();
        if (qt < T) {
            float mx = row_mx;
            for (int off = 32; off; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off));
            float sum = 0.f;
            // Starts after the Q/K contraction has retired. Constant indices permit
            // scalar registers to reuse its dead Q/score fragments, without scratch.
            constexpr int EXP_SLOTS    = H == 64 ? 16 : 32;
            constexpr int CACHED_WIDTH = 64 * EXP_SLOTS;
            float cached_exp[EXP_SLOTS];
            if constexpr (MODE == 3 && DIRECT) {
                if constexpr ((H == 32 || H == 64) && NT == 256 && !THD) {
                    if (K == CACHED_WIDTH) {
#    pragma unroll
                        for (int z = 0; z < EXP_SLOTS; z += 2) {
                            const int j        = lane + z * 64;
                            const saf_f2 x     = {out[(size_t)t * K + j] - mx, out[(size_t)t * K + j + 64] - mx};
                            const saf_f2 e     = saf_exp_pair(x);
                            sum               += e[0];
                            sum               += e[1];
                            cached_exp[z]      = e[0];
                            cached_exp[z + 1]  = e[1];
                        }
                    } else {
                        int j = lane;
                        for (; j + 64 < valid; j += 128) {
                            const saf_f2 x = {out[(size_t)t * K + j] - mx, out[(size_t)t * K + j + 64] - mx};
                            const saf_f2 e = saf_exp_pair(x);
                            // Preserve each lane's original ascending-j FP32 sum order.
                            sum                         += e[0];
                            sum                         += e[1];
                            out[(size_t)t * K + j]       = e[0];
                            out[(size_t)t * K + j + 64]  = e[1];
                        }
                        if (j < valid) {
                            const float e           = expf(out[(size_t)t * K + j] - mx);
                            sum                    += e;
                            out[(size_t)t * K + j]  = e;
                        }
                    }
                } else {
                    int j = lane;
                    for (; j + 64 < valid; j += 128) {
                        const saf_f2 x = {out[(size_t)t * K + j] - mx, out[(size_t)t * K + j + 64] - mx};
                        const saf_f2 e = saf_exp_pair(x);
                        // Preserve each lane's original ascending-j FP32 sum order.
                        sum                         += e[0];
                        sum                         += e[1];
                        out[(size_t)t * K + j]       = e[0];
                        out[(size_t)t * K + j + 64]  = e[1];
                    }
                    if (j < valid) {
                        const float e           = expf(out[(size_t)t * K + j] - mx);
                        sum                    += e;
                        out[(size_t)t * K + j]  = e;
                    }
                }
            } else {
                for (int j = lane; j < valid; j += 64) {
                    float e  = expf(out[(size_t)t * K + j] - mx);
                    sum     += e;
                    if constexpr (MODE == 3) out[(size_t)t * K + j] = e;
                }
            }
            for (int off = 32; off; off >>= 1) sum += __shfl_xor(sum, off);
            if constexpr (MODE == 1) {
                if (lane == 0) denom[t] = valid ? mx + logf(sum) : -INFINITY;
            }
            if constexpr (MODE == 3) {
                const float inv = 1.0f / sum;
                if constexpr (DIRECT) {
                    if constexpr ((H == 32 || H == 64) && NT == 256 && !THD) {
                        if (K == CACHED_WIDTH) {
#    pragma unroll
                            for (int z = 0; z < EXP_SLOTS; z++)
                                out[(size_t)t * K + lane + z * 64] = cached_exp[z] * inv;
                        } else {
                            for (int j = lane; j < K; j += 64) out[(size_t)t * K + j] = out[(size_t)t * K + j] * inv;
                        }
                    } else {
                        for (int j = lane; j < K; j += 64) out[(size_t)t * K + j] = out[(size_t)t * K + j] * inv;
                    }
                } else {
                    for (int j = lane; j < K; j += 64)
                        out[(size_t)t * K + j] = (idx[(size_t)t * K + j] < 0 || idx[(size_t)t * K + j] >= S)
                                                     ? 0.f
                                                     : (j < valid ? out[(size_t)t * K + j] : 0.f) * inv;
                }
            }
        }
    }

#endif
}
}  // namespace hip_dsa_index_predict_shared

// Check every index on the current stream, including every Graph replay.
static __global__ void check_predict_shared_indices(const int* indices, int* groups, int T, int K, int Sk) {
#if defined(__gfx938__)
    // Compare packed values by accumulating mismatch bits. For a complete
    // group all four rows exist, so issue their loads as one independent batch.
    const int first = int(blockIdx.x) * 4, batch = blockIdx.y;
    const int* row = indices + (size_t(batch) * T + first) * K;
    int different = 0, prefix_wrong = K > Sk;
    const bool complete = first + 3 < T;
    if ((K & 3) == 0) {
        for (int j = threadIdx.x * 4; j < K; j += 256 * 4) {
            const int4 x      = *reinterpret_cast<const int4*>(row + j);
            prefix_wrong     |= (x.x ^ j) | (x.y ^ (j + 1)) | (x.z ^ (j + 2)) | (x.w ^ (j + 3));
            const auto delta  = [&](int4 y) { return (x.x ^ y.x) | (x.y ^ y.y) | (x.z ^ y.z) | (x.w ^ y.w); };
            if (complete) {
                const int4 y  = *reinterpret_cast<const int4*>(row + size_t(K) + j);
                const int4 z  = *reinterpret_cast<const int4*>(row + size_t(2) * K + j);
                const int4 w  = *reinterpret_cast<const int4*>(row + size_t(3) * K + j);
                different    |= delta(y) | delta(z) | delta(w);
            } else {
#    pragma unroll
                for (int h = 1; h < 4; ++h)
                    if (first + h < T) different |= delta(*reinterpret_cast<const int4*>(row + size_t(h) * K + j));
            }
        }
    } else {
        for (int j = threadIdx.x; j < K; j += 256) {
            const int x   = row[j];
            prefix_wrong |= x ^ j;
#    pragma unroll
            for (int h = 1; h < 4; ++h)
                if (first + h < T) different |= x ^ row[size_t(h) * K + j];
        }
    }
    const int flags = (__any(different != 0) ? 1 : 0) | (__any(prefix_wrong != 0) ? 2 : 0);
    __shared__ int wave_flags[4];
    if ((threadIdx.x & 63) == 0) wave_flags[threadIdx.x >> 6] = flags;
    __syncthreads();
    if (threadIdx.x == 0) {
        const int mismatch                         = wave_flags[0] | wave_flags[1] | wave_flags[2] | wave_flags[3];
        groups[batch * ((T + 3) / 4) + blockIdx.x] = (mismatch & 1) ? 0 : ((mismatch & 2) ? 1 : 3);
    }
#else
    const int first = blockIdx.x * 4, batch = blockIdx.y;
    const int* row = indices + ((size_t)batch * T + first) * K;
    int different = 0, prefix_wrong = 0;
    if ((K & 3) == 0) {
        for (int j = threadIdx.x * 4; j < K; j += 256 * 4) {
            const int4 x  = *(const int4*)(row + j);
            prefix_wrong |= (x.x != j || x.y != j + 1 || x.z != j + 2 || x.w != j + 3 || j + 3 >= Sk);
#    pragma unroll
            for (int h = 1; h < 4; h++)
                if (first + h < T) {
                    const int4 y  = *(const int4*)(row + (size_t)h * K + j);
                    different    |= (x.x != y.x || x.y != y.y || x.z != y.z || x.w != y.w);
                }
        }
    } else {
        for (int j = threadIdx.x; j < K; j += 256) {
            const int x   = row[j];
            prefix_wrong |= (x != j || j >= Sk);
#    pragma unroll
            for (int h = 1; h < 4; h++)
                if (first + h < T) different |= x != row[(size_t)h * K + j];
        }
    }
    const int flags = (__any(different) ? 1 : 0) | (__any(prefix_wrong) ? 2 : 0);
    __shared__ int mismatch;
    if (threadIdx.x == 0) mismatch = 0;
    __syncthreads();
    if ((threadIdx.x & 63) == 0 && flags) atomicOr(&mismatch, flags);
    __syncthreads();
    // 0: rows differ; 1: identical gathered indices; 3: identical 0..K-1 prefix.
    if (threadIdx.x == 0) groups[batch * ((T + 3) / 4) + blockIdx.x] = (mismatch & 1) ? 0 : ((mismatch & 2) ? 1 : 3);
#endif
}

#define SPARSE_NWARPS 4
#define SPARSE_CHUNK 16
#define SPARSE_CSLICE 256

// Adapted from fused_dsa/hip_dsa/kernels/sparse_mmac.hip.

typedef uint16_t bf16;

__device__ static inline float bf16_to_float_sm(uint16_t v) {
    union {
        float f;
        uint32_t u;
    } conv;
    conv.u = (uint32_t)v << 16;
    return conv.f;
}

template<int MODE>
static __global__ void __launch_bounds__(256)
    sparse_gather_mmac_kernel(const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ w,
                              const float* __restrict__ lse, const int* __restrict__ idxs, float* __restrict__ raw,
                              int* __restrict__ row_count, int n_slices, int B, int Sq, int Sk, int Hq, int D, int topk,
                              float scale, bool topk_indices_global);

#if FTRAIN_DSA_SUPPORTED_DEVICE

using namespace du::dumma;
typedef __hip_bfloat16 hbf16;

template<int MODE>
static __global__ void __launch_bounds__(256)
    sparse_gather_mmac_kernel(const bf16* __restrict__ q,                 // (B, Sq, Hq, D)
                              const bf16* __restrict__ k,                 // (B, Sk, D)
                              const bf16* __restrict__ w,                 // (B, Sq, Hq)  [MODE 0]
                              const float* __restrict__ lse,              // (B, Sq, Hq)  [MODE 1]
                              const int* __restrict__ idxs,               // (B*Sq, topk)
                              float* __restrict__ raw,                    // (B*Sq, topk)
                              int* __restrict__ row_count, int n_slices,  // fused-norm last-block sync
                              int B, int Sq, int Sk, int Hq, int D, int topk, float scale, bool topk_indices_global) {
    const int row    = blockIdx.x;
    const int slice  = blockIdx.y;
    const int b      = row / Sq;
    const int lane   = threadIdx.x & 63;
    const int warp   = threadIdx.x >> 6;
    const int Hq_pad = (Hq + 15) & ~15;
    const int t0     = slice * SPARSE_CSLICE;  // first topk column of this block
    const int ck_all = min(SPARSE_CSLICE, topk - t0);
    // Padded LDS row strides: unpadded D bf16 rows put every fragment row on
    // the same LDS bank (16-way conflicts).  D+8 keeps rows 16B-aligned and
    // spreads rows across banks (2-way worst case).
    const int QLD = D + 8;
    const int KLD = D + 8;

    extern __shared__ char smem_raw[];
    hbf16* q_lds = (hbf16*)smem_raw;
    hbf16* k_lds = q_lds + Hq_pad * QLD;
    int* idx_lds = (int*)(k_lds + SPARSE_CHUNK * KLD);
    float* score = (float*)(idx_lds + SPARSE_CSLICE);

    // Stage Q into LDS (zero-padded rows beyond Hq).
    const hbf16* qrow = (const hbf16*)(q + (size_t)row * Hq * D);
    for (int i = threadIdx.x; i < Hq_pad * QLD; i += 256) q_lds[i] = hbf16(0);
    __syncthreads();
    for (int h = threadIdx.x; h < Hq; h += 256)
        for (int d = 0; d < D; d += 8) {
            float2* dst       = (float2*)(q_lds + (size_t)h * QLD + d);
            const float2* src = (const float2*)(qrow + (size_t)h * D + d);
            dst[0]            = src[0];
            dst[1]            = src[1];
        }
    // Stage this slice's topk indices in LDS so the gather address chain is
    // LDS-fast.  Each block owns a disjoint column range, so the epilogue
    // needs no cross-block atomics and the grid is n_rows * ceil(topk/slice).
    for (int t = threadIdx.x; t < ck_all; t += 256) idx_lds[t] = idxs[(size_t)row * topk + t0 + t];
    for (int t = threadIdx.x; t < ck_all; t += 256) score[t] = 0.0f;
    __syncthreads();

    // Per-lane head value for the epilogue (rows owned by this warp).
    const int h  = warp * 16 + (lane & 15);
    float head_a = 0.0f;
    if (MODE == 1) {
        head_a = (h < Hq) ? lse[(size_t)row * Hq + h] : INFINITY;
    } else {
        head_a = (h < Hq) ? bf16_to_float_sm(w[(size_t)row * Hq + h]) : 0.0f;
    }
    const int r0 = warp * 16;

    for (int chunk = 0; chunk < ck_all; chunk += SPARSE_CHUNK) {
        int ck = ck_all - chunk;
        if (ck > SPARSE_CHUNK) ck = SPARSE_CHUNK;

        // Gather K chunk into LDS: k_lds[n * KLD + d] = K[b][idx[chunk+n]][d]
        if (ck < SPARSE_CHUNK) {
            for (int i = threadIdx.x; i < (SPARSE_CHUNK - ck) * KLD; i += 256) k_lds[(size_t)ck * KLD + i] = hbf16(0);
        }
        for (int u = threadIdx.x; u < ck * (D / 8); u += 256) {
            int n   = u / (D / 8);
            int d8  = u % (D / 8);
            int idx = idx_lds[chunk + n];
            if (idx < 0 || idx >= (topk_indices_global ? B * Sk : Sk)) idx = 0;
            const bf16* src   = k + ((size_t)(topk_indices_global ? 0 : b) * Sk + idx) * D + d8 * 8;
            bf16* dst         = (bf16*)(k_lds + (size_t)n * KLD + d8 * 8);
            ((float2*)dst)[0] = ((const float2*)src)[0];
            ((float2*)dst)[1] = ((const float2*)src)[1];
        }
        __syncthreads();

        int ntiles = (ck + 15) >> 4;
        // Keep the tile loop bounds compile-time constant (2 tiles max) so
        // acc[] stays in registers; the tail chunk is masked by the epilogue
        // bounds checks (k_lds is zero-padded, so extra MMACs are harmless).
        DUFragment<accumulator, 16, 16, 16, float> acc[2];
#    pragma unroll
        for (int nt = 0; nt < 2; nt++)
            if (nt < ntiles) du_fill_fragment(acc[nt], 0.0f);

        // K-loop over the D dimension (16 per MMAC step).
        for (int kk = 0; kk < D / 16; kk++) {
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> a;
            if (r0 < Hq_pad) { du_load_matrix_sync(a, q_lds + (size_t)r0 * QLD + kk * 16, QLD); }
#    pragma unroll
            for (int nt = 0; nt < 2; nt++) {
                if (nt < ntiles) {
                    // k_lds is (key, d) row-major, so load B (K x N) col_major:
                    // element (k, n) = p[n*ldm + k] = K[nt*16+n][kk*16+k].
                    DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> bfr;
                    du_load_matrix_sync(bfr, k_lds + (size_t)(nt * 16) * KLD + kk * 16, KLD);
                    if (r0 < Hq_pad) { du_mma_sync(acc[nt], a, bfr, acc[nt]); }
                }
            }
        }

// Epilogue: per-element f(), reduce over the 16 rows, add to score[].
#    pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            if (nt >= ntiles) continue;
            float v0, v1, v2, v3;
            if (MODE == 1) {
                v0 = expf(acc[nt].x[0] * scale - head_a);
                v1 = expf(acc[nt].x[1] * scale - head_a);
                v2 = expf(acc[nt].x[2] * scale - head_a);
                v3 = expf(acc[nt].x[3] * scale - head_a);
            } else {
                float d0 = acc[nt].x[0] * scale;
                float d1 = acc[nt].x[1] * scale;
                float d2 = acc[nt].x[2] * scale;
                float d3 = acc[nt].x[3] * scale;
                v0       = (d0 > 0.0f ? d0 : 0.0f) * head_a;
                v1       = (d1 > 0.0f ? d1 : 0.0f) * head_a;
                v2       = (d2 > 0.0f ? d2 : 0.0f) * head_a;
                v3       = (d3 > 0.0f ? d3 : 0.0f) * head_a;
            }
#    pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                v0 += __shfl_xor(v0, off);
                v1 += __shfl_xor(v1, off);
                v2 += __shfl_xor(v2, off);
                v3 += __shfl_xor(v3, off);
            }
            if ((lane & 15) == 0) {
                // Four warps accumulate into the same score[] cells, so the
                // LDS updates must be atomic (RMW without sync loses values).
                int g   = lane >> 4;
                int col = nt * 16 + g;
                if (col < ck) atomicAdd(&score[chunk + col], v0);
                if (col + 4 < ck) atomicAdd(&score[chunk + col + 4], v1);
                if (col + 8 < ck) atomicAdd(&score[chunk + col + 8], v2);
                if (col + 12 < ck) atomicAdd(&score[chunk + col + 12], v3);
            }
        }
        __syncthreads();
    }

    // Mask invalid keys and write raw (this block's slice).
    for (int t = threadIdx.x; t < ck_all; t += 256) {
        int idx = idx_lds[t];
        float v = score[t];
        if (idx < 0 || idx >= (topk_indices_global ? B * Sk : Sk)) v = (MODE == 0) ? -INFINITY : 0.0f;
        raw[(size_t)row * topk + t0 + t] = v;
    }

    // ---- Fused normalization epilogue (single launch) ---------------------
    // Softmax (MODE 0) / L1 (MODE 1) normalization needs the full row, but
    // the topk range is split across n_slices blocks (blockIdx.y).  The
    // block that observes the last atomic increment for its row normalizes
    // the whole row in place; all other blocks exit.  row_count must be
    // zeroed by the launcher before the launch.  This removes the second
    // softmax/L1 kernel launch (and its scheduling overhead) while keeping
    // the column-slice parallelism.
    __threadfence();
    __syncthreads();
    __shared__ int last_block;
    if (threadIdx.x == 0) { last_block = (atomicAdd(&row_count[row], 1) == n_slices - 1); }
    __syncthreads();
    if (last_block) {
        float* rrow = raw + (size_t)row * topk;
        __shared__ float red[256];
        if (MODE == 1) {
            float sum = 0.0f;
            for (int t = threadIdx.x; t < topk; t += 256) sum += rrow[t];
            red[threadIdx.x] = sum;
            __syncthreads();
            for (int st = 1; st < 256; st <<= 1) {
                int idx = threadIdx.x * st * 2;
                if (idx + st < 256) red[idx] += red[idx + st];
                __syncthreads();
            }
            sum = red[0];
            {
                // Match the reference's denominator.clamp(min=1e-12), including tiny rows.
                const float inv = 1.0f / (isnan(sum) ? sum : fmaxf(sum, 1e-12f));
                for (int t = threadIdx.x; t < topk; t += 256) rrow[t] *= inv;
            }
        } else {
            float maxv = -INFINITY;
            for (int t = threadIdx.x; t < topk; t += 256) {
                const float v = rrow[t];
                if (v > maxv) maxv = v;
            }
            red[threadIdx.x] = maxv;
            __syncthreads();
            for (int st = 1; st < 256; st <<= 1) {
                int idx = threadIdx.x * st * 2;
                if (idx + st < 256 && red[idx + st] > red[idx]) red[idx] = red[idx + st];
                __syncthreads();
            }
            maxv = red[0];
            // Every wave must read the maximum before red is reused for the sum.
            __syncthreads();
            float sum = 0.0f;
            for (int t = threadIdx.x; t < topk; t += 256) {
                const float e  = (maxv == -INFINITY ? 0.0f : expf(rrow[t] - maxv));
                rrow[t]        = e;
                sum           += e;
            }
            red[threadIdx.x] = sum;
            __syncthreads();
            for (int st = 1; st < 256; st <<= 1) {
                int idx = threadIdx.x * st * 2;
                if (idx + st < 256) red[idx] += red[idx + st];
                __syncthreads();
            }
            sum                 = red[0] + 1e-30f;
            const float inv_sum = 1.0f / sum;
            for (int t = threadIdx.x; t < topk; t += 256) rrow[t] *= inv_sum;
        }
    }
}

template<int MODE, int DK, bool MMAC_REDUCE = false>
static __global__ void __launch_bounds__(256)
    sparse_gather_mmac_kernel_g(const bf16* __restrict__ q,                 // (B, Sq, Hq, D)
                                const bf16* __restrict__ k,                 // (B, Sk, D)
                                const bf16* __restrict__ w,                 // (B, Sq, Hq)  [MODE 0]
                                const float* __restrict__ lse,              // (B, Sq, Hq)  [MODE 1]
                                const int* __restrict__ idxs,               // (B*Sq, topk)
                                float* __restrict__ raw,                    // (B*Sq, topk)
                                int* __restrict__ row_count, int n_slices,  // fused-norm last-block sync
                                int B, int Sq, int Sk, int Hq, int D, int topk, float scale, bool topk_indices_global) {
    const int row    = blockIdx.x;
    const int slice  = blockIdx.y;
    const int b      = row / Sq;
    const int lane   = threadIdx.x & 63;
    const int warp   = threadIdx.x >> 6;
    const int Hq_pad = (Hq + 15) & ~15;
    const int t0     = slice * SPARSE_CSLICE;  // first topk column of this block
    const int ck_all = min(SPARSE_CSLICE, topk - t0);
    const int KLD    = D + 8;

    extern __shared__ char smem_raw[];
    hbf16* k_lds = (hbf16*)smem_raw;
    int* idx_lds = (int*)(k_lds + SPARSE_CHUNK * KLD);
    float* score = (float*)(idx_lds + SPARSE_CSLICE);

    // Stage this slice's topk indices in LDS so the gather address chain is
    // LDS-fast.  Each block owns a disjoint column range, so the epilogue
    // needs no cross-block atomics and the grid is n_rows * ceil(topk/slice).
    for (int t = threadIdx.x; t < ck_all; t += 256) idx_lds[t] = idxs[(size_t)row * topk + t0 + t];
    for (int t = threadIdx.x; t < ck_all; t += 256) score[t] = 0.0f;
    // Count work from actual indices; holes are allowed and masked again
    // in the epilogue. The fixed output slice is still initialized in full.
    __shared__ int valid_end[4];
    int last_valid = 0;
    for (int i = threadIdx.x; i < ck_all; i += 256)
        if (idx_lds[i] >= 0 && idx_lds[i] < (topk_indices_global ? B * Sk : Sk)) last_valid = i + 1;
#    pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) last_valid = max(last_valid, __shfl_xor(last_valid, offset));
    if (lane == 0) valid_end[warp] = last_valid;
    __syncthreads();
    const int active_end = max(max(valid_end[0], valid_end[1]), max(valid_end[2], valid_end[3]));

    const int n_hpass = (Hq_pad + 63) / 64;  // 4 warps x 16 heads per pass
    // gfx938 can route an aligned 16-byte global load straight into LDS.
    // One wave owns one gathered K row at a time, so the LDS destination is
    // wave-uniform while lanes cover the row's 16-byte chunks.  This removes
    // the VGPR payload plus the separate ds_write from the hot gather loop.
    // D=576 has 72 chunks and retains the cooperative vector-copy fallback.
    typedef int v4i __attribute__((ext_vector_type(4)));
    const bf16* k_batch   = k + (size_t)(topk_indices_global ? 0 : b) * Sk * D;
    const uint64_t k_addr = (uint64_t)k_batch;
    v4i k_desc;
    k_desc[0] = (int)(uint32_t)(k_addr & 0xffffffffu);
    k_desc[1] = (int)((uint32_t)(k_addr >> 32) | 0x40000000u);
    k_desc[2] = (int)0x80000000u;
    k_desc[3] = (int)0x00020000u;
    // Per-64-head-pass A-fragment state.  When Hq > 64 the two head passes
    // share each gathered K chunk below, so a K chunk is staged into LDS
    // from global once per chunk instead of once per head pass.  Runtime
    // guards keep the Hq <= 64 (single-pass) behavior identical.
    constexpr int SGM_MAXP = 2;
    DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> af[SGM_MAXP][DK];
    float head_a[SGM_MAXP];
    bool r0ok[SGM_MAXP];
#    pragma unroll
    for (int p = 0; p < SGM_MAXP; p++) {
        const int h0p = p * 64;
        const int r0p = h0p + warp * 16;
        const int hp_ = h0p + warp * 16 + (lane & 15);
        r0ok[p]       = (r0p < Hq);
        if (MODE == 1) {
            head_a[p] = (hp_ < Hq) ? lse[(size_t)row * Hq + hp_] : INFINITY;
        } else {
            head_a[p] = (hp_ < Hq) ? bf16_to_float_sm(w[(size_t)row * Hq + hp_]) : 0.0f;
        }
        // Hoist the full-D A fragments (this warp's 16 heads) from global.
        // Rows past Hq (partial head block) are clamped to row Hq-1 and
        // zeroed per-lane: a plain du_load_matrix_sync of a 16-row fragment
        // would read past the head block (out-of-bounds at the last query
        // row) and stale/NaN data would poison the MODE-1 exp() epilogue.
        if (p < n_hpass && r0ok[p]) {
            const int qrow_h  = (hp_ < Hq) ? hp_ : (Hq - 1);
            const hbf16* qrow = (const hbf16*)(q + (size_t)row * Hq * D + (size_t)qrow_h * D);
#    pragma unroll
            for (int kk = 0; kk < DK; kk++) {
                *(uint64_t*)&af[p][kk].x[0] = *(const uint64_t*)(qrow + kk * 16 + ((lane >> 4) << 2));
                if (hp_ >= Hq) af[p][kk].x[0] = af[p][kk].x[1] = af[p][kk].x[2] = af[p][kk].x[3] = hbf16(0);
            }
        }
    }

    for (int chunk = 0; chunk < active_end; chunk += SPARSE_CHUNK) {
        int ck = ck_all - chunk;
        if (ck > SPARSE_CHUNK) ck = SPARSE_CHUNK;

        // Gather K chunk into LDS: k_lds[n * KLD + d] = K[b][idx[chunk+n]][d].
        // Only the tail chunk needs zero padding (rows >= ck are never
        // consumed by the masked epilogue).
        if (ck < SPARSE_CHUNK) {
            for (int i = threadIdx.x; i < (SPARSE_CHUNK - ck) * KLD; i += 256) k_lds[(size_t)ck * KLD + i] = hbf16(0);
        }
        constexpr int K_CHUNKS = DK * 2;
        if constexpr (K_CHUNKS <= 64) {
            for (int n = warp; n < ck; n += SPARSE_NWARPS) {
                int idx = idx_lds[chunk + n];
                if (idx < 0 || idx >= (topk_indices_global ? B * Sk : Sk)) idx = 0;
                if (lane < K_CHUNKS) {
                    __builtin_amdgcn_raw_buffer_load_lds(
                        k_desc,
                        (__attribute__((address_space(3))) int*)(k_lds + (size_t)n * KLD),
                        16,
                        idx * (D * 2) + lane * 16,
                        0,
                        0,
                        0);
                }
            }
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        } else {
            for (int u = threadIdx.x; u < ck * K_CHUNKS; u += 256) {
                int n   = u / K_CHUNKS;
                int d8  = u % K_CHUNKS;
                int idx = idx_lds[chunk + n];
                if (idx < 0 || idx >= (topk_indices_global ? B * Sk : Sk)) idx = 0;
                const bf16* src   = k_batch + (size_t)idx * D + d8 * 8;
                bf16* dst         = (bf16*)(k_lds + (size_t)n * KLD + d8 * 8);
                ((float2*)dst)[0] = ((const float2*)src)[0];
                ((float2*)dst)[1] = ((const float2*)src)[1];
            }
        }
        __syncthreads();

        int ntiles = (ck + 15) >> 4;
#    pragma unroll
        for (int p = 0; p < SGM_MAXP; p++) {
            if (p >= n_hpass) continue;
            DUFragment<accumulator, 16, 16, 16, float> acc[2];
#    pragma unroll
            for (int nt = 0; nt < 2; nt++)
                if (nt < ntiles) du_fill_fragment(acc[nt], 0.0f);

// K-loop over the D dimension (16 per MMAC step), fully unrolled
// so the hoisted A fragments stay in registers.
#    pragma unroll
            for (int kk = 0; kk < DK; kk++) {
#    pragma unroll
                for (int nt = 0; nt < 2; nt++) {
                    if (nt < ntiles) {
                        DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> bfr;
                        du_load_matrix_sync(bfr, k_lds + (size_t)(nt * 16) * KLD + kk * 16, KLD);
                        if (r0ok[p]) { du_mma_sync(acc[nt], af[p][kk], bfr, acc[nt]); }
                    }
                }
            }

// Epilogue: per-element f(), reduce over the 16 rows, add to score[].
#    pragma unroll
            for (int nt = 0; nt < 2; nt++) {
                if (nt >= ntiles) continue;
                float v0, v1, v2, v3;
                if (MODE == 1) {
                    v0 = expf(acc[nt].x[0] * scale - head_a[p]);
                    v1 = expf(acc[nt].x[1] * scale - head_a[p]);
                    v2 = expf(acc[nt].x[2] * scale - head_a[p]);
                    v3 = expf(acc[nt].x[3] * scale - head_a[p]);
                } else {
                    float d0 = acc[nt].x[0] * scale;
                    float d1 = acc[nt].x[1] * scale;
                    float d2 = acc[nt].x[2] * scale;
                    float d3 = acc[nt].x[3] * scale;
                    v0       = (d0 > 0.0f ? d0 : 0.0f) * head_a[p];
                    v1       = (d1 > 0.0f ? d1 : 0.0f) * head_a[p];
                    v2       = (d2 > 0.0f ? d2 : 0.0f) * head_a[p];
                    v3       = (d3 > 0.0f ? d3 : 0.0f) * head_a[p];
                }
#    pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    v0 += __shfl_xor(v0, off);
                    v1 += __shfl_xor(v1, off);
                    v2 += __shfl_xor(v2, off);
                    v3 += __shfl_xor(v3, off);
                }
                if ((lane & 15) == 0) {
                    int g   = lane >> 4;
                    int col = nt * 16 + g;
                    if (col < ck) atomicAdd(&score[chunk + col], v0);
                    if (col + 4 < ck) atomicAdd(&score[chunk + col + 4], v1);
                    if (col + 8 < ck) atomicAdd(&score[chunk + col + 8], v2);
                    if (col + 12 < ck) atomicAdd(&score[chunk + col + 12], v3);
                }
            }
        }
        __syncthreads();
    }

    // Mask invalid keys and write raw (this block's slice).
    for (int t = threadIdx.x; t < ck_all; t += 256) {
        int idx = idx_lds[t];
        float v = score[t];
        if (idx < 0 || idx >= (topk_indices_global ? B * Sk : Sk)) v = (MODE == 0) ? -INFINITY : 0.0f;
        raw[(size_t)row * topk + t0 + t] = v;
    }

    // ---- Fused normalization epilogue (single launch) ---------------------
    // Identical to sparse_gather_mmac_kernel: the last block for the row
    // normalizes the whole row in place (see the LDS-Q kernel for details).
    __threadfence();
    __syncthreads();
    __shared__ int last_block;
    if (threadIdx.x == 0) { last_block = (atomicAdd(&row_count[row], 1) == n_slices - 1); }
    __syncthreads();
    if (last_block) {
        float* rrow = raw + (size_t)row * topk;
        __shared__ float red[256];
        if (MODE == 1) {
            float sum = 0.0f;
            for (int t = threadIdx.x; t < topk; t += 256) sum += rrow[t];
            if constexpr (MMAC_REDUCE && DK <= 16) {
                sum = hip_dsa_reduce::sum_block256(sum, red);
            } else {
                red[threadIdx.x] = sum;
                __syncthreads();
                for (int st = 1; st < 256; st <<= 1) {
                    int idx = threadIdx.x * st * 2;
                    if (idx + st < 256) red[idx] += red[idx + st];
                    __syncthreads();
                }
                sum = red[0];
            }
            {
                // Match the reference's denominator.clamp(min=1e-12), including tiny rows.
                const float inv = 1.0f / (isnan(sum) ? sum : fmaxf(sum, 1e-12f));
                for (int t = threadIdx.x; t < topk; t += 256) rrow[t] *= inv;
            }
        } else {
            float maxv = -INFINITY;
            for (int t = threadIdx.x; t < topk; t += 256) {
                const float v = rrow[t];
                if (v > maxv) maxv = v;
            }
            red[threadIdx.x] = maxv;
            __syncthreads();
            for (int st = 1; st < 256; st <<= 1) {
                int idx = threadIdx.x * st * 2;
                if (idx + st < 256 && red[idx + st] > red[idx]) red[idx] = red[idx + st];
                __syncthreads();
            }
            maxv = red[0];
            // Every wave must read the maximum before red is reused for the sum.
            __syncthreads();
            float sum = 0.0f;
            for (int t = threadIdx.x; t < topk; t += 256) {
                const float e  = (maxv == -INFINITY ? 0.0f : expf(rrow[t] - maxv));
                rrow[t]        = e;
                sum           += e;
            }
            red[threadIdx.x] = sum;
            __syncthreads();
            for (int st = 1; st < 256; st <<= 1) {
                int idx = threadIdx.x * st * 2;
                if (idx + st < 256) red[idx] += red[idx + st];
                __syncthreads();
            }
            sum                 = red[0] + 1e-30f;
            const float inv_sum = 1.0f / sum;
            for (int t = threadIdx.x; t < topk; t += 256) rrow[t] *= inv_sum;
        }
    }
}

#else  // gfx906 / gfx926: no MMAC intrinsics — never launched at runtime.

template<int MODE>
static __global__ void __launch_bounds__(256)
    sparse_gather_mmac_kernel(const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ w,
                              const float* __restrict__ lse, const int* __restrict__ idxs, float* __restrict__ raw,
                              int* __restrict__ row_count, int n_slices, int B, int Sq, int Sk, int Hq, int D, int topk,
                              float scale, bool topk_indices_global) {}

template<int MODE, int DK, bool MMAC_REDUCE = false>
static __global__ void __launch_bounds__(256)
    sparse_gather_mmac_kernel_g(const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ w,
                                const float* __restrict__ lse, const int* __restrict__ idxs, float* __restrict__ raw,
                                int* __restrict__ row_count, int n_slices, int B, int Sq, int Sk, int Hq, int D,
                                int topk, float scale, bool topk_indices_global) {}

#endif  // supported gfx archs

namespace ftrain {
namespace dsa {
namespace {

template<class Implementation, int MODE, int WIDTH, int HEADS>
static bool launch_sparse_gather_mmac(hipStream_t stream, const void* q, const void* k, const void* w, const float* lse,
                                      const int* topk_idxs, float* raw, int* row_count, int B, int Sq, int Sk, int Hq,
                                      int D, int topk, float scale, bool topk_indices_global);
template<class Implementation, int WIDTH, int HEADS>
static bool launch_sparse_indexer_predict_mmac(hipStream_t stream, const void* q, const void* k, const void* w,
                                               const int* topk_idxs, float* raw, int* row_count, int B, int Sq, int Sk,
                                               int Hq, int D, int topk, float sm_scale, bool topk_indices_global);

template<class Implementation, int WIDTH, int HEADS>
static bool launch_sparse_indexer_predict(hipStream_t stream, const void* q, const void* k, const void* w,
                                          const int* topk_idxs, float* predict, int* row_count, int B, int Sq, int Sk,
                                          int Hq, int D, int topk, float sm_scale, bool topk_indices_global) {
    // Fused MMAC gather-GEMM path (tensor core) only; no non-fused fallback.
    // Hq may exceed 64 and D may be 512 (DSv4-flash/pro): the dispatcher picks
    // the LDS-Q kernel or the global-A kernel variant as the shape requires.
    if (!launch_sparse_indexer_predict_mmac<Implementation, WIDTH, HEADS>(
            stream, q, k, w, topk_idxs, predict, row_count, B, Sq, Sk, Hq, D, topk, sm_scale, topk_indices_global)) {
        return false;
    }
    {
        const hipError_t status = hipGetLastError();
        if (status != hipSuccess) {
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                         "bf16_sparse_indexer_predict HIP call failed: %s",
                         hipGetErrorString(status));
        }
    }
    return true;
}

template<class Implementation, int MODE, int WIDTH, int HEADS>
static bool launch_sparse_gather_mmac(hipStream_t stream, const void* q, const void* k, const void* w, const float* lse,
                                      const int* topk_idxs, float* raw, int* row_count, int B, int Sq, int Sk, int Hq,
                                      int D, int topk, float scale, bool topk_indices_global) {
    int n_rows   = B * Sq;
    int n_slices = (topk + SPARSE_CSLICE - 1) / SPARSE_CSLICE;

    int Hq_pad = (Hq + 15) & ~15;

    // Global-Q and LDS-Q are distinct registered primitives. Configuration
    // has already bound the Global-Q width specialization for this record.
    size_t shm_g = (size_t)SPARSE_CHUNK * (D + 8) * 2 + (size_t)SPARSE_CSLICE * 8;
    if constexpr ((Implementation::kGlobalQ)) {
        hipLaunchKernelGGL((sparse_gather_mmac_kernel_g<MODE, WIDTH / 16, Implementation::kMmacReduce>),
                           dim3(n_rows, n_slices),
                           256,
                           shm_g,
                           stream,
                           (const bf16*)q,
                           (const bf16*)k,
                           (const bf16*)w,
                           lse,
                           topk_idxs,
                           raw,
                           row_count,
                           n_slices,
                           B,
                           Sq,
                           Sk,
                           Hq,
                           D,
                           topk,
                           scale,
                           topk_indices_global);

        {
            const hipError_t status = hipGetLastError();
            if (status != hipSuccess) {
                FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                             "bf16_sparse_indexer_predict HIP call failed: %s",
                             hipGetErrorString(status));
            }
        }
        return true;
    }
    size_t shm_lds = (size_t)Hq_pad * (D + 8) * 2 + SPARSE_CHUNK * (D + 8) * 2 + (size_t)SPARSE_CSLICE * 8;
    if constexpr ((Implementation::kLdsQ)) {
        hipLaunchKernelGGL((sparse_gather_mmac_kernel<MODE>),
                           dim3(n_rows, n_slices),
                           256,
                           shm_lds,
                           stream,
                           (const bf16*)q,
                           (const bf16*)k,
                           (const bf16*)w,
                           lse,
                           topk_idxs,
                           raw,
                           row_count,
                           n_slices,
                           B,
                           Sq,
                           Sk,
                           Hq,
                           D,
                           topk,
                           scale,
                           topk_indices_global);
        {
            const hipError_t status = hipGetLastError();
            if (status != hipSuccess) {
                FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                             "bf16_sparse_indexer_predict HIP call failed: %s",
                             hipGetErrorString(status));
            }
        }
        return true;
    }
    return false;
}

template<class Implementation, int WIDTH, int HEADS>
static bool launch_sparse_indexer_predict_mmac(hipStream_t stream, const void* q, const void* k, const void* w,
                                               const int* topk_idxs, float* raw, int* row_count, int B, int Sq, int Sk,
                                               int Hq, int D, int topk, float sm_scale, bool topk_indices_global) {
    // The binding owns a fresh, zeroed counter for this in-flight call.
    return launch_sparse_gather_mmac<Implementation, 0, WIDTH, HEADS>(
        stream, q, k, w, nullptr, topk_idxs, raw, row_count, B, Sq, Sk, Hq, D, topk, sm_scale, topk_indices_global);
}
}  // namespace

void bf16SparseIndexerPredictZeroWorkspace(hipStream_t stream, void* memory, std::uint64_t bytes) {
    if (bytes == 0) { return; }
    const hipError_t status = hip_dsa_numeric::zero_workspace(memory, bytes, stream);
    if (status != hipSuccess) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "Workspace zero-fill failed: %s", hipGetErrorString(status));
    }
}

}  // namespace dsa
}  // namespace ftrain

namespace ftrain {
namespace dsa {

// File-local launch check: observe each stage before a later HIP call can clear its error.
#define SPARSE_INDEXER_PREDICT_CHECKED_LAUNCH(kernel, ...)                   \
    do {                                                                     \
        hipLaunchKernelGGL(kernel, __VA_ARGS__);                             \
        const hipError_t launch_status = hipGetLastError();                  \
        if (launch_status != hipSuccess) {                                   \
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,                       \
                         "bf16_sparse_indexer_predict %s launch failed: %s", \
                         #kernel,                                            \
                         hipGetErrorString(launch_status));                  \
        }                                                                    \
    } while (0)

template<class Implementation, int WIDTH, int HEADS>
bool launchBf16SparseIndexerPredict(hipStream_t stream, const void* q, const void* k, const void* w,
                                    const int* topk_indices, float* predict, int* row_count, int batch,
                                    int query_length, int key_length, int query_heads, int head_dim,
                                    int selection_width, float sm_scale, bool topk_indices_global) {
    if constexpr (Implementation::kWideGlobal && !Implementation::kWideGlobalShared) {
        static_assert(HEADS == 32 || HEADS == 64);
        constexpr int threads = HEADS == 32 ? 128 : 256;
        SPARSE_INDEXER_PREDICT_CHECKED_LAUNCH((hip_dsa_index_predict_single::index_score<HEADS, 3, threads, true>),
                                              dim3(query_length),
                                              threads,
                                              0,
                                              stream,
                                              static_cast<const __hip_bfloat16*>(q),
                                              static_cast<const __hip_bfloat16*>(k),
                                              static_cast<const __hip_bfloat16*>(w),
                                              topk_indices,
                                              predict,
                                              nullptr,
                                              query_length,
                                              key_length,
                                              selection_width,
                                              1,
                                              sm_scale,
                                              nullptr);
        return true;
    } else if constexpr (Implementation::kWideGlobalShared || Implementation::kSingle || Implementation::kShared ||
                         Implementation::kSharedNormCache) {
        static_assert(HEADS == 16 || HEADS == 32 || HEADS == 64, "unsupported sparse predict fast-path HEADS");
        const int B = batch, Sq = query_length, Sk = key_length, Hq = query_heads, topk = selection_width;
        const int* topk_idxs = topk_indices;
        using namespace hip_dsa_index_predict_single;
        // Small/native-head and short inputs need no cross-query classifier.
        // This kernel preserves NaNs through ReLU and masks holes after softmax.
        if constexpr ((Implementation::kSingle)) {
#define SINGLE(H)                                                                     \
    SPARSE_INDEXER_PREDICT_CHECKED_LAUNCH((index_score<H, 3, (H <= 32 ? 128 : 256)>), \
                                          dim3(B* Sq),                                \
                                          dim3(H <= 32 ? 128 : 256),                  \
                                          0,                                          \
                                          stream,                                     \
                                          (const bf*)q,                               \
                                          (const bf*)k,                               \
                                          (const bf*)w,                               \
                                          topk_idxs,                                  \
                                          predict,                                    \
                                          nullptr,                                    \
                                          Sq,                                         \
                                          Sk,                                         \
                                          topk,                                       \
                                          1,                                          \
                                          sm_scale,                                   \
                                          nullptr)
            SINGLE(HEADS);
#undef SINGLE

            return true;
        }
        SPARSE_INDEXER_PREDICT_CHECKED_LAUNCH(
            check_predict_shared_indices, dim3((Sq + 3) / 4, B), 256, 0, stream, topk_idxs, row_count, Sq, topk, Sk);
        // A request can contain all three group kinds, so submit all three passes.
        // Their device entry guards partition output rows: SHARED accepts flag 1,
        // PREFIX (or NormCache) accepts flag 3, and RUN accepts flag 0. Each row
        // is written by exactly one pass; topk_idxs is read-only throughout.
        // Selecting a single pass here by HEADS would leave other groups unwritten.
#define SHARED(H)                                                                             \
    SPARSE_INDEXER_PREDICT_CHECKED_LAUNCH(                                                    \
        (hip_dsa_index_predict_shared::                                                       \
             index_score<H, 3, 256, false, false, false, Implementation::kWideGlobalShared>), \
        dim3((Sq + 3) / 4, B),                                                                \
        256,                                                                                  \
        0,                                                                                    \
        stream,                                                                               \
        (const bf*)q,                                                                         \
        (const bf*)k,                                                                         \
        (const bf*)w,                                                                         \
        topk_idxs,                                                                            \
        predict,                                                                              \
        nullptr,                                                                              \
        Sq,                                                                                   \
        Sk,                                                                                   \
        topk,                                                                                 \
        1,                                                                                    \
        sm_scale,                                                                             \
        nullptr,                                                                              \
        nullptr,                                                                              \
        nullptr,                                                                              \
        0,                                                                                    \
        row_count)
        SHARED(HEADS);
#undef SHARED
#define PREFIX(H, UNIT)                                                                                               \
    SPARSE_INDEXER_PREDICT_CHECKED_LAUNCH(                                                                            \
        (hip_dsa_index_predict_shared::index_score<H, 3, 256, false, true, UNIT, Implementation::kWideGlobalShared>), \
        dim3((Sq + 3) / 4, B),                                                                                        \
        256,                                                                                                          \
        0,                                                                                                            \
        stream,                                                                                                       \
        (const bf*)q,                                                                                                 \
        (const bf*)k,                                                                                                 \
        (const bf*)w,                                                                                                 \
        topk_idxs,                                                                                                    \
        predict,                                                                                                      \
        nullptr,                                                                                                      \
        Sq,                                                                                                           \
        Sk,                                                                                                           \
        topk,                                                                                                         \
        1,                                                                                                            \
        sm_scale,                                                                                                     \
        nullptr,                                                                                                      \
        nullptr,                                                                                                      \
        nullptr,                                                                                                      \
        0,                                                                                                            \
        row_count)
        const bool unit_scale_full_tiles = sm_scale == 1.f && topk % 64 == 0;
        if constexpr (HEADS == 32 && Implementation::kSharedNormCache) {
            const auto prefix = [&](auto unit) {
                SPARSE_INDEXER_PREDICT_CHECKED_LAUNCH(
                    (hip_dsa_index_predict_shared::
                         index_score_norm_cache<32, 3, 256, false, true, decltype(unit)::value>),
                    dim3((Sq + 3) / 4, B),
                    256,
                    0,
                    stream,
                    (const bf*)q,
                    (const bf*)k,
                    (const bf*)w,
                    topk_idxs,
                    predict,
                    nullptr,
                    Sq,
                    Sk,
                    topk,
                    1,
                    sm_scale,
                    nullptr,
                    nullptr,
                    nullptr,
                    0,
                    row_count);
            };
            if (unit_scale_full_tiles)
                prefix(std::true_type{});
            else
                prefix(std::false_type{});
        } else if constexpr (HEADS == 64) {
            if (unit_scale_full_tiles) {
                PREFIX(64, true);
            } else {
                PREFIX(64, false);
            }
        } else {
            PREFIX(HEADS, false);
        }
#undef PREFIX

        if constexpr (HEADS == 64) {
            const auto run_wide_scatter = [&] {
                SPARSE_INDEXER_PREDICT_CHECKED_LAUNCH(
                    (index_score<64, 3, 256, false, true, Implementation::kWideGlobalShared>),
                    dim3(Sq),
                    dim3(256),
                    0,
                    stream,
                    static_cast<const __hip_bfloat16*>(q),
                    static_cast<const __hip_bfloat16*>(k),
                    static_cast<const __hip_bfloat16*>(w),
                    topk_idxs,
                    predict,
                    nullptr,
                    Sq,
                    Sk,
                    topk,
                    1,
                    sm_scale,
                    row_count);
            };
            if constexpr (Implementation::kWideGlobalShared) {
                // B=1 gives global and local K indices the same physical pool.
                // As in the local path, the classifier partitions shared, prefix,
                // and scattered groups before the ring-staged scatter launch.
                run_wide_scatter();
                return true;
            } else {
                constexpr int max_key_rows = std::numeric_limits<int32_t>::max() / (128 * sizeof(bf));
                const bool csa_4k          = Sq == 4096 && (Sk == 1024 || Sk == 2048);
                if (!topk_indices_global && B == 1 && topk == 512 && Sq >= 4096 && (csa_4k || Sk >= 16384) &&
                    Sk <= max_key_rows && (ftrain::currentDevice().arch == "gfx938")) {
                    run_wide_scatter();
                    return true;
                }
            }
        }

        if constexpr (HEADS == 32) {
            if (!topk_indices_global && B == 1 && Sq == 4096 && Sk == 4096 && topk == 2048 &&
                (ftrain::currentDevice().arch == "gfx936" || ftrain::currentDevice().arch == "gfx938")) {
#if __clang_major__ >= 22
                if (sm_scale == 1.f) {
                    SPARSE_INDEXER_PREDICT_CHECKED_LAUNCH(index_score_bitmap_selected,
                                                          dim3(Sq / 8),
                                                          512,
                                                          0,
                                                          stream,
                                                          static_cast<const bf*>(q),
                                                          static_cast<const bf*>(k),
                                                          static_cast<const bf*>(w),
                                                          topk_idxs,
                                                          predict,
                                                          row_count);
                }
#endif
                constexpr int stripes = 2;
                SPARSE_INDEXER_PREDICT_CHECKED_LAUNCH(index_score_wave_local,
                                                      dim3(Sq, stripes),
                                                      128,
                                                      0,
                                                      stream,
                                                      static_cast<const bf*>(q),
                                                      static_cast<const bf*>(k),
                                                      static_cast<const bf*>(w),
                                                      topk_idxs,
                                                      predict,
                                                      Sk,
                                                      sm_scale,
                                                      row_count);
                SPARSE_INDEXER_PREDICT_CHECKED_LAUNCH(
                    normalize_striped_scores, dim3(Sq), 64, 0, stream, topk_idxs, predict, Sq, Sk, row_count);
                return true;
            }
        }

#define RUN(H)                                                                        \
    SPARSE_INDEXER_PREDICT_CHECKED_LAUNCH((index_score<H, 3, (H <= 32 ? 128 : 256)>), \
                                          dim3(B* Sq),                                \
                                          dim3(H <= 32 ? 128 : 256),                  \
                                          0,                                          \
                                          stream,                                     \
                                          (const bf*)q,                               \
                                          (const bf*)k,                               \
                                          (const bf*)w,                               \
                                          topk_idxs,                                  \
                                          predict,                                    \
                                          nullptr,                                    \
                                          Sq,                                         \
                                          Sk,                                         \
                                          topk,                                       \
                                          1,                                          \
                                          sm_scale,                                   \
                                          row_count)
        RUN(HEADS);
#undef RUN

        return true;
    } else {
        return launch_sparse_indexer_predict<Implementation, WIDTH, HEADS>(stream,
                                                                           q,
                                                                           k,
                                                                           w,
                                                                           topk_indices,
                                                                           predict,
                                                                           row_count,
                                                                           batch,
                                                                           query_length,
                                                                           key_length,
                                                                           query_heads,
                                                                           head_dim,
                                                                           selection_width,
                                                                           sm_scale,
                                                                           topk_indices_global);
    }
}
#undef SPARSE_INDEXER_PREDICT_CHECKED_LAUNCH

// Explicit fixed launch instances used by the C++ configuration code.
#define FTRAIN_INSTANTIATE_LAUNCH(Implementation, WIDTH, HEADS)                                         \
    template bool launchBf16SparseIndexerPredict<Implementation, WIDTH, HEADS>(hipStream_t stream,      \
                                                                               const void* q,           \
                                                                               const void* k,           \
                                                                               const void* w,           \
                                                                               const int* topk_indices, \
                                                                               float* predict,          \
                                                                               int* row_count,          \
                                                                               int batch,               \
                                                                               int query_length,        \
                                                                               int key_length,          \
                                                                               int query_heads,         \
                                                                               int head_dim,            \
                                                                               int selection_width,     \
                                                                               float sm_scale,          \
                                                                               bool topk_indices_global);
#define FTRAIN_INSTANTIATE_LAUNCH_SET_1(Implementation, HEADS) \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 128, HEADS);     \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 256, HEADS);     \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 448, HEADS);     \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 512, HEADS);     \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 576, HEADS);     \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, 64, HEADS);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseIndexerPredict, 128, 0);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseIndexerPredict, 128, 128);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseIndexerPredict, 128, 16);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseIndexerPredict, 128, 32);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseIndexerPredict, 128, 64);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseIndexerPredict, 128, 8);
FTRAIN_INSTANTIATE_LAUNCH_SET_1(Bf16SparseIndexerPredictGlobalQ, 0);
FTRAIN_INSTANTIATE_LAUNCH_SET_1(Bf16SparseIndexerPredictGlobalQ, 128);
FTRAIN_INSTANTIATE_LAUNCH_SET_1(Bf16SparseIndexerPredictGlobalQ, 16);
FTRAIN_INSTANTIATE_LAUNCH_SET_1(Bf16SparseIndexerPredictGlobalQ, 32);
FTRAIN_INSTANTIATE_LAUNCH_SET_1(Bf16SparseIndexerPredictGlobalQ, 64);
FTRAIN_INSTANTIATE_LAUNCH_SET_1(Bf16SparseIndexerPredictGlobalQ, 8);
FTRAIN_INSTANTIATE_LAUNCH_SET_1(Bf16SparseIndexerPredictGlobalQMmacReduce, 0);
FTRAIN_INSTANTIATE_LAUNCH_SET_1(Bf16SparseIndexerPredictGlobalQMmacReduce, 128);
FTRAIN_INSTANTIATE_LAUNCH_SET_1(Bf16SparseIndexerPredictGlobalQMmacReduce, 16);
FTRAIN_INSTANTIATE_LAUNCH_SET_1(Bf16SparseIndexerPredictGlobalQMmacReduce, 32);
FTRAIN_INSTANTIATE_LAUNCH_SET_1(Bf16SparseIndexerPredictGlobalQMmacReduce, 64);
FTRAIN_INSTANTIATE_LAUNCH_SET_1(Bf16SparseIndexerPredictGlobalQMmacReduce, 8);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseIndexerPredictShared, 128, 16);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseIndexerPredictShared, 128, 32);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseIndexerPredictShared, 128, 64);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseIndexerPredictSharedNormCache, 128, 16);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseIndexerPredictSharedNormCache, 128, 32);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseIndexerPredictSharedNormCache, 128, 64);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseIndexerPredictWideGlobal, 128, 32);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseIndexerPredictWideGlobal, 128, 64);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseIndexerPredictWideGlobalShared, 128, 64);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseIndexerPredictSingle, 128, 16);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseIndexerPredictSingle, 128, 32);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseIndexerPredictSingle, 128, 64);
#undef FTRAIN_INSTANTIATE_LAUNCH_SET_1
#undef FTRAIN_INSTANTIATE_LAUNCH

}  // namespace dsa
}  // namespace ftrain
