// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <math.h>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/mmac_device.hpp"
#include "flash_train/dsa/sparse_attn_bwd/bf16_sparse_attn_bwd.hpp"

#if FTRAIN_DSA_SUPPORTED_DEVICE
#    include <du_mma.h>
#    include <hipcub/block/block_radix_sort.hpp>
#    include <hipcub/block/block_scan.hpp>
#endif

#define SAF_THREADS 256
#define SAF_HBLK 64
#define SAF_MAX_D 576

namespace hip_dsa_numeric {

__device__ __forceinline__ static uint16_t bf16_rne(float value) { return __builtin_bit_cast(uint16_t, (__bf16)value); }

__device__ __forceinline__ static uint32_t bf16_pair(float lo, float hi) {
#if defined(__gfx938__)
    // Exact call shape from the local Hygon FlashMLA and FlashAttention sources.
    // gfx936 lacks hcu-bf16-insts; use the verified compiler lowering below.
    auto bits = __builtin_hcu_cvt_pk_bf16_f32(0, lo, 0, hi, 0);
    return __builtin_bit_cast(uint32_t, bits);
#else
    using Float2  = float __attribute__((ext_vector_type(2)));
    using BFloat2 = __bf16 __attribute__((ext_vector_type(2)));
    BFloat2 bits  = __builtin_convertvector((Float2){lo, hi}, BFloat2);
    return __builtin_bit_cast(uint32_t, bits);
#endif
}
}  // namespace hip_dsa_numeric

namespace hip_dsa_numeric {

__device__ __forceinline__ static float softmax_exp(float x) {
#pragma clang fp contract(off)
#if FTRAIN_DSA_SUPPORTED_DEVICE
    // Keep DTK's rounded two-part log2(e) reduction. The reduced exp2
    // argument is near [-0.5,0.5] whenever expf has a finite nonzero result,
    // so its generic exp2 underflow adjustment is redundant. The original
    // final expf underflow/overflow cuts remain below. Implicit contraction
    // of (x*hi)-n would change last bits; explicit compensation FMAs remain.
    const float hi = __uint_as_float(0x3fb8aa3bu);
    const float lo = __uint_as_float(0x32a5705fu);
    const float y  = x * hi;
    const float n  = __builtin_rintf(y);
    float r        = __builtin_fmaf(x, hi, -y);
    r              = __builtin_fmaf(x, lo, r);
    const float f  = (y - n) + r;
    int exponent;
    // Match the native conversion used by DTK without an out-of-range C++
    // float-to-int conversion for nonfinite inputs (final cuts below handle them).
    asm("v_cvt_i32_f32 %0, %1" : "=v"(exponent) : "v"(n));
    float z = __builtin_amdgcn_ldexpf(__builtin_amdgcn_exp2f(f), exponent);
    // Preserve DTK's exact final range cuts; only the redundant exp2-input
    // correction is removed. Outside the finite output range, these cuts
    // determine the result. NaNs pass through the same arithmetic path.
    if (x < __uint_as_float(0xc2ce8ed0u)) z = 0.0f;
    if (x > __uint_as_float(0x42b17218u)) z = INFINITY;
    return z;
#else
    return expf(x);
#endif
}
}  // namespace hip_dsa_numeric

// Adapted from fused_dsa/hip_dsa/kernels/sparse_attn_bwd.hip.

typedef uint16_t bf16;

// Cached H128 dQ has an 8,448-byte K region. Keep index residency bounded
// so the extra LDS does not reduce the long-row fallback's capacity.
constexpr int SAF_DQ_INDEX_MAX_TOPK = 2048;
constexpr int C4DecodeStats         = 17;
constexpr int C4RawStats            = 18;

// Keep launch allocation and cached P/dS row layout identical.
template<int HC, int D>
constexpr int saf_dkv_ldm = HC + ((HC == 128 || (HC == 64 && D == 576)) ? 4 : 2);

// Match SM90 preprocess conventions without evaluating inf - inf. Delta is
// computed separately from the supplied O/dO, even for non-finite normalizers.
__device__ __forceinline__ static void saf_backward_normalization(float lse, float sink, float& maximum, float& inverse,
                                                                  float& p_sink) {
    if (lse == INFINITY)
        p_sink = 0.0f;
    else if (lse == sink)
        p_sink = 0.5f;
    else
        p_sink = 1.0f / (1.0f + expf(lse - sink));
    const float kv_lse = lse == -INFINITY ? 0.0f : lse;
    maximum            = fmaxf(kv_lse, sink);
    if (isnan(lse) || isnan(sink)) {
        maximum = NAN;
        inverse = 1.0f;
    } else if (isinf(maximum)) {
        inverse = 1.0f;
    } else {
        inverse = 1.0f / (expf(kv_lse - maximum) + expf(sink - maximum));
    }
}

// Parallel last-N-block cast epilogue for dkv_float (f32 atomics) -> dkv
// (bf16).  Every block fences its dkv/dsink atomics before incrementing
// done_count, so once done_count reaches total all contributions are
// visible device-wide.  The last SAF_CAST_BLOCKS blocks to arrive each cast
// one 1/SAF_CAST_BLOCKS slice: the cast leaves the critical path of the
// kernel instead of serializing in the single final block.  prev is this
// block's atomicAdd return value (arrival order, 0-based).
__device__ __forceinline__ static void saf_multi_cast(const int* done_count, const float* dkv_float, bf16* dkv,
                                                      int T_kv, int D, int total, int prev) {
    constexpr int NC = 32;
    const int ncast  = (total < NC) ? total : NC;
    if (prev < total - ncast) return;
    const int slot = prev - (total - ncast);
    if (threadIdx.x == 0) {
        const volatile int* dc = (const volatile int*)done_count;
        while (dc[0] < total) {}
    }
    __syncthreads();
    const long n4      = ((long)T_kv * D) >> 2;  // D % 16 == 0
    const long per     = (n4 + ncast - 1) / ncast;
    const long s0      = (long)slot * per;
    const long s1      = (s0 + per < n4) ? s0 + per : n4;
    const float4* src4 = (const float4*)dkv_float;
    uint64_t* dst      = (uint64_t*)dkv;  // 4 bf16 packed per u64
    long i             = s0 + threadIdx.x;
    for (; i + 3 * (long)SAF_THREADS < s1; i += 4 * (long)SAF_THREADS) {
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const float4 v                 = src4[i + (long)u * SAF_THREADS];
            const uint64_t b0              = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(v.x);
            const uint64_t b1              = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(v.y);
            const uint64_t b2              = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(v.z);
            const uint64_t b3              = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(v.w);
            dst[i + (long)u * SAF_THREADS] = b0 | (b1 << 16) | (b2 << 32) | (b3 << 48);
        }
    }
    for (; i < s1; i += SAF_THREADS) {
        const float4 v    = src4[i];
        const uint64_t b0 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(v.x);
        const uint64_t b1 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(v.y);
        const uint64_t b2 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(v.z);
        const uint64_t b3 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(v.w);
        dst[i]            = b0 | (b1 << 16) | (b2 << 32) | (b3 << 48);
    }
}

// Fused2 dKV atomics use the MMAC-native interleaved column order inside the
// temporary fp32 buffer: each four-float group contains columns {g,g+4,
// g+8,g+12}.  Convert that private layout back to the public contiguous bf16
// layout while performing the existing final cast.  This keeps the x4 atomic
// path free of the lane-shuffle transpose used by the legacy helper.
__device__ __forceinline__ static void saf_multi_cast_swizzled(const int* done_count, const float* dkv_float, bf16* dkv,
                                                               int T_kv, int D, int total, int prev) {
    constexpr int NC = 32;
    const int ncast  = (total < NC) ? total : NC;
    if (prev < total - ncast) return;
    const int slot = prev - (total - ncast);
    if (threadIdx.x == 0) {
        const volatile int* dc = (const volatile int*)done_count;
        while (dc[0] < total) {}
    }
    __syncthreads();
    const long tiles   = (long)T_kv * (D >> 4);
    const long per     = (tiles + ncast - 1) / ncast;
    const long s0      = (long)slot * per;
    const long s1      = (s0 + per < tiles) ? s0 + per : tiles;
    const float4* src4 = (const float4*)dkv_float;
    uint64_t* dst      = (uint64_t*)dkv;
    for (long tile = s0 + threadIdx.x; tile < s1; tile += SAF_THREADS) {
        const long base4   = tile * 4;
        const float4 a0    = src4[base4 + 0];
        const float4 a1    = src4[base4 + 1];
        const float4 a2    = src4[base4 + 2];
        const float4 a3    = src4[base4 + 3];
        const uint64_t b00 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a0.x);
        const uint64_t b01 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a1.x);
        const uint64_t b02 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a2.x);
        const uint64_t b03 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a3.x);
        const uint64_t b10 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a0.y);
        const uint64_t b11 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a1.y);
        const uint64_t b12 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a2.y);
        const uint64_t b13 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a3.y);
        const uint64_t b20 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a0.z);
        const uint64_t b21 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a1.z);
        const uint64_t b22 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a2.z);
        const uint64_t b23 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a3.z);
        const uint64_t b30 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a0.w);
        const uint64_t b31 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a1.w);
        const uint64_t b32 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a2.w);
        const uint64_t b33 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a3.w);
        const long out8    = tile * 4;
        dst[out8 + 0]      = b00 | (b01 << 16) | (b02 << 32) | (b03 << 48);
        dst[out8 + 1]      = b10 | (b11 << 16) | (b12 << 32) | (b13 << 48);
        dst[out8 + 2]      = b20 | (b21 << 16) | (b22 << 32) | (b23 << 48);
        dst[out8 + 3]      = b30 | (b31 << 16) | (b32 << 32) | (b33 << 48);
    }
}

// Private accumulator layout [key/8, column/16, group, key%8, 4 values].
__device__ __forceinline__ static void saf_multi_cast_keypacked(const int* done_count, const float* dkv_float,
                                                                bf16* dkv, int T_kv, int D, int total, int prev) {
    constexpr int NC = 32;
    const int ncast  = (total < NC) ? total : NC;
    if (prev < total - ncast) return;
    const int slot = prev - (total - ncast);
    if (threadIdx.x == 0) {
        const volatile int* dc = (const volatile int*)done_count;
        while (dc[0] < total) {}
    }
    __syncthreads();
    const long tiles   = (long)T_kv * (D >> 4);
    const long per     = (tiles + ncast - 1) / ncast;
    const long s0      = (long)slot * per;
    const long s1      = (s0 + per < tiles) ? s0 + per : tiles;
    const float4* src4 = (const float4*)dkv_float;
    uint64_t* dst      = (uint64_t*)dkv;
    for (long tile = s0 + threadIdx.x; tile < s1; tile += SAF_THREADS) {
        const long key = tile / (D / 16), col = tile % (D / 16);
        const long base4   = ((key / 8) * (D / 16) + col) * (4 * 8) + key % 8;
        const float4 a0    = src4[base4 + 0];
        const float4 a1    = src4[base4 + 8];
        const float4 a2    = src4[base4 + 16];
        const float4 a3    = src4[base4 + 24];
        const uint64_t b00 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a0.x);
        const uint64_t b01 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a1.x);
        const uint64_t b02 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a2.x);
        const uint64_t b03 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a3.x);
        const uint64_t b10 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a0.y);
        const uint64_t b11 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a1.y);
        const uint64_t b12 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a2.y);
        const uint64_t b13 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a3.y);
        const uint64_t b20 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a0.z);
        const uint64_t b21 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a1.z);
        const uint64_t b22 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a2.z);
        const uint64_t b23 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a3.z);
        const uint64_t b30 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a0.w);
        const uint64_t b31 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a1.w);
        const uint64_t b32 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a2.w);
        const uint64_t b33 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a3.w);
        const long out8    = tile * 4;
        dst[out8 + 0]      = b00 | (b01 << 16) | (b02 << 32) | (b03 << 48);
        dst[out8 + 1]      = b10 | (b11 << 16) | (b12 << 32) | (b13 << 48);
        dst[out8 + 2]      = b20 | (b21 << 16) | (b22 << 32) | (b23 << 48);
        dst[out8 + 3]      = b30 | (b31 << 16) | (b32 << 32) | (b33 << 48);
    }
}

#if FTRAIN_DSA_SUPPORTED_DEVICE

using namespace du::dumma;
typedef __hip_bfloat16 hbf16;
using saf_intx4 = __attribute__((__vector_size__(4 * sizeof(int)))) int;
extern __device__ saf_intx4 saf_raw_buffer_load_i32x4(saf_intx4 srsrc, int voffset, int soffset,
                                                      int glc_slc) __asm("llvm.amdgcn.raw.buffer.load.v4i32");
extern __device__ int saf_raw_buffer_load_i32(saf_intx4 srsrc, int voffset, int soffset,
                                              int glc_slc) __asm("llvm.amdgcn.raw.buffer.load.i32");
extern __device__ unsigned short saf_raw_buffer_load_u16(saf_intx4 resource, int voffset, int soffset,
                                                         int cache) __asm("llvm.amdgcn.raw.buffer.load.i16");

__device__ __forceinline__ unsigned saf_pack_pd_quad(unsigned word, int head) {
#    if defined(__gfx938__)
    // Each head pair exchanges one word. The producer stores the
    // P pair and dS pair in separate dword slots of the original quad.
    const unsigned peer = __builtin_amdgcn_update_dpp(0, word, 0xb1, 15, 15, false);
    return __builtin_amdgcn_perm(peer, word, head & 1 ? 0x03020706u : 0x05040100u);
#    else
    return word;
#    endif
}

// ---------------------------------------------------------------------------
// Streaming (non-temporal) helpers for the packed P/dS workspace.
//
// The (T, topk, H) packed P/dS buffer is written once by the stats pass.
// The dKV/dQ column CTAs stream through it with long reuse distances. Caching it
// in the 8 MB L2 evicts the small, heavily re-read buffers (KV rows for the
// stats QK gather, the BF16 KV rows for the dQ gather) and the FP32 dKV
// atomic accumulator, which costs a large amount of extra DRAM traffic.
// Marking only the workspace traffic non-temporal keeps those hot buffers
// resident.  glc_slc=3 is the encoding clang emits for
// __builtin_nontemporal_load/store (bit0=glc L1 bypass, bit1=slc L2 bypass);
// the accesses stay fully coherent, so results are unchanged.
typedef unsigned int __attribute__((ext_vector_type(4))) saf_u4e;

__device__ __forceinline__ static saf_u4e saf_nt_load_u4(const void* p) {
    return __builtin_nontemporal_load((const saf_u4e*)p);
}
__device__ __forceinline__ static unsigned int saf_nt_load_u32(const void* p) {
    return __builtin_nontemporal_load((const unsigned int*)p);
}
__device__ __forceinline__ static unsigned long long saf_nt_load_u64(const void* p) {
    return __builtin_nontemporal_load((const unsigned long long*)p);
}
__device__ __forceinline__ static void saf_nt_store_u32(void* p, unsigned int v) {
    __builtin_nontemporal_store(v, (unsigned int*)p);
}
// Hygon gfx936/gfx938 expose a native 128-bit global FP32 atomic add.  The dKV
// epilogue below transposes each four-lane MMAC fragment so its output is
// contiguous and can use one x4 atomic instead of four scalar atomics.
using saf_floatx4 = __attribute__((__vector_size__(4 * sizeof(float)))) float;

__device__ __forceinline__ static void saf_atomic_add4(float* dst, saf_floatx4 value) {
#    if defined(__gfx92a__)
#        pragma unroll
    for (int element = 0; element < 4; ++element) atomicAdd(dst + element, value[element]);
#    elif defined(__gfx938__) && __clang_major__ >= 22
    // AICC lowers the legacy HCU builtin to an unsupported vector CAS.
    // dKV does not consume the previous contents of the destination.
    const uint64_t address = reinterpret_cast<uint64_t>(dst);
    asm volatile("global_atomic_add_f32_x4 %0, %1, off" ::"v"(address), "v"(value) : "memory");
#    elif defined(__gfx938__)
    __builtin_hcu_global_atomic_fadd_f32_x4(dst, value);
#    else
    __builtin_amdgcn_global_atomic_fadd_v4f32(reinterpret_cast<saf_floatx4*>(dst), value);
#    endif
}

__device__ __forceinline__ static void saf_atomic_add_mmac_row(float* row16, int g, float x0, float x1, float x2,
                                                               float x3) {
    const float p0 = __shfl_xor(x0, 16, 64);
    const float p1 = __shfl_xor(x1, 16, 64);
    const float p2 = __shfl_xor(x2, 16, 64);
    const float p3 = __shfl_xor(x3, 16, 64);
    const float y0 = (g & 1) ? p1 : x0;
    const float y1 = (g & 1) ? x1 : p0;
    const float y2 = (g & 1) ? p3 : x2;
    const float y3 = (g & 1) ? x3 : p2;
    const float q0 = __shfl_xor(y0, 32, 64);
    const float q1 = __shfl_xor(y1, 32, 64);
    const float q2 = __shfl_xor(y2, 32, 64);
    const float q3 = __shfl_xor(y3, 32, 64);
    saf_floatx4 v;
    v[0] = (g & 2) ? q2 : y0;
    v[1] = (g & 2) ? q3 : y1;
    v[2] = (g & 2) ? y2 : q0;
    v[3] = (g & 2) ? y3 : q1;
    saf_atomic_add4(row16 + 4 * g, v);
}

// The fused2-only variant writes the MMAC's native interleaved four-column
// fragment directly.  Its caller uses saf_multi_cast_swizzled to restore the
// public contiguous layout after all block atomics have arrived.
__device__ __forceinline__ static void saf_atomic_add_mmac_row_swizzled(float* row16, int g, float x0, float x1,
                                                                        float x2, float x3) {
    saf_floatx4 v;
    v[0] = x0;
    v[1] = x1;
    v[2] = x2;
    v[3] = x3;
    saf_atomic_add4(row16 + 4 * g, v);
}

#endif  // supported gfx archs

#if FTRAIN_DSA_SUPPORTED_DEVICE
// ---------------------------------------------------------------------------
// Single-kernel sparse_attn_bwd (dkv + dq fused, grid (T, nslab)).
//
// One block per (query row, 64-head slab) runs ONE pass over the row's topk
// keys.  No stats re-pass: the softmax normalization is recovered from the
// forward's KV-only lse and the sink logit — m = max(lse, sink),
// l = exp(lse-m) + exp(sink-m), P = exp(S*scale - m) / l — and the softmax
// expectation avg = sum_k P_k (dO . K_k) is evaluated as the cheap
// elementwise dot avg = dO . O of the forward output O (K == V, and the
// sink logit has no V so it drops out of avg).  Per-chunk work is therefore
// one S/DV recompute (2 MMACs per 16x16x16 tile) + the dq MMACs + the dkv
// MMACs:
//   P = exp(S*scale - m) * inv_l,  dl = scale * P * (DV - avg)
//   dkv = P^T @ dO + dl^T @ Q  (registers, one atomicAdd per (k, d)),
//   dq  = dl @ K              (registers, written straight out).
// dkv is accumulated in a caller-zeroed (T_kv, D) f32 buffer; the f32->bf16
// cast runs as a tiny separate epilogue (required for fp32-accurate atomic
// accumulation).  Peak memory stays flat: the only extra inputs are the
// fwd's out/lse, and no S/DV workspaces exist.  H may be any value >= 1
// (partial slabs are masked per-lane; dkv tiles are re-distributed across
// the active warps); for H > 64 the slab blocks run in parallel.
// ---------------------------------------------------------------------------

template<int ND, int TOPK = 0, bool COMPACT_VALUES = false>
__global__ static void __launch_bounds__(SAF_THREADS, 1)
    sparse_attn_bwd_fused_kernel(const bf16* __restrict__ q,           // (T, H, D)
                                 const bf16* __restrict__ kv,          // (T_kv, D)
                                 const bf16* __restrict__ out,         // (T, H, D) fwd output (bf16)
                                 const bf16* __restrict__ dout,        // (T, H, D)
                                 const float* __restrict__ lse,        // (T, H) KV-only logsumexp (fwd)
                                 const float* __restrict__ attn_sink,  // (H,)
                                 const int* __restrict__ idxs,         // (T, topk)
                                 const int* __restrict__ topk_length,
                                 float* __restrict__ dkv_float,  // (T_kv, D) f32 (zeroed by caller)
                                 float* __restrict__ dsink,      // (H,) f32 (zeroed by caller)
                                 bf16* __restrict__ dq,          // (T, H, D)
                                 bf16* __restrict__ dkv,         // (T_kv, D) bf16 output
                                 int* __restrict__ done_count,   // zeroed by caller; last-block cast
                                 int T, int H, int D_rt, int T_kv, int topk_rt, float softmax_scale) {
    constexpr int D         = ND * 16;
    constexpr int VALUE_DIM = COMPACT_VALUES ? 512 : D;
    const int topk          = (TOPK > 0) ? TOPK : topk_rt;
    (void)D_rt;
    const int t  = blockIdx.x;
    const int hb = blockIdx.y * SAF_HBLK;  // one (t, 64-head slab) per block
    if (hb >= H) return;
    const int lane = threadIdx.x & 63;
    const int warp = threadIdx.x >> 6;
    const int r0   = warp * 16;
    const int r    = lane & 15;
    const int g    = lane >> 4;
    const int KLD  = D + 8;

    extern __shared__ char smem_raw[];
    hbf16* k_lds  = (hbf16*)smem_raw;              // 16 keys x KLD
    hbf16* pt_lds = (hbf16*)(k_lds + 16 * KLD);    // P^T / dl^T: 4 warps x 256 x 2
    int* idx_lds  = (int*)(pt_lds + 4 * 256 * 2);  // this row's topk indices

    int n_valid_t = topk;
    if (topk_length != NULL) {
        int tl = topk_length[t];
        if (tl < n_valid_t) n_valid_t = tl > 0 ? tl : 0;
    }

    const hbf16* qrow = (const hbf16*)(q + (size_t)t * H * D);
    const hbf16* orow = (const hbf16*)(out + (size_t)t * H * VALUE_DIM);
    const hbf16* drow = (const hbf16*)(dout + (size_t)t * H * VALUE_DIM);
    const int* irow   = idxs + (size_t)t * topk;
    const int ntiles  = (topk + 15) >> 4;

    __shared__ int keys_all_valid;
    if (threadIdx.x == 0) keys_all_valid = (n_valid_t == topk);
    __syncthreads();
    for (int i = threadIdx.x; i < topk; i += SAF_THREADS) {
        const int idx = irow[i];
        idx_lds[i]    = idx;
        if (idx < 0 || idx >= T_kv) atomicExch(&keys_all_valid, 0);
    }
    __syncthreads();

    {
        const int h        = hb + r0 + r;
        const bool lane_ok = (h < H);
        const int hq       = hb + r0;  // first global Q row of this warp

        // Q/dout A-fragments: for D <= 128 (ND <= 8) cache this slab's
        // fragments once — the S/DV MMACs re-read the same 64-head slice
        // every key round.  For larger D the cache would overflow the
        // register file, so reload the two fragments per chunk instead
        // (extra global traffic is cheap next to the spill traffic it
        // avoids).
        constexpr int QD_CACHE = (ND <= 8) ? ND : 2;
        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> qf[QD_CACHE], df[QD_CACHE];
        auto load_qd = [&](int kk,
                           DUFragment<matrix_a, 16, 16, 16, hbf16, row_major>& qfr,
                           DUFragment<matrix_a, 16, 16, 16, hbf16, row_major>& dfr) {
            const int row_h       = lane_ok ? h : (H - 1);  // clamp reads
            const hbf16* qp       = (const hbf16*)(qrow + (size_t)row_h * D + kk * 16);
            *(uint64_t*)&qfr.x[0] = *(const uint64_t*)(qp + (g << 2));
            const hbf16* dp       = (const hbf16*)(drow + (size_t)row_h * VALUE_DIM + kk * 16);
            if (kk * 16 < VALUE_DIM) {
                *(uint64_t*)&dfr.x[0] = *(const uint64_t*)(dp + (g << 2));
            } else {
                dfr.x[0] = dfr.x[1] = dfr.x[2] = dfr.x[3] = hbf16(0);
            }
            if (!lane_ok) {
                qfr.x[0] = qfr.x[1] = qfr.x[2] = qfr.x[3] = hbf16(0);
                dfr.x[0] = dfr.x[1] = dfr.x[2] = dfr.x[3] = hbf16(0);
            }
        };
        if constexpr (ND <= 8) {
#    pragma unroll
            for (int kk = 0; kk < ND; kk++) load_qd(kk, qf[kk], df[kk]);
        }

        // Reuse forward LSE and FP32 dO.O for both dS and d_sink.
        float m = 0.0f, inv_l = 0.0f, P_sink = 0.0f, avg = 0.0f;
        {
            if (lane_ok) {
                const float lse_h  = lse[(size_t)t * H + h];
                const float sink_h = attn_sink[h];
                saf_backward_normalization(lse_h, sink_h, m, inv_l, P_sink);
                {
                    const hbf16* orp = orow + (size_t)h * VALUE_DIM;
                    const hbf16* dr  = drow + (size_t)h * VALUE_DIM;
                    float p          = 0.0f;
#    pragma unroll
                    for (int kk = 0; kk < VALUE_DIM / 16; kk++) {
                        const int c  = kk * 16 + (g << 2);
                        p           += (float)orp[c + 0] * (float)dr[c + 0];
                        p           += (float)orp[c + 1] * (float)dr[c + 1];
                        p           += (float)orp[c + 2] * (float)dr[c + 2];
                        p           += (float)orp[c + 3] * (float)dr[c + 3];
                    }
                    avg = p;
                }
            }
            avg += __shfl_xor(avg, 16);
            avg += __shfl_xor(avg, 32);
        }

        auto ck_for = [&](int kkt) {
            int c = topk - kkt * 16;
            return (c > 16) ? 16 : (c < 0 ? 0 : c);
        };

        // Software-pipelined K staging.  The gather for chunk kt+1 issues
        // into private registers while chunk kt's S/DV MMACs run (the loads
        // are independent of k_lds, so the compiler cannot re-serialize
        // them); after the compute barrier the registers are committed to
        // k_lds.  This hides the gather latency behind the matrix work in a
        // rolled loop (a fully unrolled loop would blow the I-cache).
        constexpr int PREF_MAX = 2 * ((16 * (D / 8) + SAF_THREADS - 1) / SAF_THREADS);
        auto prefetch_keys     = [&](int kt, int ck, uint64_t* regs) -> int {
            int cnt = 0;
            if (keys_all_valid) {
                for (int u = threadIdx.x; u < ck * (D / 8); u += SAF_THREADS) {
                    int n               = u / (D / 8);
                    int d8              = u - n * (D / 8);
                    const int idx       = idx_lds[kt * 16 + n];
                    const uint64_t* src = (const uint64_t*)(kv + (size_t)idx * D + d8 * 8);
                    regs[2 * cnt]       = src[0];
                    regs[2 * cnt + 1]   = src[1];
                    cnt++;
                }
                return cnt;
            }
            for (int u = threadIdx.x; u < ck * (D / 8); u += SAF_THREADS) {
                int n               = u / (D / 8);
                int d8              = u - n * (D / 8);
                const int key       = kt * 16 + n;
                int idx             = idx_lds[key];
                const bool valid    = key < n_valid_t && idx >= 0 && idx < T_kv;
                const int safe_idx  = valid ? idx : 0;
                const uint64_t* src = (const uint64_t*)(kv + (size_t)safe_idx * D + d8 * 8);
                const uint64_t x0 = src[0], x1 = src[1];
                regs[2 * cnt]     = valid ? x0 : 0;
                regs[2 * cnt + 1] = valid ? x1 : 0;
                cnt++;
            }
            return cnt;
        };
        auto commit_keys = [&](int ck, const uint64_t* regs, int cnt) {
            for (int j = 0; j < cnt; j++) {
                int u         = threadIdx.x + j * SAF_THREADS;
                int n         = u / (D / 8);
                int d8        = u - n * (D / 8);
                uint64_t* dst = (uint64_t*)(k_lds + (size_t)n * KLD + d8 * 8);
                dst[0]        = regs[2 * j];
                dst[1]        = regs[2 * j + 1];
            }
            if (ck < 16) {
                for (int u = threadIdx.x; u < 16 * KLD; u += SAF_THREADS) {
                    if (u / KLD >= ck) k_lds[u] = hbf16(0);
                }
            }
        };

        DUFragment<accumulator, 16, 16, 16, float> sacc, dacc;

        // ---- Single pass: S/DV -> P/dl -> dq + dkv per chunk.  The P/dl
        // tiles are staged once (LDS, per-warp regions) and feed both the
        // dq MMACs (own warp's 16 heads) and the dkv MMACs (active warps
        // own contiguous 16-wide d-tile slices; one atomicAdd per (k, d)).
        // H may be any value >= 1: partial slabs keep their valid heads,
        // phantom heads stage 0. ----
        const int nsub = (H - hb + 15) >> 4;
        const int ns   = (nsub < 4) ? nsub : 4;

        // dq accumulator: 16 heads x all D per warp.  All ND fragments are
        // live across the whole key loop; the surrounding passes must leave
        // enough registers for this array to stay resident (otherwise the
        // compiler spills it to memory and dq slows down ~2x).
        DUFragment<accumulator, 16, 16, 16, float> dqacc[ND];
#    pragma unroll
        for (int d16 = 0; d16 < ND; d16++) du_fill_fragment(dqacc[d16], 0.0f);

        {
            uint64_t pref[PREF_MAX];
            int cnt = prefetch_keys(0, ck_for(0), pref);
            commit_keys(ck_for(0), pref, cnt);
        }
        __syncthreads();  // k_lds ready
#    pragma unroll 1
        for (int kt = 0; kt < ntiles; kt++) {
            uint64_t pref[PREF_MAX];
            int cnt       = 0;
            const int nkt = kt + 1;
            if (nkt < ntiles) cnt = prefetch_keys(nkt, ck_for(nkt), pref);
            const int ck = ck_for(kt);

            du_fill_fragment(sacc, 0.0f);
            du_fill_fragment(dacc, 0.0f);
            if (hq < H) {
                if constexpr (ND > 8) {
#    pragma unroll 1
                    for (int kk = 0; kk < ND; kk += 2) {
                        DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> bfr0, bfr1;
                        du_load_matrix_sync(bfr0, k_lds + (size_t)kk * 16, KLD);
                        du_load_matrix_sync(bfr1, k_lds + (size_t)(kk + 1) * 16, KLD);
                        load_qd(kk, qf[0], df[0]);
                        load_qd(kk + 1, qf[1], df[1]);
                        du_mma_sync(sacc, qf[0], bfr0, sacc);
                        du_mma_sync(dacc, df[0], bfr0, dacc);
                        du_mma_sync(sacc, qf[1], bfr1, sacc);
                        du_mma_sync(dacc, df[1], bfr1, dacc);
                    }
                } else {
#    pragma unroll 1
                    for (int kk = 0; kk < ND; kk++) {
                        DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> bfr;
                        du_load_matrix_sync(bfr, k_lds + (size_t)kk * 16, KLD);
                        du_mma_sync(sacc, qf[kk], bfr, sacc);
                        du_mma_sync(dacc, df[kk], bfr, dacc);
                    }
                }
            }
            {
                const int c0 = kt * 16 + g;
                const int c1 = c0 + 4, c2 = c0 + 8, c3 = c0 + 12;
                const bool ok0 = (c0 < n_valid_t) && (idx_lds[c0] >= 0) && (idx_lds[c0] < T_kv);
                const bool ok1 = (c1 < n_valid_t) && (idx_lds[c1] >= 0) && (idx_lds[c1] < T_kv);
                const bool ok2 = (c2 < n_valid_t) && (idx_lds[c2] >= 0) && (idx_lds[c2] < T_kv);
                const bool ok3 = (c3 < n_valid_t) && (idx_lds[c3] >= 0) && (idx_lds[c3] < T_kv);
                // Phantom heads (h >= H) get -inf so their exp(-inf - m) = 0.
                const float s0 = lane_ok ? sacc.x[0] * softmax_scale : -INFINITY;
                const float s1 = lane_ok ? sacc.x[1] * softmax_scale : -INFINITY;
                const float s2 = lane_ok ? sacc.x[2] * softmax_scale : -INFINITY;
                const float s3 = lane_ok ? sacc.x[3] * softmax_scale : -INFINITY;
                const float p0 = (ok0 && lane_ok) ? hip_dsa_numeric::softmax_exp(s0 - m) * inv_l : 0.0f;
                const float p1 = (ok1 && lane_ok) ? hip_dsa_numeric::softmax_exp(s1 - m) * inv_l : 0.0f;
                const float p2 = (ok2 && lane_ok) ? hip_dsa_numeric::softmax_exp(s2 - m) * inv_l : 0.0f;
                const float p3 = (ok3 && lane_ok) ? hip_dsa_numeric::softmax_exp(s3 - m) * inv_l : 0.0f;
                const float d0 = dacc.x[0], d1 = dacc.x[1];
                const float d2 = dacc.x[2], d3 = dacc.x[3];
                // Guard dl so phantom DV slots cannot turn 0 * stale/NaN
                // into NaN that poisons the P/dl tiles.
                const float dl0 = (ok0 && lane_ok) ? p0 * (d0 - avg) * softmax_scale : 0.0f;
                const float dl1 = (ok1 && lane_ok) ? p1 * (d1 - avg) * softmax_scale : 0.0f;
                const float dl2 = (ok2 && lane_ok) ? p2 * (d2 - avg) * softmax_scale : 0.0f;
                const float dl3 = (ok3 && lane_ok) ? p3 * (d3 - avg) * softmax_scale : 0.0f;
                // Stage P^T / dl^T (own warp region; phantom heads stage 0).
                hbf16* pw                     = pt_lds + warp * 256;
                hbf16* dw                     = pt_lds + 4 * 256 + warp * 256;
                pw[(size_t)(g + 0) * 16 + r]  = __float2bfloat16(lane_ok ? p0 : 0.0f);
                pw[(size_t)(g + 4) * 16 + r]  = __float2bfloat16(lane_ok ? p1 : 0.0f);
                pw[(size_t)(g + 8) * 16 + r]  = __float2bfloat16(lane_ok ? p2 : 0.0f);
                pw[(size_t)(g + 12) * 16 + r] = __float2bfloat16(lane_ok ? p3 : 0.0f);
                dw[(size_t)(g + 0) * 16 + r]  = __float2bfloat16(lane_ok ? dl0 : 0.0f);
                dw[(size_t)(g + 4) * 16 + r]  = __float2bfloat16(lane_ok ? dl1 : 0.0f);
                dw[(size_t)(g + 8) * 16 + r]  = __float2bfloat16(lane_ok ? dl2 : 0.0f);
                dw[(size_t)(g + 12) * 16 + r] = __float2bfloat16(lane_ok ? dl3 : 0.0f);
            }
            __syncthreads();  // pt_lds for all warps visible

            // dq: this warp's 16 heads x all D, accumulated in registers
            // (fully unrolled so the k_lds B-fragment loads pipeline across
            // the whole D range).
            if (hq < H) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, col_major> dlf;
                du_load_matrix_sync(dlf, pt_lds + 4 * 256 + warp * 256, 16);
#    pragma unroll
                for (int d16 = 0; d16 < ND; d16++) {
                    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> bfr;
                    du_load_matrix_sync(bfr, k_lds + (size_t)d16 * 16, KLD);
                    du_mma_sync(dqacc[d16], dlf, bfr, dqacc[d16]);
                }
            }

            // dkv: active warps own contiguous 16-wide d-tile slices.
            // The s / t nests are unrolled explicitly (trip counts are
            // runtime, so #pragma unroll is only a hint) so the dO/Q
            // B-fragment global loads pipeline ahead of the MMACs instead
            // of stalling a rolled loop every 2 MMACs.
            if (warp < ns) {
                const int t0   = (warp * ND) / ns;
                const int t1   = ((warp + 1) * ND) / ns;
                const int kidx = idx_lds[kt * 16 + r];
                // kacc groups of 4 keep the accumulator array small enough
                // that dq's 28-fragment accumulator stays in registers.
                for (int tg = t0; tg < t1; tg += 4) {
                    const int t_hi = (tg + 4 < t1) ? tg + 4 : t1;
                    DUFragment<accumulator, 16, 16, 16, float> kacc[4];
#    pragma unroll
                    for (int j = 0; j < 4; j++) du_fill_fragment(kacc[j], 0.0f);
#    pragma unroll
                    for (int s = 0; s < 4; s++) {
                        const int h0s = hb + s * 16;
                        if (h0s >= H) break;
                        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa;
                        du_load_matrix_sync(pa, pt_lds + (size_t)s * 256, 16);
                        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> da;
                        du_load_matrix_sync(da, pt_lds + (size_t)4 * 256 + (size_t)s * 256, 16);
#    pragma unroll
                        for (int j = 0; j < 4; j++) {
                            const int t = tg + j;
                            if (t >= t_hi) break;
                            DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> bb, qb;
                            const hbf16* bp  = drow + (size_t)h0s * VALUE_DIM + (t * 16 + r);
                            const hbf16* qp2 = qrow + (size_t)h0s * D + (t * 16 + r);
                            // Fragment rows are heads h0s + g*4 + j; rows past
                            // H (partial slab, H % 16 != 0) are masked to 0 so
                            // they cannot fault or feed stale data into the
                            // kacc MMAs (their P/dl rows are 0 anyway).
                            const int fr = h0s + (g << 2);
                            bb.x[0] = (fr < H && t * 16 + r < VALUE_DIM) ? bp[(size_t)(g << 2) * VALUE_DIM] : hbf16(0);
                            bb.x[1] = (fr + 1 < H && t * 16 + r < VALUE_DIM) ? bp[((size_t)(g << 2) + 1) * VALUE_DIM]
                                                                             : hbf16(0);
                            bb.x[2] = (fr + 2 < H && t * 16 + r < VALUE_DIM) ? bp[((size_t)(g << 2) + 2) * VALUE_DIM]
                                                                             : hbf16(0);
                            bb.x[3] = (fr + 3 < H && t * 16 + r < VALUE_DIM) ? bp[((size_t)(g << 2) + 3) * VALUE_DIM]
                                                                             : hbf16(0);
                            qb.x[0] = (fr < H) ? qp2[(size_t)(g << 2) * D] : hbf16(0);
                            qb.x[1] = (fr + 1 < H) ? qp2[((size_t)(g << 2) + 1) * D] : hbf16(0);
                            qb.x[2] = (fr + 2 < H) ? qp2[((size_t)(g << 2) + 2) * D] : hbf16(0);
                            qb.x[3] = (fr + 3 < H) ? qp2[((size_t)(g << 2) + 3) * D] : hbf16(0);
                            du_mma_sync(kacc[j], pa, bb, kacc[j]);
                            du_mma_sync(kacc[j], da, qb, kacc[j]);
                        }
                    }
                    if (r < ck && kidx >= 0 && kidx < T_kv) {
#    pragma unroll
                        for (int j = 0; j < 4; j++) {
                            const int t = tg + j;
                            if (t >= t_hi) break;
                            float* pk = dkv_float + (size_t)kidx * D + t * 16;
                            saf_atomic_add_mmac_row(pk, g, kacc[j].x[0], kacc[j].x[1], kacc[j].x[2], kacc[j].x[3]);
                        }
                    }
                }
            }
            __syncthreads();  // k_lds / pt_lds reads done; commit next chunk
            if (nkt < ntiles) commit_keys(ck_for(nkt), pref, cnt);
            __syncthreads();  // next chunk's k_lds visible
        }

        // cuDNN uses the supplied O in the FP32 dO.O reduction for d_sink.

        if (lane_ok && g == 0) { atomicAdd(&dsink[h], -P_sink * avg); }

        // ---- dq epilogue: this slab's 64 heads, coalesced-ish 16B stores ----
        if (lane_ok) {
            bf16* dqbase = dq + ((size_t)t * H + h) * D;
#    pragma unroll
            for (int d16 = 0; d16 < ND; d16++) {
                const int dcol = d16 * 16 + g;
                const float q0 = dqacc[d16].x[0];
                const float q1 = dqacc[d16].x[1];
                const float q2 = dqacc[d16].x[2];
                const float q3 = dqacc[d16].x[3];
                // Same gfx938 MMAC/bit-twiddle aliasing guard as the fwd epilogue.
                dqbase[dcol + 0]  = (q0 != q0) ? (uint16_t)0x7FC0 : hip_dsa_numeric::bf16_rne(q0);
                dqbase[dcol + 4]  = (q1 != q1) ? (uint16_t)0x7FC0 : hip_dsa_numeric::bf16_rne(q1);
                dqbase[dcol + 8]  = (q2 != q2) ? (uint16_t)0x7FC0 : hip_dsa_numeric::bf16_rne(q2);
                dqbase[dcol + 12] = (q3 != q3) ? (uint16_t)0x7FC0 : hip_dsa_numeric::bf16_rne(q3);
            }
        }

        // ---- Last-block cast: dkv_float (fp32 atomics) -> bf16 dkv.  All
        // blocks have committed their dkv/dsink atomics at this point, so
        // the last block to arrive casts the whole buffer in place: the
        // operator stays exactly one kernel launch. ----
        __threadfence();
        __syncthreads();
        __shared__ int fused_last;
        if (threadIdx.x == 0) fused_last = atomicAdd(done_count, 1);
        __syncthreads();
        saf_multi_cast(done_count, dkv_float, dkv, T_kv, D, gridDim.x * gridDim.y, fused_last);
    }
}
// ---------------------------------------------------------------------------
// Workspace sparse_attn_bwd for large D. The stats and D-sliced gradient
// phases exchange P/dl through block-owned global workspaces.
//
// Pass 1 caches Q/dO fragments, recomputes S/DV, and writes transposed bf16
// P/dl workspaces while accumulating dsink. Pass 2 consumes those workspaces
// for dkv atomics and accumulates dq one D slice at a time.
// The last gradient block performs the f32->bf16 dkv cast.
// ---------------------------------------------------------------------------
// PHASE=0 keeps the legacy single-launch path.  PHASE=1/2 split the exact
// same algorithm at the workspace boundary so the two phases receive
// independent register allocation; the hot D=512 shapes use this path.
#    if defined(__gfx938__)
// Keep the entire FP32 recurrence in MMAC's 4-interleaved C/D layout.
template<typename OperandA, typename OperandB>
__device__ __forceinline__ void saf_mmac_bf16_lit(DUFragment<accumulator, 16, 16, 16, float>& d, const OperandA& a,
                                                  const OperandB& b,
                                                  const DUFragment<accumulator, 16, 16, 16, float>& c) {
    using S4                      = short __attribute__((ext_vector_type(4)));
    using F4                      = float __attribute__((ext_vector_type(4)));
    const S4 ax                   = *reinterpret_cast<const S4*>(a.x);
    const S4 bx                   = *reinterpret_cast<const S4*>(b.x);
    const F4 cx                   = *reinterpret_cast<const F4*>(c.x);
    __DU_MMA_VOLATILE__ auto temp = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(ax, bx, cx, true, false);
    d.x[0]                        = temp[0];
    d.x[1]                        = temp[1];
    d.x[2]                        = temp[2];
    d.x[3]                        = temp[3];
}
#    endif

#    if defined(__gfx938__)
namespace hip_dsa_stats_packed {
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
#        pragma clang fp contract(off)
    const float hi = __uint_as_float(0x3fb8aa3bu), lo = __uint_as_float(0x32a5705fu);
    const saf_f2 y = saf_pk_mul(x, (saf_f2){hi, hi});
    const saf_f2 n = {__builtin_rintf(y[0]), __builtin_rintf(y[1])};
    // First compensation retains scalar negate operands; packed negation would
    // cost two extra instructions. Pair the independent second FMA and finaladd.
    saf_f2 r       = {__builtin_fmaf(x[0], hi, -y[0]), __builtin_fmaf(x[1], hi, -y[1])};
    r              = saf_pk_fma(x, (saf_f2){lo, lo}, r);
    const saf_f2 f = saf_pk_add((saf_f2){y[0] - n[0], y[1] - n[1]}, r);
    saf_f2 z;
#        pragma unroll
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

__device__ __forceinline__ saf_f2 saf_bounded_exp_pair(saf_f2 x) {
#        pragma clang fp contract(off)
    const unsigned a = __float_as_uint(x[0]) & 0x7fffffffu, b = __float_as_uint(x[1]) & 0x7fffffffu;
    const unsigned long long safe = __ballot(a <= 0x42a00000u && b <= 0x42a00000u), active = __ballot(1);
    if (safe == active) {
        const float hi = __uint_as_float(0x3fb8aa3bu);
        const saf_f2 y = {x[0] * hi, x[1] * hi};
        return (saf_f2){__builtin_amdgcn_exp2f(y[0]), __builtin_amdgcn_exp2f(y[1])};
    }
    return saf_exp_pair(x);
}

template<bool Transposed = false>
__device__ __forceinline__ void saf_bounded_exp_pairs(saf_f2 x01, saf_f2 x23, saf_f2& e01, saf_f2& e23, int key = 0) {
#        pragma clang fp contract(off)
    const auto bounded = [](float x) { return (__float_as_uint(x) & 0x7fffffffu) <= 0x42a00000u; };
    const bool safe    = [&]() -> bool {
        if constexpr (Transposed) {
            const auto magnitude  = [](float x) { return __float_as_uint(x) & 0x7fffffffu; };
            const unsigned peak01 = max(magnitude(x01[0]), magnitude(x01[1]));
            const unsigned peak23 = max(magnitude(x23[0]), magnitude(x23[1]));
            return max(peak01, peak23) <= 0x42a00000u;
        }
        return bounded(x01[0]) & bounded(x01[1]) & bounded(x23[0]) & bounded(x23[1]);
    }();
    const unsigned long long safe_lanes   = __ballot(safe);
    const unsigned long long active_lanes = __ballot(1);
    if constexpr (Transposed) {
        if (safe_lanes != active_lanes) {
            // The original packed pairs span keys 0..7 and 8..15.
            constexpr unsigned long long low_keys = 0x00ff00ff00ff00ffull;
            const unsigned long long pair_lanes   = key < 8 ? low_keys : ~low_keys;
            if (((active_lanes ^ safe_lanes) & pair_lanes) != 0) {
                e01 = saf_exp_pair(x01);
                e23 = saf_exp_pair(x23);
                return;
            }
        }
    }
    if (Transposed || safe_lanes == active_lanes) {
        const float hi   = __uint_as_float(0x3fb8aa3bu);
        const saf_f2 y01 = {x01[0] * hi, x01[1] * hi};
        const saf_f2 y23 = {x23[0] * hi, x23[1] * hi};
        e01              = {__builtin_amdgcn_exp2f(y01[0]), __builtin_amdgcn_exp2f(y01[1])};
        e23              = {__builtin_amdgcn_exp2f(y23[0]), __builtin_amdgcn_exp2f(y23[1])};
    } else {
        // The two pairs can take different branches. Preserve the existing
        // approximation choice and rounding for each pair independently.
        e01 = saf_bounded_exp_pair(x01);
        e23 = saf_bounded_exp_pair(x23);
    }
}

}  // namespace hip_dsa_stats_packed
#    endif

template<int ND, int NDS_TEMPLATE, int TOPK = 0, int PHASE = 0, int GDKV = 5, bool SPLIT_ROLES = false,
         int DQ_WAVES = 4, bool DQ_BUFFER = false, bool DQ_KBUFFER = false, int FIXED_H = 0, bool FUSE_DKV = false,
         int DISPATCH_GUARD = 0, bool ORDERED = false, bool FULL_VALUES = false, bool TRIM_MASKED_SUFFIX = false,
         bool NativePd = false, bool UseDirectStats = true, bool PackOrderedOperands = false, bool CoherentK = false,
         bool Csa2NativeStores = false, bool SkipPadded = false, bool DirectGlmStats = false,
         bool BatchGlmDqSignal = false, bool WavePackGlmOperands = false>
__global__ void __launch_bounds__((PHASE == 4 ? DQ_WAVES * 64 : SAF_THREADS), 1) sparse_attn_bwd_fused2_kernel(
    const bf16* __restrict__ q,           // (T, H, D)
    const bf16* __restrict__ kv,          // (T_kv, D)
    const bf16* __restrict__ out,         // (T, H, D) fwd output (bf16)
    const bf16* __restrict__ dout,        // (T, H, D)
    const float* __restrict__ lse,        // (T, H) KV-only logsumexp (fwd)
    const float* __restrict__ attn_sink,  // (H,)
    const int* __restrict__ idxs,         // (T, topk)
    const int* __restrict__ topk_length,
    float* __restrict__ dkv_float,  // (T_kv, D) f32; fused2 uses tile-swizzled private layout
    float* __restrict__ dsink,      // (H,) f32 (zeroed by caller)
    uint32_t* __restrict__ pdl_ws,  // (T, topk, H) packed: low=P, high=dl bf16
    bf16* __restrict__ dq,          // (T, H, D)
    bf16* __restrict__ dkv,         // (T_kv, D) bf16 output
    int* __restrict__ done_count,   // zeroed by caller; last-block cast
    int T, int H, int D_rt, int T_kv, int topk_rt, float softmax_scale, const int* dispatch_guard = nullptr) {
    // Internal stats specialization: expose the actual head stride to the
    // compiler while retaining head/key guards and the arithmetic order.
    if constexpr (SkipPadded) {
        static_assert(ND == 32 && FIXED_H == 64 && DISPATCH_GUARD == 0);
        if (dispatch_guard[2] == 0) return;
    }
    constexpr bool decode_c4 = DISPATCH_GUARD == C4DecodeStats;
    if constexpr (decode_c4 || DISPATCH_GUARD == C4RawStats) {
        static_assert(PHASE == 1 && ND == 32 && TOPK == 1152 && FIXED_H == 64 && ORDERED && PackOrderedOperands);
        // The inverse builder checks every logical index and length before
        // either producer reads this invocation's immutable proof word.
        const bool ascending = done_count[1] == 0;
        if (ascending != decode_c4) return;
    } else if constexpr (DISPATCH_GUARD == 16) {
        if (*dispatch_guard) return;
    } else if constexpr (DISPATCH_GUARD == 5 || DISPATCH_GUARD == 6) {
        if ((dispatch_guard[0] == 0) != (DISPATCH_GUARD == 6)) return;
    } else if constexpr (DISPATCH_GUARD != 0 && DISPATCH_GUARD != 4) {
        const bool fuse = (dispatch_guard[0] & 1) == 0 && (int64_t)dispatch_guard[1] * 4 >= (int64_t)T * topk_rt;
        if (fuse != (DISPATCH_GUARD > 0)) return;
        if constexpr (DISPATCH_GUARD > 0) {
            // Both kernels execute the same query/key arithmetic; the GPU
            // selects one private FP32 accumulator layout for the whole call.
            const bool packed = (dispatch_guard[0] & 2) == 0 && T_kv % 8 == 0;
            if (packed != (DISPATCH_GUARD == 2)) return;
        }
    }
    if constexpr (FIXED_H > 0) H = FIXED_H;
    const int head_stride = DISPATCH_GUARD == 16 ? 64 : H;

    // dQ shares one K tile across all 128 heads when launched with eight waves.
    // Other phases retain their four-wave ownership and resource budgets.
    constexpr int THREADS = PHASE == 4 ? DQ_WAVES * 64 : SAF_THREADS;
    constexpr int D       = ND * 16;
#    if defined(__gfx938__)
    constexpr bool wide_dq = ND == 36 && NDS_TEMPLATE == 8 && (TOPK == 2048 || TOPK == 2051) && PHASE == 4 &&
                             GDKV == 7 && SPLIT_ROLES && DQ_WAVES == 4 && DQ_BUFFER && DQ_KBUFFER && FIXED_H == 64 &&
                             !FUSE_DKV && DISPATCH_GUARD == 5;
    constexpr int NDS = wide_dq ? 16 : NDS_TEMPLATE;
#    else
    constexpr bool wide_dq = false;
    constexpr int NDS      = NDS_TEMPLATE;
#    endif
    constexpr int SLICE = NDS * 16;
    static_assert(PHASE != 4 || (NDS % 8 == 0 && (16 * (SLICE / 8)) % THREADS == 0),
                  "dQ matrix reads require complete staging and eight-column-tile groups");
    const int topk = (TOPK > 0) ? TOPK : topk_rt;
    (void)D_rt;
#    if defined(__gfx938__)
    constexpr bool glm_short_dq = PHASE == 4 && ND == 32 && NDS == 16 && TOPK == 2051 &&
                                  (FIXED_H == 16 || FIXED_H == 32) && GDKV == 5 && DQ_BUFFER && DQ_KBUFFER;
#    else
    constexpr bool glm_short_dq = false;
#    endif
    // Consecutive H128 stats CTAs share the same sparse K rows. Pair the
    // two head slabs in launch order for prompt L2 reuse, retaining the
    // four-wave resource budget of each CTA.
    const bool pair_heads = PHASE == 1 && ND == 32 && H == 128;
    const int linear      = blockIdx.y * gridDim.x + blockIdx.x;
    // Keep this query's column slices adjacent in the launch grid.
    // Each output still has one owner and preserves its original key/MMAC order.
    // Long D512/D576 traversals reuse P/dS across these column slices.
    constexpr int DQ_ORDER_GROUP = 1;
#    if defined(__gfx938__)
    // Keep the RoPE dQ channels in the dQ consumer to reduce stats LDS traffic.
    constexpr bool FUSED_TAIL = false;
#    else
    constexpr bool FUSED_TAIL =
        ND == 36 && (TOPK == 2048 || TOPK == 2051) && FIXED_H == 64 && (GDKV == 7 || GDKV == 11);
#    endif
    constexpr int DQ_NSLICES = FUSED_TAIL ? 4 : (ND + NDS - 1) / NDS;
    // Pairing the two column-slice roles of one query in launch order lets the
    // second role read the same P/dS from L2.  That reuse does not depend on
    // the row length: the short CSA rows (topk 128/160) pay for the same
    // 2x P/dS read, so keep the pairing for them too.
    const bool dq_order =
        PHASE == 4 && (ND == 32 || ND == 36) && (H == 64 || H == 128) && topk >= 128 && T % DQ_ORDER_GROUP == 0;
    const int dq_linear = (int)blockIdx.z * gridDim.x + (int)blockIdx.x;
    const int dq_group  = dq_linear / (DQ_ORDER_GROUP * DQ_NSLICES);
    const int dq_within = dq_linear % (DQ_ORDER_GROUP * DQ_NSLICES);
    const int query     = dq_order ? dq_group * DQ_ORDER_GROUP + dq_within % DQ_ORDER_GROUP
                                   : (pair_heads ? (linear >> 1) : (int)blockIdx.x);
#    if defined(__gfx938__)
    constexpr bool GLM_LONG_FIRST =
        PHASE == 1 && ND == 32 && NDS == 8 && (TOPK == 2048 || TOPK == 2051) && FIXED_H == 64 && ORDERED && FUSE_DKV;
    constexpr bool C4_LONG_FIRST =
        PHASE == 1 && ND == 32 && TOPK == 1152 && FIXED_H == 64 && ORDERED && PackOrderedOperands;
    const int t = (GLM_LONG_FIRST || C4_LONG_FIRST || (NativePd && PHASE == 4 && TOPK == 2051)) ? T - 1 - query : query;
#    else
    const int t = query;
#    endif
    constexpr bool fixed_head_producer = PHASE == 1 && ND == 36 && NDS == 9 && (TOPK == 2048 || TOPK == 2051) &&
                                         GDKV == 11 && !SPLIT_ROLES && DQ_WAVES == 4 && !DQ_BUFFER && !DQ_KBUFFER &&
                                         FIXED_H == 64 && FUSE_DKV && DISPATCH_GUARD == 5;
    const int hb = fixed_head_producer
                       ? 0
                       : (pair_heads ? (linear & 1) : (int)blockIdx.y) * (PHASE == 4 ? DQ_WAVES * 16 : SAF_HBLK);
    if constexpr (fixed_head_producer) {
        if (blockIdx.y != 0) return;
    } else if (hb >= H) {
        return;
    }
    const int lane = threadIdx.x & 63;
    // Wave ownership is scalar; avoid keeping duplicate address state in VGPRs.
    const int warp = ((ND == 32 || ND == 36) && (PHASE == 1 || PHASE == 4))
                         ? __builtin_amdgcn_readfirstlane(threadIdx.x >> 6)
                         : threadIdx.x >> 6;
    const int r0   = warp * 16;
    const int r    = lane & 15;
    const int g    = lane >> 4;
    // In the split phase-2 schedule z=0 owns dKV atomics and z=1..NSL
    // each owns one dQ slice.  The phase-1 and legacy phase-2 launches use
    // z=0 for the single combined role.
    // PHASE=4 is the dQ-only consumer used alongside cached dKV.
    const int role =
        dq_order ? dq_within / DQ_ORDER_GROUP + 1 : (SPLIT_ROLES ? (int)blockIdx.z + (PHASE == 4 ? 1 : 0) : 0);
    // Make the dQ-only role a compile-time fact: z + 1 alone does not
    // let the compiler eliminate the unreachable dKV MMAC/atomic body.
    const bool dkv_role = PHASE != 4 && (!SPLIT_ROLES || role == 0);
    const bool dq_role  = PHASE == 4 || !SPLIT_ROLES || role > 0;
    // Stats B fragments read four BF16 values per lane. An eight-byte
    // row skew separates their LDS banks while preserving 16-byte global
    // transfers (the direct-to-LDS row base may be eight-byte aligned).
    // Other phases keep their original row/slice layouts.
    constexpr int CH = 16;
#    if defined(__gfx938__)
    constexpr bool AlignedScoreK = ND == 32 && NDS == 8 && TOPK == 2051 && PHASE == 1 && GDKV == 11 && FIXED_H == 64 &&
                                   DQ_KBUFFER && FUSE_DKV && ORDERED && DISPATCH_GUARD == 0;
#    else
    constexpr bool AlignedScoreK = false;
#    endif
    const int KLD1 = AlignedScoreK ? D + 8 : PHASE == 1 ? D + 4 : D + 24;
#    if defined(__gfx938__)
    constexpr bool direct_glm_stats = DirectGlmStats;
#    else
    constexpr bool direct_glm_stats = false;
#    endif
    static_assert(!DirectGlmStats || (ND == 36 && NDS == 9 && PHASE == 1 && TOPK == 2048 && FIXED_H == 64 && FUSE_DKV &&
                                      DISPATCH_GUARD == 5 && UseDirectStats));
    constexpr int glm_main_pitch = 512 + 4, glm_rope_pitch = 64 + 4;
    constexpr int glm_rope_base = CH * glm_main_pitch;
    static_assert(!DirectGlmStats || (glm_rope_base + CH * glm_rope_pitch) * 2 <= CH * (D + 24) * 2);
#    if defined(__gfx938__)
    constexpr bool SlimDq =
        NativePd && PHASE == 4 && ND == 32 && NDS == 16 && TOPK == 2051 && FIXED_H == 64 && DQ_WAVES == 4 && DQ_KBUFFER;
#    else
    constexpr bool SlimDq = false;
#    endif
    const int KLD2 = SLICE + 8;

    extern __shared__ char smem_raw[];
    // One aliased LDS region serves pass-1 K rows, pass-2 P/dl tiles and the
    // pass-2 K slice at non-overlapping times. Top-k indices are read from L2.
    hbf16* k_lds   = (hbf16*)smem_raw;                               // pass-1 K rows / aliased P/dl
    hbf16* pt2_lds = (hbf16*)(smem_raw + 4096);                      // pass-2 dl^T tiles (byte 6144..10240)
    hbf16* k2_lds  = (hbf16*)(smem_raw + (PHASE == 4 ? 0 : 10240));  // pass-2 K slice rows (after dl tiles)
    // In split phase-2 blocks the dQ roles do not execute the dKV staging
    // path, so the dead pass-1/P-dl region can hold a second K tile.  This
    // gives dQ a true two-buffer key pipeline without increasing the dynamic
    // LDS allocation: [K0][K1][dl] is packed inside the existing 21 KB slab.
    constexpr bool DQ_PIPE_LAYOUT = SPLIT_ROLES && (PHASE == 2);
    hbf16* dq_k0                  = DQ_PIPE_LAYOUT ? (hbf16*)smem_raw : k2_lds;
    hbf16* dq_k1                  = DQ_PIPE_LAYOUT ? dq_k0 + (size_t)16 * KLD2 : k2_lds;
    hbf16* dq_dl                  = DQ_PIPE_LAYOUT ? dq_k1 + (size_t)16 * KLD2 : pt2_lds + 4 * 256;

    int n_valid_t           = topk;
    const int c4_compressed = (t + 1) / 4;
    const int c4_window     = min(t + 1, 128);
    if constexpr (decode_c4) {
        n_valid_t = c4_compressed + c4_window;
    } else if (topk_length != NULL) {
        int tl = topk_length[t];
        if (tl < n_valid_t) n_valid_t = tl > 0 ? tl : 0;
    }

    const hbf16* qrow = (const hbf16*)(q + (size_t)t * head_stride * D);
    // GLM phase 1 accepts compact 512-wide O/dO or legacy padded D-wide
    // values via D_rt. Q/K width and every MMAC contraction remain D.
    const int value_stride        = PHASE == 1 && ND == 36 ? D_rt : D;
    const hbf16* orow             = (const hbf16*)(out + (size_t)t * head_stride * value_stride);
    const hbf16* drow             = (const hbf16*)(dout + (size_t)t * head_stride * value_stride);
    const int* irow               = idxs + (size_t)t * topk;
    constexpr bool CACHE_DQ_INDEX = PHASE == 4 && ND == 32 && NDS == 16 && DQ_WAVES == 8;
    int* dq_idx_lds               = (int*)(smem_raw + 8448);
    if constexpr (CACHE_DQ_INDEX) {
        if (topk <= SAF_DQ_INDEX_MAX_TOPK) {
            // The four-wave path is faster without this extra LDS traffic.
            // Initialize physical tail indices too: the final K prefetch
            // reads them before applying the logical-length mask.
            for (int i = threadIdx.x; i < topk; i += THREADS) dq_idx_lds[i] = irow[i];
            __syncthreads();
        }
    }
    // Short, constant-stride stats traversals benefit from removing the
    // dependent global index load ahead of each K gather. Keep the complete
    // row bounded: larger rows increase LDS pressure and regress training.
    constexpr bool CACHE_STATS_INDEX = PHASE == 1 && ND == 32 && TOPK > 0 && TOPK <= 1024;
    int* stats_idx_lds               = (int*)(smem_raw + 16 * (D + 24) * 2);
    if constexpr (CACHE_STATS_INDEX) {
        for (int i = threadIdx.x; i < topk; i += THREADS) stats_idx_lds[i] = irow[i];
        __syncthreads();
    }
    auto load_index = [&](int i) -> int {
        if constexpr (decode_c4) { return i < c4_compressed ? T + i : t + 1 - c4_window + i - c4_compressed; }
        if constexpr (CACHE_STATS_INDEX) return stats_idx_lds[i];
        if constexpr (CACHE_DQ_INDEX) {
            if (topk <= SAF_DQ_INDEX_MAX_TOPK) return dq_idx_lds[i];
        }
        return irow[i];
    };
    // Every backward consumer uses this same logical tile bound (including
    // cached dKV). Wholly masked suffix tiles need no workspace writes,
    // gathers or barriers. ck_for retains the physical stride and initializes
    // the final partial tile, so no consumer reads uninitialized P/dS there.
    int ntiles = (n_valid_t + CH - 1) / CH;
    constexpr bool trim_masked_suffix =
        TRIM_MASKED_SUFFIX
#    if defined(__gfx938__)
        ||
        (ND == 32 && TOPK == 2048 && FIXED_H == 64 && DISPATCH_GUARD == 0 &&
         ((PHASE == 1 && GDKV == 11 && ORDERED) || (PHASE == 4 && GDKV == 5 && SPLIT_ROLES && DQ_BUFFER && DQ_KBUFFER)))
#    endif
        ;

    // One 16-bit mask per logical key tile replaces repeated global index
    // ballots, including rows whose physical sparse list contains holes.
#    if defined(__gfx936__)
    constexpr bool GlmFlashTpRegisterStats = PHASE == 1 && ND == 32 && NDS == 8 && TOPK == 2051 && GDKV == 5 &&
                                             (FIXED_H == 8 || FIXED_H == 16 || FIXED_H == 32) && !FUSE_DKV &&
                                             DISPATCH_GUARD == 6 && !ORDERED && UseDirectStats;
#    else
    constexpr bool GlmFlashTpRegisterStats = false;
#    endif
    constexpr bool GlmFlashTpStats = GlmFlashTpRegisterStats && FIXED_H != 8;
    constexpr bool CACHE_TILE_MASK =
        !SlimDq && ((PHASE == 1 || PHASE == 4) &&
                    ((ND == 32 && TOPK > 0 &&
                      (TOPK <= 2048 || (TOPK == 2051 && (FIXED_H == 64 || glm_short_dq || GlmFlashTpStats)))) ||
                     (ND == 36 && (TOPK == 2048 || TOPK == 2051))));
    __shared__ uint16_t tile_masks[CACHE_TILE_MASK ? ((TOPK + 63) / 64) * 4 : 1];
    bool all_keys_valid = false;
    if constexpr (decode_c4) {
        all_keys_valid = true;
    } else if constexpr (SlimDq) {
        all_keys_valid = dispatch_guard && (dispatch_guard[1] & (1u << 30)) == 0;
    } else {
        __shared__ int keys_all_valid;
#    if defined(__gfx938__)
        constexpr bool InverseCheckedMasks =
            NativePd && CACHE_TILE_MASK && ND == 32 && FIXED_H == 64 && TOPK == 2051 && (PHASE == 1 || PHASE == 4);
        if (InverseCheckedMasks && dispatch_guard && (dispatch_guard[1] & (1u << 30)) == 0) {
            if (threadIdx.x == 0) keys_all_valid = 1;
            for (int tile = threadIdx.x; tile < ntiles; tile += THREADS) {
                const int valid  = min(CH, n_valid_t - tile * CH);
                tile_masks[tile] = uint16_t((1u << valid) - 1);
            }
            __syncthreads();
        } else
#    endif
        {
            // This flag covers the logical prefix. Compact rows can still contain
            // only valid indices; the final tile retains its explicit length mask.
            if (threadIdx.x == 0)
                keys_all_valid = ((PHASE == 1 || PHASE == 4) && (ND == 32 || CACHE_TILE_MASK)) || (n_valid_t == topk);
            __syncthreads();
            for (int i = threadIdx.x; i < n_valid_t; i += THREADS) {
                const int idx = load_index(i);
                if constexpr (CACHE_TILE_MASK) {
                    const unsigned long long bits = __ballot(idx >= 0 && idx < T_kv);
                    if ((lane & 15) == 0) tile_masks[i / 16] = (uint16_t)(bits >> ((lane / 16) * 16));
                    const bool bad = __any(idx < 0 || idx >= T_kv);
                    if (lane == 0 && bad) atomicExch(&keys_all_valid, 0);
                } else if (idx < 0 || idx >= T_kv)
                    atomicExch(&keys_all_valid, 0);
            }
            __syncthreads();
        }

        if constexpr (trim_masked_suffix) {
            // The ordered inverse never refers to absent keys. Phase 4 uses
            // the same bound, so P/dS entries past the last live tile can be skipped.
            if (ntiles > 0 && __builtin_amdgcn_readfirstlane(tile_masks[ntiles - 1]) == 0) {
                int live_tiles = 0;
                for (int end = ntiles; end > 0; end -= 64) {
                    const int tile                = end - 1 - lane;
                    const unsigned long long live = __ballot(tile >= 0 && tile_masks[tile] != 0);
                    if (live) {
                        live_tiles = end - __ffsll(live) + 1;
                        break;
                    }
                }
                ntiles = live_tiles;
            }
        }

        // The CTA validity reduction is immutable after the preceding barrier.
        // Keep its result in a wave-uniform register across all key tiles.
        all_keys_valid = __builtin_amdgcn_readfirstlane(keys_all_valid) != 0;
    }
    const int h        = hb + r0 + r;
    const bool lane_ok = (h < H);
    const int hq       = hb + r0;

    const int nsub = (H - hb + 15) >> 4;
    const int ns   = (nsub < 4) ? nsub : 4;
    auto ck_for    = [&](int kkt) {
        int c = topk - kkt * CH;
        return (c > CH) ? CH : (c < 0 ? 0 : c);
    };

    constexpr int PREF1      = 2 * ((16 * (D / 8) + THREADS - 1) / THREADS);
    constexpr int PREF2      = 2 * ((16 * (SLICE / 8) + THREADS - 1) / THREADS);
    const uint64_t dq_kaddr  = (uint64_t)kv;
    const saf_intx4 dq_kdesc = {
        (int)(uint32_t)dq_kaddr,
        (int)((dq_kaddr >> 32) | ((PHASE == 4 && (ND == 32 || ND == 36) && (NDS == 16 || (ND == 36 && NDS == 8)) &&
                                   DQ_WAVES == 4 && DQ_KBUFFER)
                                      ? 0u
                                      : 0x40000000u)),
        (int)0x80000000u,
        0x00020000};
    constexpr bool DQ_INDEX_AHEAD =
        PHASE == 4 && (ND == 32 || ND == 36) && (NDS == 16 || (ND == 36 && NDS == 8)) && DQ_WAVES == 4 && DQ_KBUFFER;
    // Reuse the GLM dQ LDS layout: adjacent matrix pairs begin in
    // different banks, with the same BF16 fragments and MMAC order.
#    if FTRAIN_DSA_SUPPORTED_DEVICE
    constexpr bool padded_head_pair_layout = (ND == 32 || ND == 36) && DISPATCH_GUARD == 16;
#    else
    constexpr bool padded_head_pair_layout = false;
#    endif
#    if defined(__gfx938__)
    constexpr bool compact_dq =
        ND == 32 && PHASE == 4 && TOPK == 1152 && FIXED_H == 64 && NDS == 16 && DQ_BUFFER && DQ_KBUFFER;
#    else
    constexpr bool compact_dq = false;
#    endif
    constexpr bool DQ_PAIR_PADDING =
        PHASE == 4 && NDS == 16 && DQ_KBUFFER && DQ_BUFFER &&
        ((ND == 32 && FIXED_H == 64) || padded_head_pair_layout || wide_dq || glm_short_dq) &&
        (TOPK == 2048 || TOPK == 2051 || compact_dq);
    constexpr bool DQ_ODD_ROW_BOUNDS = TOPK == 2051 && FIXED_H > 0 && (ND == 32 || ND == 36);
#    if defined(__gfx938__)
    constexpr bool DQ_NATIVE_LIT = (Csa2NativeStores && PHASE == 4 && ND == 32 && NDS == 16 && TOPK == 640) ||
                                   (ND == 32 || wide_dq) && DQ_PAIR_PADDING && !FUSE_DKV;
#    endif
#    if defined(__gfx938__)
    constexpr bool SmallRopeDq = PHASE == 4 && ND == 36 && NDS == 16 && TOPK == 2048 && GDKV == 5 && SPLIT_ROLES &&
                                 DQ_WAVES == 4 && DQ_BUFFER && DQ_KBUFFER && FIXED_H == 8 && !FUSE_DKV &&
                                 DISPATCH_GUARD == 0;
#    else
    constexpr bool SmallRopeDq = false;
#    endif
    constexpr int DQ_READ_GROUP = (DQ_PAIR_PADDING || SmallRopeDq) ? 2 : 4;
    // NDS8 gathers one key per lane; NDS16 gathers two.
    int dq_future_index[(16 * (SLICE / 8) + THREADS - 1) / THREADS];
    bool dq_future_ready          = false;
    const uint64_t dq_index_addr  = (uint64_t)irow;
    const saf_intx4 dq_index_desc = {(int)(uint32_t)dq_index_addr, (int)(dq_index_addr >> 32), TOPK * 4, 0x00020000};
    // On gfx936 keep the long fixed-head K copies in wave registers.
    // Global-to-LDS transfers changed results when this producer overlapped
    // a different backward stage on another stream.
    // The gfx938 long D512/H64 K2048 ordered producer also needs VGPR staging
    // when its P/dS work overlaps another stream.
#    if defined(__gfx938__)
    constexpr int kv_cache_policy = CoherentK ? 1 : 0;
    // These variants are launched for bounded GLM TP key pools. Stage all K
    // payloads in registers so concurrent streams avoid direct-to-LDS copies.
    constexpr bool GroupedTpStats =
        PHASE == 1 && GDKV == 5 && !FUSE_DKV && DISPATCH_GUARD == 0 &&
        ((ND == 32 && TOPK == 2051 && (FIXED_H == 16 || FIXED_H == 32)) || (ND == 36 && TOPK == 2048 && FIXED_H == 32));
#    else
    constexpr int kv_cache_policy = 0;
    constexpr bool GroupedTpStats = false;
#    endif
    constexpr bool register_csa_stats =
#    if defined(__gfx936__)
        PHASE == 1 && ND == 32 && NDS == 8 && TOPK == 640 && GDKV == 5 && !FUSE_DKV && DISPATCH_GUARD == 0 &&
        ((FIXED_H == 64 && !ORDERED) || (FIXED_H == 0 && ORDERED && UseDirectStats));
#    else
        false;
#    endif
#    if defined(__gfx936__)
    constexpr bool h64_register_stats = PHASE == 1 && ND == 32 && NDS == 8 && (TOPK == 0 || TOPK == 640) && GDKV == 5 &&
                                        FIXED_H == 64 && !FUSE_DKV && !ORDERED && DISPATCH_GUARD == 0;
#    else
    constexpr bool h64_register_stats = false;
#    endif
    constexpr bool REGISTER_LONG_STATS =
#    if defined(__gfx938__)
        GroupedTpStats ||
        (PHASE == 1 &&
         ((ND == 32 && (TOPK == 640 || (ORDERED && (((TOPK == 2048 || TOPK == 2051) && FIXED_H == 64) ||
                                                    (TOPK == 1024 && FIXED_H == 0))))) ||
          (ND == 36 && (TOPK == 2048 || TOPK == 2051) && ((FIXED_H == 64 && FUSE_DKV) || DISPATCH_GUARD == 16))));
#    elif defined(__gfx936__)
        h64_register_stats || register_csa_stats || GlmFlashTpRegisterStats ||
        (PHASE == 1 && (TOPK == 2048 || TOPK == 2051) &&
         ((FIXED_H == 64 && ((ND == 32 && ORDERED) || (ND == 36 && FUSE_DKV))) || (ND == 36 && DISPATCH_GUARD == 16)));
#    else
            false;
#    endif
#    if defined(__gfx938__)
    // Issue the four K loads as a group before writing the repaired LDS tile.
    constexpr bool GROUP_D512 = ND == 32 && (TOPK == 640 || TOPK == 1024 || TOPK == 2048);
#    else
    constexpr bool GROUP_D512 = register_csa_stats || h64_register_stats;
#    endif
#    if defined(__gfx938__)
    constexpr bool fixed_c4_stats =
        PHASE == 1 && ND == 32 && TOPK == 1152 && FIXED_H == 64 && ORDERED && !FUSE_DKV && !UseDirectStats;
#    else
    constexpr bool fixed_c4_stats = false;
#    endif
#    if defined(__gfx938__)
    constexpr bool FixedStatsSlots =
        PHASE == 1 && ND == 36 && FIXED_H == 8 && TOPK == 2048 && !FUSE_DKV && DISPATCH_GUARD == 0;
#    else
    constexpr bool FixedStatsSlots = false;
#    endif
    const uint64_t c4_kv_address = reinterpret_cast<uint64_t>(kv);
    const saf_intx4 c4_kv_desc = {int(uint32_t(c4_kv_address)), int(c4_kv_address >> 32), int(0x80000000u), 0x00020000};
    auto prefetch_keys         = [&](int kt, int ck, int d8n, int stride, int col0, uint64_t* regs) -> int {
        if constexpr (fixed_c4_stats) {
            // Statically allocate the four vectors in VGPRs. The descriptor
            // returns zero for a hole or padded slot, including partial tiles.
            int keys[4];
#    pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int slot = kt * 16 + warp + j * 4;
                keys[j]        = slot < n_valid_t ? load_index(slot) : -1;
            }
#    pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int key = keys[j];
                const unsigned offset =
                    key >= 0 && key < T_kv ? unsigned(key) * 1024 + (threadIdx.x & 63) * 16 : 0x80000000u;
                const auto payload = saf_raw_buffer_load_i32x4(c4_kv_desc, offset, 0, 0);
                const auto* words  = reinterpret_cast<const uint64_t*>(&payload);
                regs[2 * j]        = words[0];
                regs[2 * j + 1]    = words[1];
            }
            return 4;
        }
        if constexpr (PHASE == 1) {
            // All waves inspect the same 16 keys. An empty stats tile has
            // no LDS consumer: its P/dS outputs are explicitly zeroed below.
            // Return no payload, so commit_keys also skips its LDS writes;
            // retain both loop barriers and the next nonempty tile's gather.
            if (!all_keys_valid) {
                const int ti  = kt * CH + r;
                const int key = ti < n_valid_t ? load_index(ti) : -1;
                if (!__builtin_amdgcn_readfirstlane(__any(key >= 0 && key < T_kv))) return 0;
            }
        }

        if constexpr (PHASE == 4) {
            // Fixed slots permit register scalarization and unrolling.  Every
            // slot is initialized, including masked rows in the last tile.
            constexpr int count = (16 * (SLICE / 8) + THREADS - 1) / THREADS;
            // Resolve the complete index batch before loading K payloads.
            // Four-wave dQ needs two keys per lane; interleaving their index
            // and payload loads serializes the second gather on gfx93x.
            int gather_idx[count];
#    pragma unroll
            for (int j = 0; j < count; j++) {
                const int n = (threadIdx.x + j * THREADS) / d8n;
                if constexpr (DQ_INDEX_AHEAD) {
                    gather_idx[j] = dq_future_ready ? dq_future_index[j] : (n < ck ? load_index(kt * CH + n) : 0);
                } else
                    gather_idx[j] = n < ck ? load_index(kt * CH + n) : 0;
            }
            if constexpr (count == 2) asm volatile("" ::"v"(gather_idx[0]), "v"(gather_idx[1]) : "memory");
#    pragma unroll
            for (int j = 0; j < count; j++) {
                const int u = threadIdx.x + j * THREADS;
                const int n = u / d8n, d8 = u % d8n;
                const int key = kt * CH + n;
                const int idx = gather_idx[j];
                const bool valid =
                    n < ck && (key < n_valid_t && idx >= 0 && idx < T_kv && (ND % NDS == 0 || col0 + d8 * 8 < D));
                if constexpr (DQ_KBUFFER) {
                    // Invalid lanes use the descriptor's out-of-range zero fill,
                    // avoiding divergent masked-load PHIs and their early waits.
                    const unsigned off = valid ? ((unsigned)idx * D + col0 + d8 * 8) * 2u : 0x80000000u;
                    const saf_intx4 v  = saf_raw_buffer_load_i32x4(dq_kdesc, off, 0, kv_cache_policy);
                    regs[2 * j]        = ((const uint64_t*)&v)[0];
                    regs[2 * j + 1]    = ((const uint64_t*)&v)[1];
                } else {
                    const uint64_t* src = (const uint64_t*)(kv + (size_t)(valid ? idx : 0) * D + col0 + d8 * 8);
                    regs[2 * j]         = valid ? src[0] : 0;
                    regs[2 * j + 1]     = valid ? src[1] : 0;
                }
            }
            return count;
        }
        if constexpr (FixedStatsSlots) {
// Keep each lane's four complete fragments and optional RoPE
// fragment in known VGPRs across the gather and LDS write.
#    pragma unroll
            for (int slot = 0; slot < PREF1 / 2; ++slot) {
                const int element = threadIdx.x + slot * THREADS;
                uint64_t low = 0, high = 0;
                if (element < ck * d8n) {
                    const int key   = kt * CH + element / d8n;
                    const int index = load_index(key);
                    if (key < n_valid_t && index >= 0 && index < T_kv) {
                        const auto* src =
                            reinterpret_cast<const uint64_t*>(kv + size_t(index) * D + col0 + (element % d8n) * 8);
                        low  = src[0];
                        high = src[1];
                    }
                }
                regs[2 * slot]     = low;
                regs[2 * slot + 1] = high;
            }
            return PREF1 / 2;
        }
        int cnt = 0;
        if (all_keys_valid && kt * CH + ck <= n_valid_t) {
            for (int u = threadIdx.x; u < ck * d8n; u += THREADS) {
                int n               = u / d8n;
                int d8              = u - n * d8n;
                const int idx       = load_index(kt * CH + n);
                const uint64_t* src = (const uint64_t*)(kv + (size_t)idx * D + col0 + d8 * 8);
                regs[2 * cnt]       = src[0];
                regs[2 * cnt + 1]   = src[1];
                cnt++;
            }
            return cnt;
        }
        for (int u = threadIdx.x; u < ck * d8n; u += THREADS) {
            int n               = u / d8n;
            int d8              = u - n * d8n;
            const int key       = kt * CH + n;
            int idx             = load_index(key);
            const bool valid    = key < n_valid_t && idx >= 0 && idx < T_kv;
            const int safe_idx  = valid ? idx : 0;
            const uint64_t* src = (const uint64_t*)(kv + (size_t)safe_idx * D + col0 + d8 * 8);
            const uint64_t x0 = src[0], x1 = src[1];
            regs[2 * cnt]     = valid ? x0 : 0;
            regs[2 * cnt + 1] = valid ? x1 : 0;
            cnt++;
        }
        return cnt;
    };
    auto commit_keys = [&](int ck, int d8n, int stride, int nrows, hbf16* base, const uint64_t* regs, int cnt) {
        if constexpr (fixed_c4_stats) {
#    pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int key = warp + j * 4;
                const int col = (threadIdx.x & 63) * 8;
                auto* row     = reinterpret_cast<uint64_t*>(base + key * stride + col);
                row[0]        = regs[2 * j];
                row[1]        = regs[2 * j + 1];
            }
            return;
        }
#    pragma unroll
        for (int j = 0; j < (FixedStatsSlots                        ? PREF1 / 2
                             : PHASE == 4 && (ND == 32 || ND == 36) ? (16 * (SLICE / 8) + THREADS - 1) / THREADS
                                                                    : cnt);
             j++) {
            int u = threadIdx.x + j * THREADS;
            if constexpr (FixedStatsSlots) {
                if (cnt == 0 || u >= ck * d8n) continue;
            }
            int n  = u / d8n;
            int d8 = u - n * d8n;
            // Matrix-read dQ uses contiguous [D/32][16 keys][32 columns] tiles.
            // Preserve aligned 16-byte writes; other phases retain row-major K.
            uint64_t* dst =
                (uint64_t*)(base + (PHASE == 4 ? (size_t)(d8 / 4) * 512 +
                                                     (DQ_PAIR_PADDING && !SlimDq ? ((d8 / 4 + 1) / 2) * 32 : 0) +
                                                     (n ^ (SlimDq ? (d8 / 4) & 1 : 0)) * 32 + (d8 % 4) * 8
                                               : (size_t)n * stride + d8 * 8));
            dst[0] = regs[2 * j];
            dst[1] = regs[2 * j + 1];
        }
        // PHASE4 prefetch initializes all 16 rows, including masked/tail slots.
        if constexpr (PHASE == 4) return;
        if (ck < nrows) {
            for (int u = threadIdx.x; u < nrows * stride; u += THREADS) {
                if (u / stride >= ck) base[u] = hbf16(0);
            }
        }
    };
    if constexpr (PHASE == 0 || PHASE == 1) {
        // ---- Prologue: m/inv_l from lse/sink and avg = dO . O ----
        // The public value width is 512, with compact or padded O/dO storage.
        // Keep the RoPE columns in QK, but omit their zero dO products.
        constexpr int VALUE_ND   = PHASE == 1 && ND == 36 && !FULL_VALUES ? 32 : ND;
        constexpr bool REUSE_DOT = PHASE == 1 && (ND == 32 || ND == 36);
        bool avg_enabled         = false;
        float m = 0.0f, inv_l = 0.0f, P_sink = 0.0f, avg = 0.0f;
        if (lane_ok) {
            const float lse_h  = lse[(size_t)t * head_stride + h];
            const float sink_h = attn_sink[h];
            saf_backward_normalization(lse_h, sink_h, m, inv_l, P_sink);
            {
                avg_enabled = true;
                if constexpr (!REUSE_DOT) {
                    const hbf16* orp = orow + (size_t)h * value_stride;
                    const hbf16* dr  = drow + (size_t)h * value_stride;
                    float p          = 0.0f;
#    pragma unroll
                    for (int kk = 0; kk < VALUE_ND; kk++) {
                        const int c  = kk * 16 + (g << 2);
                        p           += (float)orp[c + 0] * (float)dr[c + 0];
                        p           += (float)orp[c + 1] * (float)dr[c + 1];
                        p           += (float)orp[c + 2] * (float)dr[c + 2];
                        p           += (float)orp[c + 3] * (float)dr[c + 3];
                    }
                    avg = p;
                }
            }
        }
        if constexpr (!REUSE_DOT) {
            avg += __shfl_xor(avg, 16);
            avg += __shfl_xor(avg, 32);
        }

        // ---- Pass 1: S/DV -> P/dl -> dkv atomics + dl_ws ----
        constexpr int QD_CACHE = FUSE_DKV ? ND : VALUE_ND;  // dO cached in registers across chunks
        constexpr int QCACHE   = ND;                        // Q cached in registers across chunks
        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> qf[QCACHE], df[QD_CACHE];
        constexpr bool FixedGlmStats =
            GlmFlashTpStats || (ORDERED && PHASE == 1 && FIXED_H == 64 && (TOPK == 2048 || TOPK == 2051));
        constexpr bool GlmH16Stats =
#    if defined(__gfx938__)
            PHASE == 1 && ND == 36 && NDS == 9 && FIXED_H == 16 && TOPK == 2048;
#    else
            false;
#    endif
        constexpr bool GlmRopeTp936 =
#    if defined(__gfx936__)
            PHASE == 1 && ND == 36 && NDS == 9 && TOPK == 2048 && (FIXED_H == 16 || FIXED_H == 32);
#    else
            false;
#    endif
        // Share the K operand cache mapping with the dQ consumer.
        constexpr unsigned score_cache_map = GlmH16Stats ? 0u : 0x40000000u;
        auto load_d                        = [&](int kk, DUFragment<matrix_a, 16, 16, 16, hbf16, row_major>& dfr) {
            const int row_h = lane_ok ? h : (H - 1);
            const hbf16* dp = (const hbf16*)(drow + (size_t)row_h * value_stride + kk * 16);
            if constexpr (FixedGlmStats ||
                          (ND == 32 && FIXED_H == 64 && PHASE == 1 && TOPK == 1152 &&
                           (DISPATCH_GUARD == 3 || DISPATCH_GUARD == 4) && !FUSE_DKV) ||
                          (ND == 32 && FIXED_H == 128 && PHASE == 1 && TOPK == 1152 && DISPATCH_GUARD == 0 &&
                           !FUSE_DKV) ||
                          (GlmH16Stats || GlmRopeTp936 ||
                           (ND == 36 && (FIXED_H == 32 || FIXED_H == 64) && (TOPK == 2048 || TOPK == 2051) &&
                            PHASE == 1))) {
                const uint64_t address = (uint64_t)drow;
                const saf_u4e desc     = {(unsigned)address,
                                          (unsigned)(address >> 32) | ((value_stride * 2) << 16) | score_cache_map,
                                          (unsigned)FIXED_H,
                                          0x00020000u};
                auto packed = __builtin_amdgcn_buffer_load_dwordx2(desc, row_h, (kk * 16 + g * 4) * 2, false, false);
                *(uint64_t*)&dfr.x[0] = *(const uint64_t*)&packed;
            } else
                *(uint64_t*)&dfr.x[0] = *(const uint64_t*)(dp + (g << 2));
            if (!lane_ok) { dfr.x[0] = dfr.x[1] = dfr.x[2] = dfr.x[3] = hbf16(0); }
        };
#    if defined(__gfx938__)
        using QueryWordPair = unsigned __attribute__((ext_vector_type(2)));
        extern __device__ QueryWordPair saf_raw_buffer_load_query_i32x2(
            saf_u4e, unsigned, unsigned, unsigned) __asm("llvm.amdgcn.raw.buffer.load.v2i32");
#    endif
        auto load_q = [&](int kk, DUFragment<matrix_a, 16, 16, 16, hbf16, row_major>& qfr) {
            const int row_h = lane_ok ? h : (H - 1);
            const hbf16* qp = (const hbf16*)(qrow + (size_t)row_h * D + kk * 16);
#    if defined(__gfx938__)
            if constexpr (CoherentK && PackOrderedOperands && ORDERED && PHASE == 1 && ND == 32 && NDS == 8 &&
                          TOPK == 640 && GDKV == 5 && !FUSE_DKV) {
                // Match the existing aligned H64/D512 packed dispatch.
                // This descriptor covers exactly one query row (64 heads).
                const uint64_t address     = reinterpret_cast<uint64_t>(qrow);
                const saf_u4e desc         = {unsigned(address), unsigned(address >> 32), 64u * 512u * 2u, 0x00020000u};
                const QueryWordPair packed = saf_raw_buffer_load_query_i32x2(
                    desc, unsigned(row_h) * 1024u + unsigned(kk) * 32u + unsigned(g) * 8u, 0, 1);
                __builtin_memcpy(qfr.x, &packed, sizeof(packed));
            } else
#    endif
                if constexpr (FixedGlmStats ||
                              (ND == 32 && FIXED_H == 64 && PHASE == 1 && TOPK == 1152 &&
                               (DISPATCH_GUARD == 3 || DISPATCH_GUARD == 4) && !FUSE_DKV) ||
                              (ND == 32 && FIXED_H == 128 && PHASE == 1 && TOPK == 1152 && DISPATCH_GUARD == 0 &&
                               !FUSE_DKV) ||
                              (GlmH16Stats || GlmRopeTp936 ||
                               (ND == 36 && (FIXED_H == 32 || FIXED_H == 64) && (TOPK == 2048 || TOPK == 2051) &&
                                PHASE == 1))) {
                const uint64_t address = (uint64_t)qrow;
                const saf_u4e desc     = {(unsigned)address,
                                          (unsigned)(address >> 32) | ((D * 2) << 16) | score_cache_map,
                                          (unsigned)FIXED_H,
                                          0x00020000u};
                auto packed = __builtin_amdgcn_buffer_load_dwordx2(desc, row_h, (kk * 16 + g * 4) * 2, false, false);
                *(uint64_t*)&qfr.x[0] = *(const uint64_t*)&packed;
            } else
                *(uint64_t*)&qfr.x[0] = *(const uint64_t*)(qp + (g << 2));
            if (!lane_ok) { qfr.x[0] = qfr.x[1] = qfr.x[2] = qfr.x[3] = hbf16(0); }
        };

        if constexpr (!REUSE_DOT) {
#    pragma unroll
            for (int kk = 0; kk < ND; kk++) load_q(kk, qf[kk]);
        }
        // dO has the same re-read pattern as Q (one A-fragment per 16-d tile,
        // re-read every key chunk); cache it once per block so pass-1 touches
        // dO from DRAM a single time instead of once per chunk.
        if constexpr (FixedGlmStats ||
                      (REUSE_DOT && ND == 32 &&
                       ((TOPK == 128 || TOPK == 160) ||
                        (TOPK == 1152 && (DISPATCH_GUARD == 3 || DISPATCH_GUARD == 4) && !FUSE_DKV))) ||
                      (GlmH16Stats || GlmRopeTp936 ||
                       (ND == 36 && (FIXED_H == 32 || FIXED_H == 64) && (TOPK == 2048 || TOPK == 2051) &&
                        PHASE == 1))) {
            // Batch independent prologue loads; retain original FP32 product order.
            constexpr int DOT_BATCH = TOPK == 1152 || ND == 36 || FixedGlmStats ? 4 : 8;
// Short CSA batching remains unchanged.
// Issue a small group of independent dO/O loads before consuming
// them. Preserve ascending kk/element FP32 dot accumulation.
#    pragma unroll
            for (int kk = 0; kk < VALUE_ND; kk += DOT_BATCH) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> ofr[DOT_BATCH];
#    pragma unroll
                for (int j = 0; j < DOT_BATCH; j++) {
                    load_d(kk + j, df[kk + j]);
                    if (avg_enabled) {
                        if constexpr (FixedGlmStats ||
                                      (ND == 32 && FIXED_H == 64 && PHASE == 1 && TOPK == 1152 &&
                                       (DISPATCH_GUARD == 3 || DISPATCH_GUARD == 4) && !FUSE_DKV) ||
                                      (ND == 32 && FIXED_H == 128 && PHASE == 1 && TOPK == 1152 &&
                                       DISPATCH_GUARD == 0 && !FUSE_DKV) ||
                                      (GlmH16Stats || GlmRopeTp936 ||
                                       (ND == 36 && (FIXED_H == 32 || FIXED_H == 64) &&
                                        (TOPK == 2048 || TOPK == 2051) && PHASE == 1))) {
                            const uint64_t address = (uint64_t)orow;
                            const saf_u4e desc     = {
                                (unsigned)address,
                                (unsigned)(address >> 32) | ((value_stride * 2) << 16) | score_cache_map,
                                (unsigned)FIXED_H,
                                0x00020000u};
                            auto packed = __builtin_amdgcn_buffer_load_dwordx2(
                                desc, h, ((kk + j) * 16 + g * 4) * 2, false, false);
                            *(uint64_t*)&ofr[j].x[0] = *(const uint64_t*)&packed;
                        } else
                            *(uint64_t*)&ofr[j].x[0] =
                                *(const uint64_t*)(orow + (size_t)h * value_stride + (kk + j) * 16 + g * 4);
                    }
                }
                if (avg_enabled) {
#    pragma unroll
                    for (int j = 0; j < DOT_BATCH; j++) {
                        avg += (float)ofr[j].x[0] * (float)df[kk + j].x[0];
                        avg += (float)ofr[j].x[1] * (float)df[kk + j].x[1];
                        avg += (float)ofr[j].x[2] * (float)df[kk + j].x[2];
                        avg += (float)ofr[j].x[3] * (float)df[kk + j].x[3];
                    }
                }
                asm volatile("" ::"v"(avg) : "memory");
            }
        } else {
#    pragma unroll
            for (int kk = 0; kk < VALUE_ND; kk++) {
                load_d(kk, df[kk]);
                if constexpr (REUSE_DOT) {
                    if (avg_enabled) {
                        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> ofr;
                        *(uint64_t*)&ofr.x[0] = *(const uint64_t*)(orow + (size_t)h * value_stride + kk * 16 + g * 4);
                        // Identical ascending kk/element FP32 accumulation as dO.O.
                        avg += (float)ofr.x[0] * (float)df[kk].x[0];
                        avg += (float)ofr.x[1] * (float)df[kk].x[1];
                        avg += (float)ofr.x[2] * (float)df[kk].x[2];
                        avg += (float)ofr.x[3] * (float)df[kk].x[3];
                    }
                    asm volatile("" ::"v"(*(const uint64_t*)&df[kk].x[0]), "v"(avg) : "memory");
                }
            }
        }
        if constexpr (REUSE_DOT) {
            avg += __shfl_xor(avg, 16);
            avg += __shfl_xor(avg, 32);
            // Keep the Q loads after the dot to avoid extending their lifetimes.
            asm volatile("" ::"v"(avg) : "memory");
        }
        if constexpr (REUSE_DOT) {
#    pragma unroll
            for (int kk = 0; kk < ND; kk++) load_q(kk, qf[kk]);
        }

        DUFragment<accumulator, 16, 16, 16, float> sacc, dacc;
        DUFragment<accumulator, 16, 16, 16, float> tail_dq[4];
        if constexpr (FUSED_TAIL) {
#    pragma unroll
            for (int j = 0; j < 4; j++) du_fill_fragment(tail_dq[j], 0.f);
        }

        // D=512 stats keep Q and dO resident. Direct global-to-LDS transfers
        // avoid the additional next-tile VGPR payload (224 -> 198 VGPR on
        // gfx936) and its explicit LDS stores. Use the same wave64 path on
        // gfx936/gfx938. D=576 uses a second, eight-lane copy for the RoPE
        // tail; the other phases retain their register prefetch.
#    if defined(__gfx938__)
        constexpr bool RegisterC4 = C4_LONG_FIRST;
#    else
        constexpr bool RegisterC4 = false;
#    endif
        constexpr bool DIRECT_STATS =
            (UseDirectStats || RegisterC4 || GroupedTpStats || GlmH16Stats || (GlmRopeTp936 && !ORDERED)) &&
            PHASE == 1 && (ND == 32 || ND == 36);
        typedef int StatsDescriptor __attribute__((ext_vector_type(4)));
        const uint64_t kv_addr        = (uint64_t)kv;
        const StatsDescriptor kv_desc = {
            (int)(uint32_t)kv_addr, (int)((kv_addr >> 32) | score_cache_map), (int)0x80000000u, 0x00020000};
        constexpr bool ORDERED_LONG_INDEX_AHEAD =
#    if defined(__gfx938__)
            PHASE == 1 && ND == 32 && NDS == 8 && (TOPK == 2048 || TOPK == 2051) && FIXED_H == 64 && ORDERED &&
            FUSE_DKV;
#    else
            false;
#    endif
        constexpr bool STATS_INDEX_AHEAD =
            GlmFlashTpStats || ORDERED_LONG_INDEX_AHEAD ||
            (PHASE == 1 && ND == 32 && TOPK == 1152 && (DISPATCH_GUARD == 3 || DISPATCH_GUARD == 4) && !FUSE_DKV) ||
            (GlmH16Stats || GlmRopeTp936 ||
             (ND == 36 && (FIXED_H == 32 || FIXED_H == 64) && (TOPK == 2048 || TOPK == 2051) && PHASE == 1));
        const uint64_t stats_index_address     = (uint64_t)irow;
        const saf_intx4 stats_index_descriptor = {(int)(uint32_t)stats_index_address,
                                                  (int)((stats_index_address >> 32) | score_cache_map),
                                                  (int)0x80000000u,
                                                  0x00020000};
        const auto publish_score_row           = [&](int group, const saf_intx4& data) {
            const int row = warp + group * 4;
            auto* dst     = k_lds + row * KLD1 + lane * 8;
            if constexpr (AlignedScoreK) {
                // Rotate the upper eight rows by one half of each 16-byte vector.
                // Their LDS bank phase changes while stores stay 16-byte aligned.
                const saf_intx4 value              = group >= 2 ? saf_intx4{data[2], data[3], data[0], data[1]} : data;
                *reinterpret_cast<saf_intx4*>(dst) = value;
            } else {
                __builtin_memcpy(dst, &data, sizeof(saf_intx4));
            }
        };
        const auto stats_lds_pair_address = [&](int pair) {
            const int row = lane & 15;
            const int col = ((lane >> 4) ^ (AlignedScoreK ? row >> 3 : 0)) * 4;
            if constexpr (direct_glm_stats) {
                if (pair >= 16) {
                    const int physical_row = (row & 3) * 4 + (row >> 2);
                    return unsigned(
                        size_t(k_lds + glm_rope_base + physical_row * glm_rope_pitch + col + (pair - 16) * 32));
                }
                return unsigned(size_t(k_lds + row * glm_main_pitch + col + pair * 32));
            }
            return unsigned(size_t(k_lds + row * KLD1 + col + pair * 32));
        };
        auto gather_stats = [&](int kt, const int* future_keys = nullptr) {
            if constexpr (DIRECT_STATS) {
                // Entirely masked tiles have no matrix consumer. Preserve the
                // loop barriers and explicit zero P/dS stores below, but omit K.
                if (!all_keys_valid) {
                    if constexpr (CACHE_TILE_MASK) {
                        if (tile_masks[kt] == 0) return;
                    } else {
                        const int ki  = kt * CH + r;
                        const int key = ki < n_valid_t ? load_index(ki) : -1;
                        if (!__builtin_amdgcn_readfirstlane(__any(key >= 0 && key < T_kv))) return;
                    }
                }
                // One wave owns a key row; its 64 lanes transfer 16 bytes each.
                // Zero invalid rows so mixed-validity tiles cannot propagate NaN
                // from a masked key through the matrix products.
                // Load every index before issuing global-to-LDS transfers. A
                // later index load would otherwise wait for an earlier K transfer.
                int keys[4];
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int ki = kt * CH + warp + j * 4;
                    keys[j] =
                        STATS_INDEX_AHEAD && future_keys ? future_keys[j] : (ki < n_valid_t ? load_index(ki) : -1);
                }
                asm volatile("" ::"v"(keys[0]), "v"(keys[1]), "v"(keys[2]), "v"(keys[3]) : "memory");
                if constexpr (direct_glm_stats) {
                    const bool full      = all_keys_valid && (kt + 1) * CH <= n_valid_t;
                    const auto copy_tile = [&](auto full_tile) {
                        constexpr bool Full = decltype(full_tile)::value;
                        bool valid[4];
#    pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int row = warp + 4 * j;
                            const int key = keys[j];
                            valid[j]      = Full || (kt * CH + row < n_valid_t && key >= 0 && key < T_kv);
                            auto* dest    = k_lds + row * glm_main_pitch;
                            if (valid[j]) {
                                __builtin_amdgcn_raw_buffer_load_lds(kv_desc,
                                                                     (__attribute__((address_space(3))) int*)dest,
                                                                     16,
                                                                     key * (D * 2) + lane * 16,
                                                                     0,
                                                                     0,
                                                                     0);
                            } else {
                                auto* zeros = reinterpret_cast<uint64_t*>(dest + lane * 8);
                                zeros[0] = zeros[1] = 0;
                            }
                        }
                        // A wave copies two adjacent 128-byte RoPE rows per issue.
                        // Lane 17 lands after the 8-byte row padding.
                        if (lane < 33 && lane != 16) {
                            const bool second   = lane > 16;
                            const int tail_byte = (lane - (second ? 17 : 0)) * 8;
#    pragma unroll
                            for (int j = 0; j < 4; j += 2) {
                                const int row = j + int(second);
                                const int key = keys[row];
                                auto* dest    = k_lds + glm_rope_base + (warp * 4 + j) * glm_rope_pitch;
                                if (Full || valid[row]) {
                                    __builtin_amdgcn_raw_buffer_load_lds(kv_desc,
                                                                         (__attribute__((address_space(3))) int*)dest,
                                                                         8,
                                                                         key * (D * 2) + 1024 + tail_byte,
                                                                         0,
                                                                         0,
                                                                         0);
                                } else {
                                    reinterpret_cast<uint64_t*>(dest)[lane] = 0;
                                }
                            }
                        }
                    };
                    if (full)
                        copy_tile(std::true_type{});
                    else
                        copy_tile(std::false_type{});
                    return;
                } else if constexpr (RegisterC4 ||
                                     (REGISTER_LONG_STATS && (ND == 36 || (ND == 32 && TOPK == 2051) || GROUP_D512))) {
                    // Issue all four row loads before publishing. The wait has explicit
                    // VGPR operands, so no LDS writer can consume an unfinished load.
                    const saf_intx4 resource = {
                        (int)(uint32_t)kv_addr, (int)(kv_addr >> 32), (int)0x80000000u, 0x00020000};
                    unsigned row_offsets[4];
                    saf_intx4 values[4];
#    pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int row    = warp + j * 4;
                        const int key    = keys[j];
                        const bool valid = kt * CH + row < n_valid_t && (all_keys_valid || (key >= 0 && key < T_kv));
                        row_offsets[j]   = valid ? (unsigned)key * (D * 2) : 0x80000000u;
                        values[j] = saf_raw_buffer_load_i32x4(resource, row_offsets[j] + lane * 16, 0, kv_cache_policy);
                    }
                    constexpr bool BatchRopeTail =
#    if defined(__gfx938__)
                        ND == 36 && FIXED_H == 64;
#    elif defined(__gfx936__)
                        WavePackGlmOperands || (__clang_major__ >= 22 && ND == 36 && TOPK == 2048 && FIXED_H == 64 &&
                                                FUSE_DKV && DISPATCH_GUARD == 5 && !ORDERED);
#    else
                        false;
#    endif
                    if constexpr (BatchRopeTail) {
                        // Half the lanes gather the RoPE columns. Include
                        // their load in the wait for the four NoPE fragments.
                        const unsigned n = (lane / 8) & 3;
                        unsigned base    = row_offsets[0];
#    pragma unroll
                        for (int j = 1; j < 4; ++j) base = n == j ? row_offsets[j] : base;
                        const unsigned offset = lane < 32 ? base + 1024 + (lane % 8) * 16 : 0x80000000u;
                        auto tail             = saf_raw_buffer_load_i32x4(resource, offset, 0, 0);
                        asm volatile(
                            "s_waitcnt vmcnt(0)"
                            : "+v"(values[0]), "+v"(values[1]), "+v"(values[2]), "+v"(values[3]), "+v"(tail)::"memory");
                        if (lane < 32) {
                            __builtin_memcpy(k_lds + (warp + n * 4) * KLD1 + 512 + (lane % 8) * 8, &tail, sizeof(tail));
                        }
                    } else {
                        asm volatile("s_waitcnt vmcnt(0)"
                                     : "+v"(values[0]), "+v"(values[1]), "+v"(values[2]), "+v"(values[3])::"memory");
                    }
                    if constexpr (ND == 36 && !BatchRopeTail) {
                        // Thirty-two lanes issue the four RoPE rows together. This avoids
                        // four sub-wave masks and four separately serialized row loads.
                        if (lane < 32) {
                            const unsigned n = lane / 8;
                            unsigned base    = row_offsets[0];
#    pragma unroll
                            for (int j = 1; j < 4; ++j) base = n == j ? row_offsets[j] : base;
                            const auto tail = saf_raw_buffer_load_i32x4(resource, base + 1024 + (lane % 8) * 16, 0, 0);
                            __builtin_memcpy(k_lds + (warp + n * 4) * KLD1 + 512 + (lane % 8) * 8, &tail, sizeof(tail));
                        }
                    }
#    pragma unroll
                    for (int j = 0; j < 4; ++j) { publish_score_row(j, values[j]); }
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    return;
                }
                if constexpr (REGISTER_LONG_STATS) {
                    // Keep the gather in wave-owned rows. Short-lived payload
                    // registers are released before the next MMAC group.
                    const saf_intx4 resource = {
                        (int)(uint32_t)kv_addr, (int)(kv_addr >> 32), (int)0x80000000u, 0x00020000};
#    pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int row       = warp + j * 4;
                        const int key       = keys[j];
                        const bool valid    = kt * CH + row < n_valid_t && (all_keys_valid || (key >= 0 && key < T_kv));
                        const unsigned byte = valid ? (unsigned)key * (D * 2) + lane * 16 : 0x80000000u;
                        const saf_intx4 main = saf_raw_buffer_load_i32x4(resource, byte, 0, 0);
                        __builtin_memcpy(k_lds + row * KLD1 + lane * 8, &main, sizeof(main));
                        if constexpr (ND == 36) {
                            if (lane < 8) {
                                const unsigned tail_byte = valid ? byte + 1024 : byte;
                                const saf_intx4 tail     = saf_raw_buffer_load_i32x4(resource, tail_byte, 0, 0);
                                __builtin_memcpy(k_lds + row * KLD1 + 512 + lane * 8, &tail, sizeof(tail));
                            }
                        }
                    }
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    return;
                }
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int n      = warp + j * 4;
                    const int ki     = kt * CH + n;
                    const int key    = keys[j];
                    const bool valid = ki < n_valid_t && (all_keys_valid || (key >= 0 && key < T_kv));
#    pragma unroll
                    for (int dc = 0; dc < D; dc += 512) {
                        if (dc + lane * 8 < D) {
                            if (valid) {
                                __builtin_amdgcn_raw_buffer_load_lds(
                                    kv_desc,
                                    (__attribute__((address_space(3))) int*)(k_lds + n * KLD1 + dc),
                                    16,
                                    key * (D * 2) + dc * 2 + lane * 16,
                                    0,
                                    0,
                                    0);
                            } else {
                                uint64_t* dst = (uint64_t*)(k_lds + n * KLD1 + dc + lane * 8);
                                dst[0] = dst[1] = 0;
                            }
                        }
                    }
                }
            }
        };
        constexpr bool STATS_LDS_PREFIX =
            PHASE == 1 && ND == 32 && TOPK == 1152 && (DISPATCH_GUARD == 3 || DISPATCH_GUARD == 4) && !FUSE_DKV;
        using StatsRead4 = unsigned __attribute__((ext_vector_type(4)));
        StatsRead4 stats_first_k[2];
        auto read_stats_prefix = [&]() {
#    pragma unroll
            for (int z = 0; z < 2; z++) {
                const unsigned address = (unsigned)(size_t)(k_lds + (lane & 15) * KLD1 + (lane >> 4) * 4 + z * 32);
                asm volatile("ds_read2_b64 %0, %1 offset0:0 offset1:4"
                             : "=v"(stats_first_k[z])
                             : "v"(address)
                             : "memory");
            }
        };
        if constexpr (DIRECT_STATS) {
            if (!trim_masked_suffix || ntiles > 0) gather_stats(0);
            // All direct transfers must complete before another wave reads K.
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        } else {
            uint64_t pref[PREF1];
            int cnt = prefetch_keys(0, ck_for(0), D / 8, KLD1, 0, pref);
            commit_keys(ck_for(0), D / 8, KLD1, CH, k_lds, pref, cnt);
        }
        __syncthreads();
        if constexpr (STATS_LDS_PREFIX) {
            if (ntiles > 0) read_stats_prefix();
        }
#    if defined(__gfx938__)
        constexpr bool TransposedStats = NativePd && ND == 32 && NDS == 8 && TOPK == 2051 && PHASE == 1 && GDKV == 11 &&
                                         FIXED_H == 64 && DQ_KBUFFER && FUSE_DKV && ORDERED && DISPATCH_GUARD == 0;
#    else
        constexpr bool TransposedStats = false;
#    endif
        float head_m[4], head_inv_l[4], head_neg_avg[4];
        if constexpr (TransposedStats || Csa2NativeStores) {
// The LIT result assigns one key and four consecutive heads to each lane.
// Read the row scalars once and keep them across the K tiles.
#    pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int head  = 4 * g + e;
                head_m[e]       = __shfl(Csa2NativeStores ? m : -m, head, 64);
                head_inv_l[e]   = __shfl(inv_l, head, 64);
                head_neg_avg[e] = __shfl(Csa2NativeStores ? avg : -avg, head, 64);
            }
        }
#    if defined(__gfx938__)
        // Fetch the next K640 tile during the current QK and dO.V MMACs.
        constexpr bool csa2_stats_pipe = DIRECT_STATS && ND == 32 && NDS == 8 && TOPK == 640 && GDKV == 5 &&
                                         !FUSE_DKV && (FIXED_H == 64 || PackOrderedOperands) && DISPATCH_GUARD == 0;
        // Reuse the register prefetch for the row-wise GLM Flash H32 producer.
        constexpr bool glm_flash_h32_stats_pipe =
            GroupedTpStats && ND == 32 && NDS == 8 && TOPK == 2051 && FIXED_H == 32;
        constexpr bool STATS_PIPE =
            RegisterC4 || csa2_stats_pipe || glm_flash_h32_stats_pipe ||
            (DIRECT_STATS && ORDERED && ND == 32 && NDS == 8 && TOPK == 1024 && GDKV == 5 && !FUSE_DKV &&
             FIXED_H == 0 && DISPATCH_GUARD == 0) ||
            (REGISTER_LONG_STATS && ND == 32 && NDS == 8 && TOPK == 2051 && FIXED_H == 64 && FUSE_DKV);
#    else
        // Overlap the next register gather with the current QK and dO·V products.
        constexpr bool STATS_PIPE = GlmFlashTpStats;
#    endif
#    pragma unroll 1
        for (int kt = 0; kt < ntiles; kt++) {
            uint64_t pref[PREF1];
            int cnt       = 0;
            const int nkt = kt + 1;
            if constexpr (!DIRECT_STATS) {
                if (nkt < ntiles) cnt = prefetch_keys(nkt, ck_for(nkt), D / 8, KLD1, 0, pref);
            }
            const int ck = ck_for(kt);

            // The existing row-wide validity flag keeps fully populated rows
            // on the original path.  All four waves inspect the same 16 keys,
            // so an empty tile can bypass MMAC while retaining prefetch/barriers.
            const int ti       = kt * CH + r;
            const int tile_key = all_keys_valid ? 0 : (ti < n_valid_t ? load_index(ti) : -1);
            // The low 16 ballot bits describe the same key tile for every wave.
            // Reuse them for the four score columns instead of reloading each
            // index during softmax. ck also masks the final partial tile.
            // The CTA prologue checked the complete logical index prefix; holes still use tile_masks.
            constexpr bool STATS_VALID_FAST =
                decode_c4 ||
                (PHASE == 1 && ND == 32 && TOPK == 1152 && (DISPATCH_GUARD == 3 || DISPATCH_GUARD == 4) && !FUSE_DKV) ||
                (PHASE == 1 && ND == 36 && (TOPK == 2048 || TOPK == 2051) && FIXED_H == 64 && FUSE_DKV);
            const unsigned tile_mask = STATS_VALID_FAST && all_keys_valid ? ((1u << min(ck, n_valid_t - kt * CH)) - 1u)
                                       : CACHE_TILE_MASK                  ? tile_masks[kt]
                                       : all_keys_valid
                                           ? ((1u << min(ck, n_valid_t - kt * CH)) - 1u)
                                           : ((unsigned)__ballot(tile_key >= 0 && tile_key < T_kv) & 0xffffu);
            const bool active        = tile_mask != 0;
            int next_stats_keys[4];
            if constexpr (STATS_INDEX_AHEAD) {
// LLVM-tracked vector loads overlap the current QK/dOV MMACs.
// The following barrier drains them before gather_stats uses them.
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int key_pos  = nkt * CH + warp + j * 4;
                    const unsigned off = key_pos < n_valid_t ? key_pos * 4u : 0x80000000u;
                    if constexpr (ND == 36 || ORDERED_LONG_INDEX_AHEAD || GlmFlashTpStats)
                        next_stats_keys[j] = key_pos < n_valid_t ? load_index(key_pos) : -1;
                    else
                        next_stats_keys[j] = saf_raw_buffer_load_i32(stats_index_descriptor, off, 0, 0);
                }
            }
            saf_intx4 next_rows[4];
            if constexpr (STATS_PIPE) {
                if (nkt < ntiles) {
                    const saf_intx4 resource = {
                        (int)(uint32_t)kv_addr, (int)(kv_addr >> 32), (int)0x80000000u, 0x00020000};
#    pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int pos = nkt * CH + warp + j * 4;
                        const int key =
                            STATS_INDEX_AHEAD ? next_stats_keys[j] : (pos < n_valid_t ? load_index(pos) : -1);
                        const unsigned offset = (!RegisterC4 || pos < n_valid_t) && key >= 0 && key < T_kv
                                                    ? (unsigned)key * (D * 2) + lane * 16
                                                    : 0x80000000u;
                        next_rows[j]          = saf_raw_buffer_load_i32x4(resource, offset, 0, kv_cache_policy);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
            if (active) {
                du_fill_fragment(sacc, 0.0f);
                du_fill_fragment(dacc, 0.0f);
                if (hq < H) {
                    if constexpr (PHASE == 1 && (ND == 32 || ND == 36)) {
                        // Pair adjacent 16-channel BF16 fragments in the original MMAC order.
                        // After waiting for the current pair, prefetch the next pair
                        // before the current QK/dOV work. Only consume prefetched
                        // registers after the next LGKM wait; no extra LDS is needed.
                        using Read4 = unsigned __attribute__((ext_vector_type(4)));

#    if defined(__gfx938__)
                        constexpr bool RollingStats =
                            Csa2NativeStores || (ND == 32 && NDS == 8 && TOPK == 2051 && PHASE == 1 && GDKV == 11 &&
                                                 FIXED_H == 64 && DQ_KBUFFER && FUSE_DKV && ORDERED);
#    else
                        constexpr bool RollingStats = false;
#    endif
                        if constexpr (RollingStats) {
                            constexpr int Depth = 2, Pairs = ND / 2;
                            Read4 packed[Pairs];
                            const auto issue = [&](int pair) {
                                const unsigned address = stats_lds_pair_address(pair);
                                asm volatile("ds_read2_b64 %0, %1 offset0:0 offset1:4"
                                             : "=v"(packed[pair])
                                             : "v"(address)
                                             : "memory");
                            };
#    pragma unroll
                            for (int pair = 0; pair < Depth; ++pair) issue(pair);
#    pragma unroll
                            for (int pair = 0; pair < Pairs; ++pair) {
                                // Reads are issued in order. Release the oldest operand
                                // as soon as it is ready and keep younger reads in flight.
                                asm volatile("s_waitcnt lgkmcnt(%1)"
                                             : "+v"(packed[pair])
                                             : "n"(min(Depth - 1, Pairs - 1 - pair))
                                             : "memory");
                                if (pair + Depth < Pairs) issue(pair + Depth);
                                DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> bfr0, bfr1;
                                ((unsigned*)&bfr0.x[0])[0] = packed[pair][0];
                                ((unsigned*)&bfr0.x[0])[1] = packed[pair][1];
                                ((unsigned*)&bfr1.x[0])[0] = packed[pair][2];
                                ((unsigned*)&bfr1.x[0])[1] = packed[pair][3];
#    if defined(__gfx938__)
                                if constexpr (TransposedStats || Csa2NativeStores) {
                                    saf_mmac_bf16_lit(sacc, bfr0, qf[2 * pair], sacc);
                                    saf_mmac_bf16_lit(dacc, bfr0, df[2 * pair], dacc);
                                    saf_mmac_bf16_lit(sacc, bfr1, qf[2 * pair + 1], sacc);
                                    saf_mmac_bf16_lit(dacc, bfr1, df[2 * pair + 1], dacc);
                                } else
#    endif
                                {
                                    du_mma_sync(sacc, qf[2 * pair], bfr0, sacc);
                                    du_mma_sync(dacc, df[2 * pair], bfr0, dacc);
                                    du_mma_sync(sacc, qf[2 * pair + 1], bfr1, sacc);
                                    du_mma_sync(dacc, df[2 * pair + 1], bfr1, dacc);
                                }
                            }
                        } else {
                            Read4 packed[ND / 2];
                            if constexpr (STATS_LDS_PREFIX) {
                                // Tie the asynchronous outputs to the wait so no register
                                // copy or reuse can precede completion.
                                asm volatile("s_waitcnt lgkmcnt(0)"
                                             : "+v"(stats_first_k[0]), "+v"(stats_first_k[1])::"memory");
                                packed[0] = stats_first_k[0];
                                packed[1] = stats_first_k[1];
                            } else {
#    pragma unroll
                                for (int z = 0; z < 2; ++z) {
                                    const unsigned address = stats_lds_pair_address(z);
                                    asm volatile("ds_read2_b64 %0, %1 offset0:0 offset1:4"
                                                 : "=v"(packed[z])
                                                 : "v"(address)
                                                 : "memory");
                                }
                            }
#    pragma unroll
                            for (int k = 0; k < ND / 2; k += 2) {
                                // Bind the LDS results to the wait before register consumers.
                                asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(packed[k]), "+v"(packed[k + 1])::"memory");
#    pragma unroll
                                for (int z = 0; z < 2; ++z) {
                                    if (k + 2 + z < ND / 2) {
                                        const unsigned address = stats_lds_pair_address(k + 2 + z);
                                        asm volatile("ds_read2_b64 %0, %1 offset0:0 offset1:4"
                                                     : "=v"(packed[k + 2 + z])
                                                     : "v"(address)
                                                     : "memory");
                                    }
                                }
#    pragma unroll
                                for (int z = 0; z < 2; ++z) {
                                    if (k + z < ND / 2) {
                                        DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> bfr0, bfr1;
                                        ((unsigned*)&bfr0.x[0])[0] = packed[k + z][0];
                                        ((unsigned*)&bfr0.x[0])[1] = packed[k + z][1];
                                        ((unsigned*)&bfr1.x[0])[0] = packed[k + z][2];
                                        ((unsigned*)&bfr1.x[0])[1] = packed[k + z][3];
                                        du_mma_sync(sacc, qf[2 * (k + z)], bfr0, sacc);
                                        if (2 * (k + z) < VALUE_ND) du_mma_sync(dacc, df[2 * (k + z)], bfr0, dacc);
                                        du_mma_sync(sacc, qf[2 * (k + z) + 1], bfr1, sacc);
                                        if (2 * (k + z) + 1 < VALUE_ND)
                                            du_mma_sync(dacc, df[2 * (k + z) + 1], bfr1, dacc);
                                    }
                                }
                            }
                        }
                    } else {
#    pragma unroll
                        for (int kk = 0; kk < ND; kk += 2) {
                            DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> bfr0, bfr1;
                            du_load_matrix_sync(bfr0, k_lds + (size_t)kk * 16, KLD1);
                            du_load_matrix_sync(bfr1, k_lds + (size_t)(kk + 1) * 16, KLD1);
                            du_mma_sync(sacc, qf[kk], bfr0, sacc);
                            if (kk < VALUE_ND) du_mma_sync(dacc, df[kk], bfr0, dacc);
                            du_mma_sync(sacc, qf[kk + 1], bfr1, sacc);
                            if (kk + 1 < VALUE_ND) du_mma_sync(dacc, df[kk + 1], bfr1, dacc);
                        }
                    }
                }
            }
            DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> tail_k[4];
            if constexpr (FUSED_TAIL) {
                if (active) {
                    if constexpr (GDKV == 11) {
                        using TailRead4 = unsigned __attribute__((ext_vector_type(4)));
                        TailRead4 tr[4];
#    pragma unroll
                        for (int j = 0; j < 4; j++) {
                            const unsigned addr = (unsigned)(size_t)(k_lds + (g * 4) * KLD1 + 512 + j * 16 + r);
                            asm volatile("ds_read_u16 %0, %4 offset:0\n\t"
                                     "ds_read_u16 %1, %4 offset:%5\n\t"
                                     "ds_read_u16 %2, %4 offset:%6\n\t"
                                     "ds_read_u16 %3, %4 offset:%7"
                          : "=&v"(tr[j][0]),"=&v"(tr[j][1]),"=&v"(tr[j][2]),"=&v"(tr[j][3])
                          : "v"(addr),"n"(KLD1*2),"n"(KLD1*4),"n"(KLD1*6) : "memory");
                        }
                        // Preserve every physical return until all sixteen LDS loads complete.
                        asm volatile("s_waitcnt lgkmcnt(0)"
                                     : "+v"(tr[0]), "+v"(tr[1]), "+v"(tr[2]), "+v"(tr[3])::"memory");
#    pragma unroll
                        for (int j = 0; j < 4; j++) {
                            ((uint32_t*)&tail_k[j].x[0])[0] = tr[j][0] | (tr[j][1] << 16);
                            ((uint32_t*)&tail_k[j].x[0])[1] = tr[j][2] | (tr[j][3] << 16);
                        }
                    } else {
#    pragma unroll
                        for (int j = 0; j < 4; j++) {
                            du_load_matrix_sync(tail_k[j], k_lds + 512 + j * 16, KLD1);
                            // Complete every old-tile LDS read before the global-to-LDS
                            // overwrite barrier. These operands remain live through dQ.
                            asm volatile("" ::"v"(*(const uint64_t*)&tail_k[j].x[0]) : "memory");
                        }
                    }
                }
            }
            if constexpr (STATS_PIPE) {
                if (nkt < ntiles) {
                    asm volatile(
                        "s_waitcnt vmcnt(0)"
                        : "+v"(next_rows[0]), "+v"(next_rows[1]), "+v"(next_rows[2]), "+v"(next_rows[3])::"memory");
                    __syncthreads();
#    pragma unroll
                    for (int j = 0; j < 4; ++j) publish_score_row(j, next_rows[j]);
                }
            } else if constexpr (DIRECT_STATS) {
                // All waves have finished reading K. Reuse the same LDS tile
                // while softmax and packed P/dS stores consume only registers.
                __syncthreads();
                if (nkt < ntiles) {
                    if constexpr (STATS_INDEX_AHEAD)
                        gather_stats(nkt, next_stats_keys);
                    else
                        gather_stats(nkt);
                }
            }
            if (active) {
                {
                    const bool ok0 = (tile_mask >> (TransposedStats ? r : (g + 0))) & 1u;
                    const bool ok1 = (tile_mask >> (TransposedStats ? r : (g + 4))) & 1u;
                    const bool ok2 = (tile_mask >> (TransposedStats ? r : (g + 8))) & 1u;
                    const bool ok3 = (tile_mask >> (TransposedStats ? r : (g + 12))) & 1u;
                    const float s0 = lane_ok ? sacc.x[0] * softmax_scale : -INFINITY;
                    const float s1 = lane_ok ? sacc.x[1] * softmax_scale : -INFINITY;
                    const float s2 = lane_ok ? sacc.x[2] * softmax_scale : -INFINITY;
                    const float s3 = lane_ok ? sacc.x[3] * softmax_scale : -INFINITY;
                    float p0, p1, p2, p3, dl0, dl1, dl2, dl3;
#    if defined(__gfx938__)
                    if constexpr (PHASE == 1 && ND == 32 && NDS == 8 && (TOPK == 2048 || TOPK == 2051) && GDKV == 11 &&
                                  FIXED_H == 64 && FUSE_DKV && ORDERED && DISPATCH_GUARD == 0) {
                        using namespace hip_dsa_stats_packed;
                        saf_f2 x01, x23;
                        if constexpr (TransposedStats) {
                            const saf_f2 scale = {softmax_scale, softmax_scale};
                            x01                = saf_pk_add(saf_pk_mul((saf_f2){sacc.x[0], sacc.x[1]}, scale),
                                             (saf_f2){head_m[0], head_m[1]});
                            x23                = saf_pk_add(saf_pk_mul((saf_f2){sacc.x[2], sacc.x[3]}, scale),
                                             (saf_f2){head_m[2], head_m[3]});
                        } else {
                            x01 = {s0 - m, s1 - m};
                            x23 = {s2 - m, s3 - m};
                        }
                        saf_f2 e01, e23;
                        if constexpr (TOPK == 2051) {
                            saf_bounded_exp_pairs<TransposedStats>(x01, x23, e01, e23, r);
                        } else {
                            e01 = saf_bounded_exp_pair(x01);
                            e23 = saf_bounded_exp_pair(x23);
                        }
                        const saf_f2 a = saf_pk_mul(
                            e01,
                            (saf_f2){TransposedStats ? head_inv_l[0] : inv_l, TransposedStats ? head_inv_l[1] : inv_l});
                        const saf_f2 b = saf_pk_mul(
                            e23,
                            (saf_f2){TransposedStats ? head_inv_l[2] : inv_l, TransposedStats ? head_inv_l[3] : inv_l});
                        p0                    = (TransposedStats || (ok0 && lane_ok)) ? a[0] : 0.f;
                        p1                    = (TransposedStats || (ok1 && lane_ok)) ? a[1] : 0.f;
                        p2                    = (TransposedStats || (ok2 && lane_ok)) ? b[0] : 0.f;
                        p3                    = (TransposedStats || (ok3 && lane_ok)) ? b[1] : 0.f;
                        const saf_f2 a_diff   = saf_pk_add((saf_f2){dacc.x[0], dacc.x[1]},
                                                         (saf_f2){TransposedStats ? head_neg_avg[0] : -avg,
                                                                  TransposedStats ? head_neg_avg[1] : -avg});
                        const saf_f2 b_diff   = saf_pk_add((saf_f2){dacc.x[2], dacc.x[3]},
                                                         (saf_f2){TransposedStats ? head_neg_avg[2] : -avg,
                                                                  TransposedStats ? head_neg_avg[3] : -avg});
                        const saf_f2 a_grad   = saf_pk_mul((saf_f2){p0, p1}, a_diff);
                        const saf_f2 b_grad   = saf_pk_mul((saf_f2){p2, p3}, b_diff);
                        const saf_f2 a_scaled = saf_pk_mul(a_grad, (saf_f2){softmax_scale, softmax_scale});
                        const saf_f2 b_scaled = saf_pk_mul(b_grad, (saf_f2){softmax_scale, softmax_scale});
                        dl0                   = (TransposedStats || (ok0 && lane_ok)) ? a_scaled[0] : 0.f;
                        dl1                   = (TransposedStats || (ok1 && lane_ok)) ? a_scaled[1] : 0.f;
                        dl2                   = (TransposedStats || (ok2 && lane_ok)) ? b_scaled[0] : 0.f;
                        dl3                   = (TransposedStats || (ok3 && lane_ok)) ? b_scaled[1] : 0.f;
                    } else
#    endif
                    {
                        p0             = (ok0 && lane_ok) ? hip_dsa_numeric::softmax_exp(s0 - m) * inv_l : 0.0f;
                        p1             = (ok1 && lane_ok) ? hip_dsa_numeric::softmax_exp(s1 - m) * inv_l : 0.0f;
                        p2             = (ok2 && lane_ok) ? hip_dsa_numeric::softmax_exp(s2 - m) * inv_l : 0.0f;
                        p3             = (ok3 && lane_ok) ? hip_dsa_numeric::softmax_exp(s3 - m) * inv_l : 0.0f;
                        const float d0 = dacc.x[0], d1 = dacc.x[1];
                        const float d2 = dacc.x[2], d3 = dacc.x[3];
                        // cuDNN SM90 scales dS in FP32 before converting to the MMA
                        // operand again. Keep FP32 P here; its BF16 copy is only for PV.
                        dl0 = (ok0 && lane_ok) ? p0 * (d0 - avg) * softmax_scale : 0.0f;
                        dl1 = (ok1 && lane_ok) ? p1 * (d1 - avg) * softmax_scale : 0.0f;
                        dl2 = (ok2 && lane_ok) ? p2 * (d2 - avg) * softmax_scale : 0.0f;
                        dl3 = (ok3 && lane_ok) ? p3 * (d3 - avg) * softmax_scale : 0.0f;
                    }
                    uint32_t rounded_ds[4];
                    if constexpr (FUSED_TAIL) {
                        rounded_ds[0] = hip_dsa_numeric::bf16_rne(dl0);
                        rounded_ds[1] = hip_dsa_numeric::bf16_rne(dl1);
                        rounded_ds[2] = hip_dsa_numeric::bf16_rne(dl2);
                        rounded_ds[3] = hip_dsa_numeric::bf16_rne(dl3);
                        // Transpose the four lane groups' BF16 dS registers: the
                        // accumulator uses keys g+4*e, the A operand uses 4*g+e.
                        uint32_t x[4], y[4];
#    pragma unroll
                        for (int e = 0; e < 4; e++) {
                            uint32_t peer = __shfl_xor(rounded_ds[e ^ 1], 16);
                            x[e]          = ((g ^ e) & 1) ? peer : rounded_ds[e];
                        }
#    pragma unroll
                        for (int e = 0; e < 4; e++) {
                            uint32_t peer = __shfl_xor(x[e ^ 2], 32);
                            y[e]          = ((g ^ e) & 2) ? peer : x[e];
                        }
                        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> ds;
#    pragma unroll
                        for (int e = 0; e < 4; e++) *(uint16_t*)&ds.x[e] = (uint16_t)y[e];
#    pragma unroll
                        for (int j = 0; j < 4; j++) du_mma_sync(tail_dq[j], ds, tail_k[j], tail_dq[j]);
                    }

                    // dl and P are stored transposed (T, topk, H): for a fixed key
                    // the 16 lane-heads write consecutive h (coalesced), and the
                    // dkv phase below re-reads them as 8B per-lane vectors.  Keys
                    // beyond ck / n_valid_t are zeroed (their K rows are zeroed
                    // too, so they cannot leak into dkv/dq).
                    // Wait for next K before issuing this tile's independent stores.
                    // The LDS barrier below then permits those stores to overlap the
                    // next QK/dOV contraction. No next-tile reader consumes P/dS here.
                    if constexpr (DIRECT_STATS) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                    if constexpr (STATS_LDS_PREFIX) {
                        // Same second CTA barrier, now before independent P/dS stores.
                        // All K copies/invalid-row zeros are visible before the reads.
                        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                        if (nkt < ntiles) read_stats_prefix();
                    }
                    if constexpr (Csa2NativeStores) {
                        if (r < ck) {
                            saf_u4e packed{0, 0, 0, 0};
                            if (tile_mask & (1u << r)) {
#    pragma unroll
                                for (int e = 0; e < 4; ++e) {
                                    // The original first key sub-fragment contracts scale and max.
                                    // After transposing, choose that operation by key position, not head.
                                    float exponent;
                                    if (r < 4) {
                                        exponent = __builtin_fmaf(sacc.x[e], softmax_scale, -head_m[e]);
                                    } else {
#    pragma clang fp contract(off)
                                        exponent = sacc.x[e] * softmax_scale - head_m[e];
                                    }
                                    const float p  = hip_dsa_numeric::softmax_exp(exponent) * head_inv_l[e];
                                    const float ds = p * (dacc.x[e] - head_neg_avg[e]) * softmax_scale;
                                    packed[e]      = hip_dsa_numeric::bf16_pair(p, ds);
                                }
                            }
                            auto* pdl =
                                reinterpret_cast<saf_u4e*>(pdl_ws + ((size_t)t * topk + kt * CH + r) * H + hq + 4 * g);
                            __builtin_nontemporal_store(packed, pdl);
                        }
                    } else if constexpr (TransposedStats) {
                        const saf_u4e packed = {
                            hip_dsa_numeric::bf16_pair(p0, p1),
                            hip_dsa_numeric::bf16_pair(p2, p3),
                            hip_dsa_numeric::bf16_pair(dl0, dl1),
                            hip_dsa_numeric::bf16_pair(dl2, dl3),
                        };
                        auto* pdl =
                            reinterpret_cast<saf_u4e*>(pdl_ws + ((size_t)t * topk + kt * CH + r) * H + hq + 4 * g);
                        if (__builtin_amdgcn_readfirstlane(tile_mask) == 0xffffu) {
                            __builtin_nontemporal_store(packed, pdl);
                        } else if (r < ck) {
                            __builtin_nontemporal_store(ok0 ? packed : saf_u4e{0, 0, 0, 0}, pdl);
                        }
                    } else {
                        const int store_head = NativePd ? ((h & ~3) | ((h & 1) << 1) | ((h & 2) >> 1)) : h;
                        uint32_t* pdl        = pdl_ws + ((size_t)t * topk + kt * CH + g) * H + store_head;
#    if defined(__gfx938__)
                        // For a full tile, every lane may issue all four non-temporal stores.
                        // The four key positions are 1024 bytes apart in the H64 workspace.
                        constexpr bool FastFullStores = ND == 32 && NDS == 8 && TOPK == 2051 && PHASE == 1 &&
                                                        GDKV == 11 && FIXED_H == 64 && FUSE_DKV && ORDERED &&
                                                        DISPATCH_GUARD == 0;
                        if (FastFullStores && tile_mask == 0xffffu) {
                            const uint32_t a = NativePd ? saf_pack_pd_quad(hip_dsa_numeric::bf16_pair(p0, dl0), h)
                                                        : hip_dsa_numeric::bf16_pair(p0, dl0);
                            const uint32_t b = NativePd ? saf_pack_pd_quad(hip_dsa_numeric::bf16_pair(p1, dl1), h)
                                                        : hip_dsa_numeric::bf16_pair(p1, dl1);
                            const uint32_t c = NativePd ? saf_pack_pd_quad(hip_dsa_numeric::bf16_pair(p2, dl2), h)
                                                        : hip_dsa_numeric::bf16_pair(p2, dl2);
                            const uint32_t d = NativePd ? saf_pack_pd_quad(hip_dsa_numeric::bf16_pair(p3, dl3), h)
                                                        : hip_dsa_numeric::bf16_pair(p3, dl3);
                            asm volatile(
                            "global_store_dword %0, %1, off glc slc\n\t"
                            "global_store_dword %0, %2, off offset:1024 glc slc\n\t"
                            "global_store_dword %0, %3, off offset:2048 glc slc\n\t"
                            "global_store_dword %0, %4, off offset:3072 glc slc"
                            :: "v"(pdl), "v"(a), "v"(b), "v"(c), "v"(d) : "memory");
                        } else
#    endif
                            if (lane_ok) {
                            const auto pack_pd = [&](int slot, float p, float ds) {
                                if constexpr (FUSED_TAIL && WavePackGlmOperands) {
                                    // The RoPE contraction has already rounded this dS.
                                    return uint32_t(hip_dsa_numeric::bf16_rne(p)) | (rounded_ds[slot] << 16);
                                } else {
                                    return hip_dsa_numeric::bf16_pair(p, ds);
                                }
                            };
                            // Streaming stores: the P/dS workspace is written once here and
                            // streamed by the dKV/dQ passes, so allocating it in L2 can
                            // evicts the KV rows this same kernel re-reads.
                            if (g + 0 < ck) {
                                const uint32_t packed = ok0 ? pack_pd(0, p0, dl0) : 0u;
                                saf_nt_store_u32(pdl + 0, NativePd ? saf_pack_pd_quad(packed, h) : packed);
                            }
                            if (g + 4 < ck) {
                                const uint32_t packed = ok1 ? pack_pd(1, p1, dl1) : 0u;
                                saf_nt_store_u32(pdl + 4 * (size_t)H, NativePd ? saf_pack_pd_quad(packed, h) : packed);
                            }
                            if (g + 8 < ck) {
                                const uint32_t packed = ok2 ? pack_pd(2, p2, dl2) : 0u;
                                saf_nt_store_u32(pdl + 8 * (size_t)H, NativePd ? saf_pack_pd_quad(packed, h) : packed);
                            }
                            if (g + 12 < ck) {
                                const uint32_t packed = ok3 ? pack_pd(3, p3, dl3) : 0u;
                                saf_nt_store_u32(pdl + 12 * (size_t)H, NativePd ? saf_pack_pd_quad(packed, h) : packed);
                            }
                        }
                    }
                    if constexpr (STATS_LDS_PREFIX)
                        asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(stats_first_k[0]), "+v"(stats_first_k[1])::"memory");
                }
            } else {
                if constexpr (DIRECT_STATS) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                if constexpr (STATS_LDS_PREFIX) {
                    // Same second CTA barrier, now before independent P/dS stores.
                    // All K copies/invalid-row zeros are visible before the reads.
                    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                    if (nkt < ntiles) read_stats_prefix();
                }
                if (lane_ok) {
// Holes inside the logical traversal still need initialized
// workspace; only whole tiles beyond n_valid_t are omitted.
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const int key = kt * CH + g + e * 4;
                        if (key < topk) saf_nt_store_u32(pdl_ws + ((size_t)t * topk + key) * H + h, 0u);
                    }
                }
                if constexpr (STATS_LDS_PREFIX)
                    asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(stats_first_k[0]), "+v"(stats_first_k[1])::"memory");
            }
            if constexpr (!DIRECT_STATS) __syncthreads();
            if constexpr (DIRECT_STATS) {
                // Same barrier as sparse_attn_mla_common.h::lds_barrier: all
                // waves already waited for their global-to-LDS K transfers.
                if constexpr (!STATS_LDS_PREFIX) asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
            } else {
                if (nkt < ntiles) commit_keys(ck_for(nkt), D / 8, KLD1, CH, k_lds, pref, cnt);
                __syncthreads();
            }
        }

        if constexpr (FUSED_TAIL) {
            if (lane_ok) {
#    pragma unroll
                for (int j = 0; j < 4; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        float x = tail_dq[j].x[e];
                        dq[((size_t)t * 64 + h) * 576 + 512 + j * 16 + g + 4 * e] =
                            (x != x) ? (uint16_t)0x7fc0 : hip_dsa_numeric::bf16_rne(x);
                    }
                }
            }
        }
        // Reuse the FP32 dO.O reduction, including the forward output rounding.

        if (lane_ok && g == 0) {
            if constexpr (ORDERED)
                dsink[(size_t)t * head_stride + h] = -P_sink * avg;
            else
                atomicAdd(&dsink[h], -P_sink * avg);
        }

        if constexpr (FUSE_DKV && ND == 36) {
#    pragma unroll
            for (int kk = VALUE_ND; kk < ND; kk++) {
#    pragma unroll
                for (int e = 0; e < 4; e++) df[kk].x[e] = hbf16(0);
            }
        }

        // The ordered phase-1 producer selects wave-local Q/dO packing
        // with the template bit reserved for K buffering in phase 4.
#    if defined(__gfx938__)
        constexpr bool WavePack = PackOrderedOperands || (PHASE == 1 && ND == 32 && TOPK == 2051 && GDKV == 11 &&
                                                          FIXED_H == 64 && DQ_KBUFFER && FUSE_DKV && ORDERED);
#    else
        constexpr bool WavePack = WavePackGlmOperands;
#    endif
        if constexpr (WavePack) {
            static_assert(!WavePackGlmOperands ||
                          (ND == 36 && PHASE == 1 && GDKV == 11 && FIXED_H == 64 && TOPK == 2048 && FUSE_DKV &&
                           !ORDERED && !NativePd && !PackOrderedOperands));
            // The last score tile's CTA barrier retired all K readers.
            // Each wave only reads its own LDS slot for the rest of the kernel.
            constexpr int Batch  = 4;
            constexpr int Matrix = NativePd ? 4 * 5 * 16 : 16 * 16;
            auto* tile           = reinterpret_cast<uint16_t*>(smem_raw) + warp * 2 * Batch * Matrix;
            auto* packed         = PackOrderedOperands ? reinterpret_cast<saf_u4e*>(dkv_float)
                                                       : reinterpret_cast<saf_u4e*>(pdl_ws + (size_t)T * topk * 64 +
                                                                            (((size_t)T * T_kv + 63) & ~size_t(63)));
            unsigned nonfinite   = 0;
#    pragma unroll
            for (int dim = 0; dim < ND; dim += Batch) {
                const int col_group = g ^ (r >> 2);
#    pragma unroll
                for (int i = 0; i < Batch; ++i) {
                    __builtin_memcpy(tile + i * Matrix + (r + (NativePd ? r >> 2 : 0)) * 16 + col_group * 4,
                                     &qf[dim + i].x[0],
                                     sizeof(uint64_t));
                    __builtin_memcpy(tile + (Batch + i) * Matrix + (r + (NativePd ? r >> 2 : 0)) * 16 + col_group * 4,
                                     &df[dim + i].x[0],
                                     sizeof(uint64_t));
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                using Pair = unsigned __attribute__((ext_vector_type(2)));
                Pair q01[Batch], q23[Batch], d01[Batch], d23[Batch];
                const int col         = (((r >> 2) ^ g) * 4) + (r & 2);
                const uint32_t select = r & 1 ? 0x07060302u : 0x05040100u;
#    pragma unroll
                for (int i = 0; i < Batch; ++i) {
                    const unsigned addr = (unsigned)(size_t)(tile + i * Matrix + g * (NativePd ? 5 : 4) * 16 + col);
                    const unsigned addr_dout = addr + Batch * Matrix * sizeof(uint16_t);
                    asm volatile("ds_read2_b32 %0, %4 offset0:0 offset1:8\n\t"
                                 "ds_read2_b32 %1, %4 offset0:16 offset1:24\n\t"
                                 "ds_read2_b32 %2, %5 offset0:0 offset1:8\n\t"
                                 "ds_read2_b32 %3, %5 offset0:16 offset1:24"
                                 : "=&v"(q01[i]), "=&v"(q23[i]), "=&v"(d01[i]), "=&v"(d23[i])
                                 : "v"(addr), "v"(addr_dout) : "memory");
                }
#    pragma unroll
                for (int i = 0; i < Batch; ++i) {
                    asm volatile("s_waitcnt lgkmcnt(0)"
                                 : "+v"(q01[i]), "+v"(q23[i]), "+v"(d01[i]), "+v"(d23[i])::"memory");
                    const saf_u4e bits = {__builtin_amdgcn_perm(q01[i][1], q01[i][0], select),
                                          __builtin_amdgcn_perm(q23[i][1], q23[i][0], select),
                                          __builtin_amdgcn_perm(d01[i][1], d01[i][0], select),
                                          __builtin_amdgcn_perm(d23[i][1], d23[i][0], select)};
                    if constexpr (!WavePackGlmOperands) {
#    pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const unsigned word = bits[e];
                            // A zero missing exponent borrows into its half's sign bit.
                            // A borrow into the upper half from a zero lower half is harmless:
                            // the lower half itself already identifies a nonfinite operand.
                            const unsigned missing  = ~word & 0x7f807f80u;
                            nonfinite              |= missing - 0x00010001u;
                        }
                    }
                    __builtin_nontemporal_store(bits, packed + (((size_t)t * ND + dim + i) * 4 + warp) * 64 + lane);
                }
            }
            // Native K2051 distinguishes duplicates from nonfinite operands
            // so the duplicate MMAC chain can safely evaluate absent-key zeros.
            if constexpr (!WavePackGlmOperands) {
                if (__any(nonfinite & 0x80008000u) && lane == 0) atomicOr(done_count, PackOrderedOperands ? 1 : 2);
            }
        }
        if constexpr (FUSE_DKV && !WavePack) {
            static_assert(PHASE == 1 && (ND == 32 || ND == 36) && FIXED_H == 64);
            constexpr int CG = ND / 4;
            // One CTA owns all 64 heads of one query. Reuse the exact Q/dO
            // BF16 register bits. Exchange 128-column wave slices through a
            // 16-KiB LDS tile, replacing only already-consumed fragments.
            // Constant register indices avoid local-memory array addressing.
            constexpr int TP = CG * 16 + 4, TS = 16 * TP;
            hbf16* tq = (hbf16*)smem_raw;
            hbf16* td = tq + 2 * TS;
            if (warp == 0) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        tq[0 * TS + r * TP + j * 16 + g * 4 + e] = qf[0 * CG + j].x[e];
                        td[0 * TS + r * TP + j * 16 + g * 4 + e] = df[0 * CG + j].x[e];
                    }
                }
            }
            __syncthreads();
            if (warp == 0) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        qf[0 * CG + j].x[e] = tq[0 * TS + (g * 4 + e) * TP + j * 16 + r];
                        df[0 * CG + j].x[e] = td[0 * TS + (g * 4 + e) * TP + j * 16 + r];
                    }
                    asm volatile("" ::"v"(*(const uint64_t*)&qf[0 * CG + j].x[0]),
                                 "v"(*(const uint64_t*)&df[0 * CG + j].x[0])
                                 : "memory");
                }
            }
            __syncthreads();
            if (warp == 0) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        tq[0 * TS + r * TP + j * 16 + g * 4 + e] = qf[1 * CG + j].x[e];
                        td[0 * TS + r * TP + j * 16 + g * 4 + e] = df[1 * CG + j].x[e];
                    }
                }
            }
            if (warp == 1) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        tq[1 * TS + r * TP + j * 16 + g * 4 + e] = qf[0 * CG + j].x[e];
                        td[1 * TS + r * TP + j * 16 + g * 4 + e] = df[0 * CG + j].x[e];
                    }
                }
            }
            __syncthreads();
            if (warp == 0) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        qf[1 * CG + j].x[e] = tq[1 * TS + (g * 4 + e) * TP + j * 16 + r];
                        df[1 * CG + j].x[e] = td[1 * TS + (g * 4 + e) * TP + j * 16 + r];
                    }
                    asm volatile("" ::"v"(*(const uint64_t*)&qf[1 * CG + j].x[0]),
                                 "v"(*(const uint64_t*)&df[1 * CG + j].x[0])
                                 : "memory");
                }
            }
            if (warp == 1) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        qf[0 * CG + j].x[e] = tq[0 * TS + (g * 4 + e) * TP + j * 16 + r];
                        df[0 * CG + j].x[e] = td[0 * TS + (g * 4 + e) * TP + j * 16 + r];
                    }
                    asm volatile("" ::"v"(*(const uint64_t*)&qf[0 * CG + j].x[0]),
                                 "v"(*(const uint64_t*)&df[0 * CG + j].x[0])
                                 : "memory");
                }
            }
            __syncthreads();
            if (warp == 0) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        tq[0 * TS + r * TP + j * 16 + g * 4 + e] = qf[2 * CG + j].x[e];
                        td[0 * TS + r * TP + j * 16 + g * 4 + e] = df[2 * CG + j].x[e];
                    }
                }
            }
            if (warp == 2) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        tq[1 * TS + r * TP + j * 16 + g * 4 + e] = qf[0 * CG + j].x[e];
                        td[1 * TS + r * TP + j * 16 + g * 4 + e] = df[0 * CG + j].x[e];
                    }
                }
            }
            __syncthreads();
            if (warp == 0) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        qf[2 * CG + j].x[e] = tq[1 * TS + (g * 4 + e) * TP + j * 16 + r];
                        df[2 * CG + j].x[e] = td[1 * TS + (g * 4 + e) * TP + j * 16 + r];
                    }
                    asm volatile("" ::"v"(*(const uint64_t*)&qf[2 * CG + j].x[0]),
                                 "v"(*(const uint64_t*)&df[2 * CG + j].x[0])
                                 : "memory");
                }
            }
            if (warp == 2) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        qf[0 * CG + j].x[e] = tq[0 * TS + (g * 4 + e) * TP + j * 16 + r];
                        df[0 * CG + j].x[e] = td[0 * TS + (g * 4 + e) * TP + j * 16 + r];
                    }
                    asm volatile("" ::"v"(*(const uint64_t*)&qf[0 * CG + j].x[0]),
                                 "v"(*(const uint64_t*)&df[0 * CG + j].x[0])
                                 : "memory");
                }
            }
            __syncthreads();
            if (warp == 0) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        tq[0 * TS + r * TP + j * 16 + g * 4 + e] = qf[3 * CG + j].x[e];
                        td[0 * TS + r * TP + j * 16 + g * 4 + e] = df[3 * CG + j].x[e];
                    }
                }
            }
            if (warp == 3) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        tq[1 * TS + r * TP + j * 16 + g * 4 + e] = qf[0 * CG + j].x[e];
                        td[1 * TS + r * TP + j * 16 + g * 4 + e] = df[0 * CG + j].x[e];
                    }
                }
            }
            __syncthreads();
            if (warp == 0) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        qf[3 * CG + j].x[e] = tq[1 * TS + (g * 4 + e) * TP + j * 16 + r];
                        df[3 * CG + j].x[e] = td[1 * TS + (g * 4 + e) * TP + j * 16 + r];
                    }
                    asm volatile("" ::"v"(*(const uint64_t*)&qf[3 * CG + j].x[0]),
                                 "v"(*(const uint64_t*)&df[3 * CG + j].x[0])
                                 : "memory");
                }
            }
            if (warp == 3) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        qf[0 * CG + j].x[e] = tq[0 * TS + (g * 4 + e) * TP + j * 16 + r];
                        df[0 * CG + j].x[e] = td[0 * TS + (g * 4 + e) * TP + j * 16 + r];
                    }
                    asm volatile("" ::"v"(*(const uint64_t*)&qf[0 * CG + j].x[0]),
                                 "v"(*(const uint64_t*)&df[0 * CG + j].x[0])
                                 : "memory");
                }
            }
            __syncthreads();
            if (warp == 1) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        tq[0 * TS + r * TP + j * 16 + g * 4 + e] = qf[1 * CG + j].x[e];
                        td[0 * TS + r * TP + j * 16 + g * 4 + e] = df[1 * CG + j].x[e];
                    }
                }
            }
            __syncthreads();
            if (warp == 1) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        qf[1 * CG + j].x[e] = tq[0 * TS + (g * 4 + e) * TP + j * 16 + r];
                        df[1 * CG + j].x[e] = td[0 * TS + (g * 4 + e) * TP + j * 16 + r];
                    }
                    asm volatile("" ::"v"(*(const uint64_t*)&qf[1 * CG + j].x[0]),
                                 "v"(*(const uint64_t*)&df[1 * CG + j].x[0])
                                 : "memory");
                }
            }
            __syncthreads();
            if (warp == 1) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        tq[0 * TS + r * TP + j * 16 + g * 4 + e] = qf[2 * CG + j].x[e];
                        td[0 * TS + r * TP + j * 16 + g * 4 + e] = df[2 * CG + j].x[e];
                    }
                }
            }
            if (warp == 2) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        tq[1 * TS + r * TP + j * 16 + g * 4 + e] = qf[1 * CG + j].x[e];
                        td[1 * TS + r * TP + j * 16 + g * 4 + e] = df[1 * CG + j].x[e];
                    }
                }
            }
            __syncthreads();
            if (warp == 1) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        qf[2 * CG + j].x[e] = tq[1 * TS + (g * 4 + e) * TP + j * 16 + r];
                        df[2 * CG + j].x[e] = td[1 * TS + (g * 4 + e) * TP + j * 16 + r];
                    }
                    asm volatile("" ::"v"(*(const uint64_t*)&qf[2 * CG + j].x[0]),
                                 "v"(*(const uint64_t*)&df[2 * CG + j].x[0])
                                 : "memory");
                }
            }
            if (warp == 2) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        qf[1 * CG + j].x[e] = tq[0 * TS + (g * 4 + e) * TP + j * 16 + r];
                        df[1 * CG + j].x[e] = td[0 * TS + (g * 4 + e) * TP + j * 16 + r];
                    }
                    asm volatile("" ::"v"(*(const uint64_t*)&qf[1 * CG + j].x[0]),
                                 "v"(*(const uint64_t*)&df[1 * CG + j].x[0])
                                 : "memory");
                }
            }
            __syncthreads();
            if (warp == 1) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        tq[0 * TS + r * TP + j * 16 + g * 4 + e] = qf[3 * CG + j].x[e];
                        td[0 * TS + r * TP + j * 16 + g * 4 + e] = df[3 * CG + j].x[e];
                    }
                }
            }
            if (warp == 3) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        tq[1 * TS + r * TP + j * 16 + g * 4 + e] = qf[1 * CG + j].x[e];
                        td[1 * TS + r * TP + j * 16 + g * 4 + e] = df[1 * CG + j].x[e];
                    }
                }
            }
            __syncthreads();
            if (warp == 1) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        qf[3 * CG + j].x[e] = tq[1 * TS + (g * 4 + e) * TP + j * 16 + r];
                        df[3 * CG + j].x[e] = td[1 * TS + (g * 4 + e) * TP + j * 16 + r];
                    }
                    asm volatile("" ::"v"(*(const uint64_t*)&qf[3 * CG + j].x[0]),
                                 "v"(*(const uint64_t*)&df[3 * CG + j].x[0])
                                 : "memory");
                }
            }
            if (warp == 3) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        qf[1 * CG + j].x[e] = tq[0 * TS + (g * 4 + e) * TP + j * 16 + r];
                        df[1 * CG + j].x[e] = td[0 * TS + (g * 4 + e) * TP + j * 16 + r];
                    }
                    asm volatile("" ::"v"(*(const uint64_t*)&qf[1 * CG + j].x[0]),
                                 "v"(*(const uint64_t*)&df[1 * CG + j].x[0])
                                 : "memory");
                }
            }
            __syncthreads();
            if (warp == 2) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        tq[0 * TS + r * TP + j * 16 + g * 4 + e] = qf[2 * CG + j].x[e];
                        td[0 * TS + r * TP + j * 16 + g * 4 + e] = df[2 * CG + j].x[e];
                    }
                }
            }
            __syncthreads();
            if (warp == 2) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        qf[2 * CG + j].x[e] = tq[0 * TS + (g * 4 + e) * TP + j * 16 + r];
                        df[2 * CG + j].x[e] = td[0 * TS + (g * 4 + e) * TP + j * 16 + r];
                    }
                    asm volatile("" ::"v"(*(const uint64_t*)&qf[2 * CG + j].x[0]),
                                 "v"(*(const uint64_t*)&df[2 * CG + j].x[0])
                                 : "memory");
                }
            }
            __syncthreads();
            if (warp == 2) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        tq[0 * TS + r * TP + j * 16 + g * 4 + e] = qf[3 * CG + j].x[e];
                        td[0 * TS + r * TP + j * 16 + g * 4 + e] = df[3 * CG + j].x[e];
                    }
                }
            }
            if (warp == 3) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        tq[1 * TS + r * TP + j * 16 + g * 4 + e] = qf[2 * CG + j].x[e];
                        td[1 * TS + r * TP + j * 16 + g * 4 + e] = df[2 * CG + j].x[e];
                    }
                }
            }
            __syncthreads();
            if (warp == 2) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        qf[3 * CG + j].x[e] = tq[1 * TS + (g * 4 + e) * TP + j * 16 + r];
                        df[3 * CG + j].x[e] = td[1 * TS + (g * 4 + e) * TP + j * 16 + r];
                    }
                    asm volatile("" ::"v"(*(const uint64_t*)&qf[3 * CG + j].x[0]),
                                 "v"(*(const uint64_t*)&df[3 * CG + j].x[0])
                                 : "memory");
                }
            }
            if (warp == 3) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        qf[2 * CG + j].x[e] = tq[0 * TS + (g * 4 + e) * TP + j * 16 + r];
                        df[2 * CG + j].x[e] = td[0 * TS + (g * 4 + e) * TP + j * 16 + r];
                    }
                    asm volatile("" ::"v"(*(const uint64_t*)&qf[2 * CG + j].x[0]),
                                 "v"(*(const uint64_t*)&df[2 * CG + j].x[0])
                                 : "memory");
                }
            }
            __syncthreads();
            if (warp == 3) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        tq[0 * TS + r * TP + j * 16 + g * 4 + e] = qf[3 * CG + j].x[e];
                        td[0 * TS + r * TP + j * 16 + g * 4 + e] = df[3 * CG + j].x[e];
                    }
                }
            }
            __syncthreads();
            if (warp == 3) {
#    pragma unroll
                for (int j = 0; j < CG; j++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        qf[3 * CG + j].x[e] = tq[0 * TS + (g * 4 + e) * TP + j * 16 + r];
                        df[3 * CG + j].x[e] = td[0 * TS + (g * 4 + e) * TP + j * 16 + r];
                    }
                    asm volatile("" ::"v"(*(const uint64_t*)&qf[3 * CG + j].x[0]),
                                 "v"(*(const uint64_t*)&df[3 * CG + j].x[0])
                                 : "memory");
                }
            }
            __syncthreads();
            // Stats used non-temporal stores; make this CTA's packed workspace
            // visible before the cross-wave dKV reads. No other query is read.
            __threadfence_block();
            __syncthreads();
            if constexpr (GDKV == 11) {
                // qf/df now have the exact native dKV B-fragment orientation.
                const size_t operand_offset = ORDERED ? (size_t)T * topk * H + (((size_t)T * T_kv + 63) & ~size_t(63))
                                                      : (size_t)T * topk * 64 + (size_t)T * T_kv;
                auto* packed_qd             = reinterpret_cast<saf_u4e*>(pdl_ws + operand_offset);
                bool nonfinite              = false;
#    pragma unroll
                for (int hg = 0; hg < 4; hg++) {
#    pragma unroll
                    for (int j = 0; j < CG; j++) {
                        saf_u4e bits;
                        bits[0] = ((uint32_t*)&qf[hg * CG + j].x[0])[0];
                        bits[1] = ((uint32_t*)&qf[hg * CG + j].x[0])[1];
                        bits[2] = ((uint32_t*)&df[hg * CG + j].x[0])[0];
                        bits[3] = ((uint32_t*)&df[hg * CG + j].x[0])[1];
                        if constexpr (ORDERED) {
#    pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                nonfinite |= (bits[i] & 0x7f80u) == 0x7f80u || (bits[i] & 0x7f800000u) == 0x7f800000u;
                            }
                        }
                        __builtin_nontemporal_store(
                            bits, packed_qd + (((size_t)t * ND + warp * CG + j) * 4 + hg) * 64 + lane);
                    }
                }
                if constexpr (ORDERED) {
#    if defined(__gfx938__)
                    constexpr int nonfinite_flag = ND == 32 && FIXED_H == 64 && TOPK == 2048 ? 2 : 1;
#    else
                    constexpr int nonfinite_flag = 1;
#    endif
                    if (__any(nonfinite) && lane == 0) atomicOr(done_count, nonfinite_flag);
                }
            } else {
                constexpr int PLD = 66, PTILE = 16 * PLD;
                hbf16* pd = (hbf16*)smem_raw;
                // Stats and Q/dO transpose have finished: reuse their LDS for indices.
                // 2*16*66 BF16 values + 3072 ints = 16512 B, within the existing
                // 64*68*sizeof(float) allocation. Larger K keeps global index reads.
                const bool cache_dkv_indices = topk <= 3072;
                int* cached_indices          = (int*)(pd + 2 * PTILE);
                if (cache_dkv_indices) {
                    for (int i = threadIdx.x; i < n_valid_t; i += 256) cached_indices[i] = idxs[(size_t)t * topk + i];
                    __syncthreads();
                }
                // With eight column tiles per wave, dKV has the same MMAC work
                // as the existing H128 cached prefetch path. Retain next P/dS in
                // registers while consuming the current LDS tile.
                const int u = threadIdx.x, row = u / 16, head = (u % 16) * 4;
                saf_u4e packed;
                int carried_key =
                    r < n_valid_t ? (cache_dkv_indices ? cached_indices[r] : idxs[(size_t)t * topk + r]) : -1;
                auto prefetch_pd = [&](int next, int next_key) {
                    if (!__builtin_amdgcn_readfirstlane(__any(next_key >= 0 && next_key < T_kv))) return;
                    // A nonempty ballot implies next < n_valid_t <= topk. With a
                    // constant physical K divisible by 16, this whole tile is in
                    // bounds. Logical key/length masks remain in the consumers.
                    if constexpr (TOPK > 0 && TOPK % 16 == 0)
                        packed = saf_nt_load_u4(pdl_ws + ((size_t)t * topk + next + row) * 64 + head);
                    else
                        packed = next + row < topk
                                     ? saf_nt_load_u4(pdl_ws + ((size_t)t * topk + next + row) * 64 + head)
                                     : (saf_u4e){0, 0, 0, 0};
                };
                prefetch_pd(0, carried_key);
#    pragma unroll 1
                for (int kt = 0; kt < n_valid_t; kt += 16) {
                    const int key = carried_key;
                    carried_key   = kt + 16 + r < n_valid_t ? (cache_dkv_indices ? cached_indices[kt + 16 + r]
                                                                                 : idxs[(size_t)t * topk + kt + 16 + r])
                                                            : -1;
                    if (!__builtin_amdgcn_readfirstlane(__any(key >= 0 && key < T_kv))) {
                        prefetch_pd(kt + 16, carried_key);
                        continue;
                    }
                    uint32_t* pp    = (uint32_t*)(pd + row * PLD + head);
                    uint32_t* dd    = (uint32_t*)(pd + PTILE + row * PLD + head);
                    const saf_u4e x = packed;
                    pp[0]           = (x.x & 65535) | (x.y << 16);
                    pp[1]           = (x.z & 65535) | (x.w << 16);
                    dd[0]           = (x.x >> 16) | (x.y & 0xffff0000);
                    dd[1]           = (x.z >> 16) | (x.w & 0xffff0000);
                    __syncthreads();
                    prefetch_pd(kt + 16, carried_key);
                    // Bound GLM atomic return live ranges; retain complete return waits.
                    constexpr int ATOMIC_BATCH = ND == 36 ? 3 : CG;
                    saf_floatx4 atomic_values[ATOMIC_BATCH];
                    constexpr int KEY_PACK = DISPATCH_GUARD == 2 ? 8 : 1;
                    const uint64_t element_offset =
                        KEY_PACK == 8
                            ? (((uint64_t)(uint32_t)key / 8 * ND + warp * CG) * 128 + g * 32 + ((uint32_t)key % 8) * 4)
                            : ((uint64_t)(uint32_t)key * D + warp * (CG * 16) + 4 * g);
                    uint64_t atomic_address    = (uint64_t)dkv_float + element_offset * sizeof(float);
                    const uint64_t atomic_mask = __ballot(key >= 0 && key < T_kv);
                    DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa[4], da[4];
#    pragma unroll
                    for (int hg = 0; hg < 4; hg++) {
                        du_load_matrix_sync(pa[hg], pd + hg * 16, PLD);
                        du_load_matrix_sync(da[hg], pd + PTILE + hg * 16, PLD);
                    }
#    pragma unroll
                    for (int j = 0; j < CG; j++) {
                        DUFragment<accumulator, 16, 16, 16, float> acc;
                        du_fill_fragment(acc, 0.f);
#    pragma unroll
                        for (int hg = 0; hg < 4; hg++) {
                            DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> qb, db;
#    pragma unroll
                            for (int e = 0; e < 4; e++) {
                                qb.x[e] = qf[hg * CG + j].x[e];
                                db.x[e] = df[hg * CG + j].x[e];
                            }
                            du_mma_sync(acc, pa[hg], db, acc);
                            du_mma_sync(acc, da[hg], qb, acc);
                        }
                        atomic_values[j % ATOMIC_BATCH] = {acc.x[0], acc.x[1], acc.x[2], acc.x[3]};
                        // Preserve real atomic return/value registers until completion.
                        // Mask only the atomic, keeping C++ control flow uniform.
                        uint64_t saved_exec;
#    if defined(__gfx92a__)
                        if ((atomic_mask >> (threadIdx.x & 63)) & 1u) {
                            auto* dst = reinterpret_cast<float*>(atomic_address + (j * 64 * KEY_PACK));
#        pragma unroll
                            for (int element = 0; element < 4; ++element)
                                atomic_values[j % ATOMIC_BATCH][element] =
                                    atomicAdd(dst + element, atomic_values[j % ATOMIC_BATCH][element]);
                        }
#    else
                        asm volatile("s_and_saveexec_b64 %1, %3\n\t"
                             "global_atomic_add_f32_x4 %0, %2, %0, off offset:%4 glc\n\t"
                             "s_mov_b64 exec, %1"
                    : "+v"(atomic_values[j%ATOMIC_BATCH]), "=&s"(saved_exec), "+v"(atomic_address)
                    : "s"(atomic_mask), "n"(j*64*KEY_PACK) : "exec", "memory");
#    endif
                        if constexpr (ND == 36) {
                            if ((j + 1) % ATOMIC_BATCH == 0 || j + 1 == CG) {
                                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#    pragma unroll
                                for (int z = 0; z < ATOMIC_BATCH; z++)
                                    asm volatile("" ::"v"(atomic_values[z]), "v"(atomic_address) : "memory");
                            }
                        }
                    }
                    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#    pragma unroll
                    for (int j = 0; j < ATOMIC_BATCH; j++)
                        asm volatile("" ::"v"(atomic_values[j % ATOMIC_BATCH]), "v"(atomic_address) : "memory");
                    __syncthreads();
                }
                __threadfence();
                __syncthreads();
                __shared__ int fused_previous;
                if (threadIdx.x == 0) fused_previous = atomicAdd(done_count, 1);
                __syncthreads();
                if constexpr (DISPATCH_GUARD == 2)
                    saf_multi_cast_keypacked(done_count, dkv_float, dkv, T_kv, D, T, fused_previous);
                else
                    saf_multi_cast_swizzled(done_count, dkv_float, dkv, T_kv, D, T, fused_previous);
            }
        }
    }  // stats phase

    // Separate phase launches are ordered by their HIP stream. Only the
    // one-code-object fallback needs an intra-kernel workspace hand-off.
    if constexpr (PHASE == 0) {
        __threadfence();
        __syncthreads();
    }

    if constexpr (PHASE != 1) {
        // ---- dkv: P/dl tiles for G chunks are staged from this block's own
        // p_ws / dl_ws scratch (written by pass 1 above) into LDS, then the
        // dO/Q B-fragments are register-cached per (d-tile group, head
        // sub-block) and reused across the G chunks (the old layout re-read
        // dO/Q from global once per chunk).  Atomics stay per key-chunk, so
        // nothing else changes; dO/Q global loads drop ~Gx. ----
        if (dkv_role) {
            constexpr int G = GDKV;  // P/dl chunk pairs resident in LDS
            // A 66-element row keeps the cooperative uint32 staging aligned and
            // fits five P/dl chunk pairs in a 21120-byte aliased LDS region.
            constexpr int PLDM    = 66;
            constexpr int PTILE   = 16 * PLDM;  // bf16 per P or dl tile
            const int dkv_hb      = hb;
            const int dkv_hgroups = 4;
            const int dkv_h4      = 32;
            // Partial 64-head slabs may have fewer than four active waves.  Split
            // the D tiles across those waves so every column is covered; using a
            // fixed divisor of four dropped the upper D tiles for H < 49.
            const int dkv_ns = ns;
            const int t0     = (warp * ND) / dkv_ns;
            const int t1     = ((warp + 1) * ND) / dkv_ns;
            // Stage G chunks of P/dl (16 keys x 64 heads, padded ldm) into the
            // pass-1 K region, which is dead after pass 1.  Tiles beyond the
            // chunk count / ck rows are zeroed (their K rows are zeroed too).
            saf_intx4 pdl_desc;
            // Rebase the descriptor per query.  A Pro workspace already exceeds
            // 2 GiB at T=4096 and 4 GiB at T=8192; a whole-workspace voffset
            // would hit the descriptor bound or wrap.  soffset is a byte offset,
            // not the high 32 bits of a 64-bit address.
            const uint64_t pdl_addr = (uint64_t)(pdl_ws + (size_t)t * topk * H);
            pdl_desc[0]             = __builtin_amdgcn_readfirstlane((int)(uint32_t)(pdl_addr & 0xffffffffu));
            pdl_desc[1]             = __builtin_amdgcn_readfirstlane((int)((uint32_t)(pdl_addr >> 32) | 0x40000000u));
            pdl_desc[2]             = __builtin_amdgcn_readfirstlane((int)0x80000000u);
            pdl_desc[3]             = __builtin_amdgcn_readfirstlane((int)0x00020000u);
            for (int ktG = 0; ktG < ntiles; ktG += G) {
                hbf16* pd = k_lds;
                // A full slab has an even, contiguous head range.  Load four
                // packed P/dl words (four heads) with one 16B buffer instruction,
                // unpack them into two P and two dl dwords, and write both LDS
                // planes.  The old scalar path remains for partial slabs.
                const bool full_slab = H >= dkv_hb + 2 * dkv_h4;
                if (full_slab) {
                    const int hp = (dkv_h4 + 1) >> 1;
                    for (int u = threadIdx.x; u < G * 16 * hp; u += THREADS) {
                        const int c    = u / (16 * hp);
                        const int rem  = u - c * (16 * hp);
                        const int key  = rem / hp;
                        const int slot = (rem - key * hp) << 1;
                        const int kk   = ktG + c;
                        uint32_t* dstp = (uint32_t*)(pd + c * (2 * PTILE) + key * PLDM + slot * 2);
                        uint32_t* dstd = (uint32_t*)(pd + c * (2 * PTILE) + PTILE + key * PLDM + slot * 2);
                        if (kk < ntiles && key < ck_for(kk)) {
                            const uint64_t boff = (((size_t)kk * CH + key) * H + dkv_hb + slot * 2) * sizeof(uint32_t);
                            const int voff      = (int)(uint32_t)boff;
                            const saf_intx4 x   = saf_raw_buffer_load_i32x4(pdl_desc, voff, 0, 3);
                            const uint32_t p0   = (uint32_t)x[0];
                            const uint32_t p1   = (uint32_t)x[1];
                            const uint32_t p2   = (uint32_t)x[2];
                            const uint32_t p3   = (uint32_t)x[3];
                            dstp[0]             = (p0 & 0xffffu) | ((p1 & 0xffffu) << 16);
                            dstd[0]             = (p0 >> 16) | ((p1 >> 16) << 16);
                            if (slot + 1 < dkv_h4) {
                                dstp[1] = (p2 & 0xffffu) | ((p3 & 0xffffu) << 16);
                                dstd[1] = (p2 >> 16) | ((p3 >> 16) << 16);
                            }
                        } else {
                            dstp[0] = dstd[0] = 0;
                            if (slot + 1 < dkv_h4) dstp[1] = dstd[1] = 0;
                        }
                    }
                } else {
                    // 4B staging stores cover 2 bf16 heads each; the tile keeps
                    // 64 heads per key (local slab head = hb + head4*2).
                    for (int u = threadIdx.x; u < G * 2 * 16 * dkv_h4; u += THREADS) {
                        const int c   = u / (2 * 16 * dkv_h4);
                        const int rem = u - c * (2 * 16 * dkv_h4);
                        const int arr = rem / (16 * dkv_h4);
                        const int key = (rem % (16 * dkv_h4)) / dkv_h4;
                        const int h4  = rem % dkv_h4;
                        const int kk  = ktG + c;
                        uint32_t* dst = (uint32_t*)(pd + c * (2 * PTILE) + arr * PTILE + key * PLDM + h4 * 2);
                        if (kk < ntiles && key < ck_for(kk)) {
                            const int hs        = dkv_hb + h4 * 2;
                            const uint32_t* src = pdl_ws + ((size_t)t * topk + kk * CH + key) * H + hs;
                            if (hs + 1 < H) {
                                const uint64_t x     = saf_nt_load_u64((const void*)src);
                                const uint32_t ppack = (x & 0xFFFFu) | (((x >> 32) & 0xFFFFu) << 16);
                                const uint32_t dpack = ((x >> 16) & 0xFFFFu) | (((x >> 48) & 0xFFFFu) << 16);
                                *dst                 = (arr == 0) ? ppack : dpack;
                            } else if (hs < H) {
                                const uint32_t x = saf_nt_load_u32((const void*)src);
                                *dst             = (arr == 0) ? (x & 0xFFFFu) : (x >> 16);
                            } else {
                                *dst = 0;
                            }
                        } else {
                            *dst = 0;
                        }
                    }
                }
                __syncthreads();  // P/dl tiles visible to all warps
                if (warp < ns) {
                    for (int tg = t0; tg < t1; tg += 4) {
                        const int t_hi = (tg + 4 < t1) ? tg + 4 : t1;
                        DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> bb[8][4], qb[8][4];
#    pragma unroll
                        for (int s = 0; s < dkv_hgroups; s++) {
                            const int h0s = dkv_hb + s * 16;
                            if (h0s >= H) break;
#    pragma unroll
                            for (int j = 0; j < 4; j++) {
                                const int tt = tg + j;
                                if (tt >= t_hi) break;
                                const hbf16* bp  = drow + (size_t)h0s * value_stride + (tt * 16 + r);
                                const hbf16* qp2 = qrow + (size_t)h0s * D + (tt * 16 + r);
                                const int fr     = h0s + (g << 2);
                                bb[s][j].x[0]    = (fr < H) ? bp[(size_t)(g << 2) * D] : hbf16(0);
                                bb[s][j].x[1]    = (fr + 1 < H) ? bp[((size_t)(g << 2) + 1) * D] : hbf16(0);
                                bb[s][j].x[2]    = (fr + 2 < H) ? bp[((size_t)(g << 2) + 2) * D] : hbf16(0);
                                bb[s][j].x[3]    = (fr + 3 < H) ? bp[((size_t)(g << 2) + 3) * D] : hbf16(0);
                                qb[s][j].x[0]    = (fr < H) ? qp2[(size_t)(g << 2) * D] : hbf16(0);
                                qb[s][j].x[1]    = (fr + 1 < H) ? qp2[((size_t)(g << 2) + 1) * D] : hbf16(0);
                                qb[s][j].x[2]    = (fr + 2 < H) ? qp2[((size_t)(g << 2) + 2) * D] : hbf16(0);
                                qb[s][j].x[3]    = (fr + 3 < H) ? qp2[((size_t)(g << 2) + 3) * D] : hbf16(0);
                            }
                        }
#    pragma unroll
                        for (int c = 0; c < G; c++) {
                            const int kt = ktG + c;
                            if (kt >= ntiles) break;
                            const int ck = ck_for(kt);
                            DUFragment<accumulator, 16, 16, 16, float> kacc[4];
#    pragma unroll
                            for (int j = 0; j < 4; j++) du_fill_fragment(kacc[j], 0.0f);
#    pragma unroll
                            for (int s = 0; s < dkv_hgroups; s++) {
                                const int h0s = dkv_hb + s * 16;
                                if (h0s >= H) break;
                                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa, da;
                                du_load_matrix_sync(pa, pd + c * (2 * PTILE) + s * 16, PLDM);
                                du_load_matrix_sync(da, pd + c * (2 * PTILE) + PTILE + s * 16, PLDM);
#    pragma unroll
                                for (int j = 0; j < 4; j++) {
                                    if (tg + j < t_hi) {
                                        du_mma_sync(kacc[j], pa, bb[s][j], kacc[j]);
                                        du_mma_sync(kacc[j], da, qb[s][j], kacc[j]);
                                    }
                                }
                            }
                            const int kidx = (r < ck) ? load_index(kt * CH + r) : -1;
                            if (r < ck && kidx >= 0 && kidx < T_kv) {
#    pragma unroll
                                for (int j = 0; j < 4; j++) {
                                    if (tg + j < t_hi) {
                                        float* pk = dkv_float + (size_t)kidx * D + (tg + j) * 16;
                                        // MMAC lanes g=0..3 own columns
                                        // {g,g+4,g+8,g+12}.  The fused2 private
                                        // workspace stores exactly this interleaved
                                        // order, so one native x4 atomic can commit
                                        // the fragment without a lane permutation;
                                        // the final cast restores contiguous D.
                                        saf_atomic_add_mmac_row_swizzled(
                                            pk, g, kacc[j].x[0], kacc[j].x[1], kacc[j].x[2], kacc[j].x[3]);
                                    }
                                }
                            }
                        }
                    }
                }
                __syncthreads();  // P/dl tiles consumed; next group may overwrite
            }
        }  // dkv_role
        // ---- Pass 2: dq, D-sliced (ND/NDS slice passes over the chunk loop) ----
        constexpr int NSL = (ND + NDS - 1) / NDS;
        if (dq_role) {
            // Relocate the descriptor for every query using a 64-bit base. Only
            // the bounded offset within that query uses buffer addressing; the
            // full workspace can cross 2/4 GiB. Keep flat loads for a single
            // query whose workspace itself exceeds the descriptor's range.
            // DQ_BUFFER is selected by the HIP launcher, so the common loop
            // carries neither a range branch nor a live fallback address.
            const uint32_t* dq_pdl_query = pdl_ws + (size_t)t * topk * H;
            const uint64_t dq_pdl_addr   = (uint64_t)dq_pdl_query;
            const saf_intx4 dq_pdl_desc  = {(int)(uint32_t)dq_pdl_addr,
                                            (int)((dq_pdl_addr >> 32) | (DQ_INDEX_AHEAD ? 0u : 0x40000000u)),
                                           DQ_ODD_ROW_BOUNDS ? TOPK * FIXED_H * 4 : (int)0x80000000u,
                                            0x00020000};
            // Split-role blocks execute exactly one slice.  The legacy block
            // executes all slices serially, preserving the old A/B path.
            const int sl_begin = SPLIT_ROLES ? (role - 1) : 0;
            const int sl_end   = SPLIT_ROLES ? role : NSL;
#    pragma unroll 1
            for (int sl = sl_begin; sl < sl_end; sl++) {
                const int D0 = sl * SLICE;
                if constexpr (DQ_INDEX_AHEAD) dq_future_ready = false;
                DUFragment<accumulator, 16, 16, 16, float> dqacc[NDS];
#    pragma unroll
                for (int d16 = 0; d16 < NDS; d16++) du_fill_fragment(dqacc[d16], 0.0f);

                {
                    uint64_t pref[PREF2];
                    int cnt = prefetch_keys(0, ck_for(0), SLICE / 8, KLD2, D0, pref);
                    commit_keys(ck_for(0), SLICE / 8, KLD2, 16, k2_lds, pref, cnt);
                }
                __syncthreads();
#    pragma unroll 1
                for (int kt = 0; kt < ntiles; kt++) {
                    uint64_t pref[PREF2];
                    int cnt       = 0;
                    const int nkt = kt + 1;
                    if constexpr (DQ_INDEX_AHEAD) {
                        const int next_ck = ck_for(nkt);
#    pragma unroll
                        for (int j = 0; j < (16 * (SLICE / 8) + THREADS - 1) / THREADS; j++) {
                            const int n = (threadIdx.x + j * THREADS) / (SLICE / 8);
                            if constexpr ((TOPK > 0 && TOPK <= 1152) || DQ_ODD_ROW_BOUNDS) {
                                // Constant physical row bound makes out-of-range
                                // future entries return zero without an EXEC branch.
                                dq_future_index[j] = saf_raw_buffer_load_i32(dq_index_desc, (nkt * CH + n) * 4, 0, 0);
                            } else
                                dq_future_index[j] = n < next_ck ? load_index(nkt * CH + n) : 0;
                        }
                        dq_future_ready = true;
                    }
                    if constexpr (!DQ_KBUFFER) {
                        if (nkt < ntiles) cnt = prefetch_keys(nkt, ck_for(nkt), SLICE / 8, KLD2, D0, pref);
                    }
                    const int ck = ck_for(kt);

                    // dl for this chunk from the block's own scratch; phantom
                    // heads read 0 (their dl slots were never written).  For
                    // CH < 16 chunks the tile rows beyond ck are zeroed (their
                    // K rows are zeroed too, so they cannot leak into dq).
                    if constexpr (PHASE != 4) {
                        const int koff = kt * CH;
                        const int c0 = koff + g, c1 = c0 + 4, c2 = c0 + 8, c3 = c0 + 12;
                        const uint32_t* pdlrow = pdl_ws + ((size_t)t * topk + koff) * H + h;
                        const float dl0        = (lane_ok && c0 < topk)
                                                     ? __bfloat162float((bf16)(saf_nt_load_u32(pdlrow + (size_t)g * H) >> 16))
                                                     : 0.0f;
                        const float dl1 =
                            (lane_ok && c1 < topk)
                                ? __bfloat162float((bf16)(saf_nt_load_u32(pdlrow + (size_t)(g + 4) * H) >> 16))
                                : 0.0f;
                        const float dl2 =
                            (lane_ok && c2 < topk)
                                ? __bfloat162float((bf16)(saf_nt_load_u32(pdlrow + (size_t)(g + 8) * H) >> 16))
                                : 0.0f;
                        const float dl3 =
                            (lane_ok && c3 < topk)
                                ? __bfloat162float((bf16)(saf_nt_load_u32(pdlrow + (size_t)(g + 12) * H) >> 16))
                                : 0.0f;
                        hbf16* dw                     = pt2_lds + 4 * 256 + warp * 256;
                        dw[(size_t)(g + 0) * 16 + r]  = __float2bfloat16(dl0);
                        dw[(size_t)(g + 4) * 16 + r]  = __float2bfloat16(dl1);
                        dw[(size_t)(g + 8) * 16 + r]  = __float2bfloat16(dl2);
                        dw[(size_t)(g + 12) * 16 + r] = __float2bfloat16(dl3);
                    }
                    // Each wave writes and consumes only its own 16x16 dl tile
                    // (pt2_lds + 4*256 + warp*256).  A block-wide barrier here
                    // serialized otherwise independent waves and showed up as a
                    // large SQ_WAIT_INST_LDS component in phase 2.  The compiler
                    // emits the required same-wave LDS dependency wait between
                    // these stores and du_load_matrix_sync; the block barrier
                    // below remains for the cooperatively staged K slice.

                    const int ti       = kt * CH + r;
                    const int tile_key = all_keys_valid ? 0 : (ti < n_valid_t ? load_index(ti) : -1);
#    if defined(__gfx938__)
                    constexpr bool BatchTpSignal =
                        PHASE == 4 && NDS == 16 && GDKV == 5 && SPLIT_ROLES && DQ_WAVES == 4 && DQ_BUFFER &&
                        DQ_KBUFFER && !FUSE_DKV && DISPATCH_GUARD == 0 && !NativePd &&
                        ((ND == 36 && TOPK == 2048 && (FIXED_H == 32 || (FIXED_H == 16 && __clang_major__ >= 22))) ||
                         (ND == 32 && TOPK == 2051 && (FIXED_H == 16 || FIXED_H == 32)));
#    else
                    constexpr bool BatchTpSignal = false;
#    endif
#    if defined(__gfx938__) || (defined(__gfx936__) && __clang_major__ >= 22)
                    constexpr bool BatchRopeSignal = PHASE == 4 && ND == 36 && NDS == 16 && TOPK == 2048 && GDKV == 5 &&
                                                     SPLIT_ROLES && DQ_WAVES == 4 && DQ_BUFFER && DQ_KBUFFER &&
                                                     (FIXED_H == 16 || FIXED_H == 32) && !FUSE_DKV &&
                                                     DISPATCH_GUARD == 6 && !ORDERED && !NativePd;
#    else
                    constexpr bool BatchRopeSignal = false;
#    endif
#    if defined(__gfx936__) && __clang_major__ >= 22
                    constexpr bool batch_glm_dq_signal = BatchGlmDqSignal;
#    else
                    constexpr bool batch_glm_dq_signal = false;
#    endif
                    static_assert(!BatchGlmDqSignal ||
                                  (ND == 36 && NDS_TEMPLATE == 8 && PHASE == 4 && TOPK == 2048 && GDKV == 7 &&
                                   FIXED_H == 64 && DISPATCH_GUARD == 5 && DQ_BUFFER && DQ_KBUFFER));
                    constexpr bool DQ_VALID_FAST =
                        BatchTpSignal || BatchRopeSignal ||
                        (PHASE == 4 && ND == 32 && TOPK == 1152 && NDS == 16 && DQ_WAVES == 4 && DQ_KBUFFER) ||
                        (PHASE == 4 && ND == 36 && (TOPK == 2048 || TOPK == 2051) && FIXED_H == 64 && NDS == 8 &&
                         DQ_WAVES == 4 && DQ_KBUFFER) ||
                        (DQ_PAIR_PADDING && ND == 36);
                    // The CTA-wide prologue already proved every logical key is
                    // valid. Partial final tiles still keep per-key load guards.
                    const bool active =
                        DQ_VALID_FAST && all_keys_valid
                            ? true
                            : (CACHE_TILE_MASK ? tile_masks[kt] != 0
                                               : all_keys_valid || __builtin_amdgcn_readfirstlane(
                                                                       __any(tile_key >= 0 && tile_key < T_kv)));

                    if (active && hq < H) {
                        DUFragment<matrix_a, 16, 16, 16, hbf16, col_major> dlf;
                        if constexpr (PHASE == 4) {
// DTK du_mma.hpp A/col-major fragment mapping:
// head=lane%16, key=4*(lane/16)+e. The workspace
// already has this logical layout. Load the BF16
// bits directly, without a round-trip through LDS.
#    if defined(__gfx938__) || (defined(__gfx936__) && __clang_major__ >= 22)
                            constexpr bool BatchCsaSignal =
                                __clang_major__ >= 22 && ND == 32 && NDS == 16 && TOPK == 640 && GDKV == 5 &&
                                SPLIT_ROLES && DQ_WAVES == 4 && DQ_BUFFER && DQ_KBUFFER && FIXED_H == 0 && !FUSE_DKV &&
                                DISPATCH_GUARD == 0 && !ORDERED && !NativePd && !CoherentK && !Csa2NativeStores;
                            if constexpr (BatchCsaSignal) {
                                uint32_t packed[4];
#        pragma unroll
                                for (int e = 0; e < 4; ++e) {
                                    const int key = kt * CH + 4 * g + e;
                                    const unsigned offset =
                                        lane_ok && key < topk ? (unsigned(key) * H + h) * 4u : 0x80000000u;
                                    packed[e] = saf_raw_buffer_load_i32(dq_pdl_desc, offset, 0, 3);
                                }
                                asm volatile("" ::"v"(packed[0]), "v"(packed[1]), "v"(packed[2]), "v"(packed[3])
                                             : "memory");
#        pragma unroll
                                for (int e = 0; e < 4; ++e) *(uint16_t*)&dlf.x[e] = uint16_t(packed[e] >> 16);
                            } else
#    endif
#    if defined(__gfx938__) || defined(__gfx936__)
                                if constexpr (BatchTpSignal || BatchRopeSignal || batch_glm_dq_signal ||
                                              (__clang_major__ >= 22 && wide_dq && TOPK == 2048 && !NativePd)) {
                                // Each active wave owns a full head slab.
                                // The query descriptor zero-fills the K2051 tail.
                                const unsigned base = ((kt * CH + 4 * g) * FIXED_H + h) * 4u;
                                uint32_t packed[4];
#        pragma unroll
                                for (int e = 0; e < 4; ++e)
                                    packed[e] = saf_raw_buffer_load_i32(
                                        dq_pdl_desc,
                                        base + e * FIXED_H * 4u,
                                        0,
                                        ND == 32 && TOPK == 2051 && FIXED_H == 16 && !ORDERED ? 3 : 0);
                                if constexpr (BatchRopeSignal || batch_glm_dq_signal) {
                                    // Keep the four dS accesses independent until unpacking.
                                    asm volatile("" ::"v"(packed[0]), "v"(packed[1]), "v"(packed[2]), "v"(packed[3])
                                                 : "memory");
                                }
#        pragma unroll
                                for (int e = 0; e < 4; ++e) *(uint16_t*)&dlf.x[e] = uint16_t(packed[e] >> 16);
                            } else
#    endif
                            {
#    pragma unroll
                                for (int e = 0; e < 4; ++e) {
                                    const int key = kt * CH + 4 * g + e;
                                    // Normal-cache reads retain this query's P/dS for its
                                    // other dQ slice. Producer/consumer kernel ordering is unchanged.
                                    const unsigned offset = ((unsigned)key * H + h) * 4u;
                                    const uint32_t packed =
                                        (lane_ok && ((DQ_ODD_ROW_BOUNDS && DQ_BUFFER) || key < topk))
                                            ? (DQ_BUFFER ? (uint32_t)saf_raw_buffer_load_i32(
                                                               dq_pdl_desc,
                                                               offset,
                                                               0,
                                                               ((ND == 32 && (TOPK == 1024 || TOPK == 1152 ||
                                                                              TOPK == 2048 || TOPK == 2051)) ||
                                                                (ND == 36 && (TOPK == 2048 || TOPK == 2051)))
                                                                   ? 0
                                                                   : 3)
                                                         : saf_nt_load_u32(dq_pdl_query + (size_t)key * H + h))
                                            : 0;
                                    // Let LLVM schedule all four loads and insert
                                    // their dependency waits before unpacking dS.
                                    if constexpr (NativePd) {
                                        const unsigned ds_byte = ((unsigned)key * H + (h & ~3) + 2) * 4u + (h & 3) * 2u;
                                        *(uint16_t*)&dlf.x[e]  = saf_raw_buffer_load_u16(dq_pdl_desc, ds_byte, 0, 0);
                                    } else {
                                        *(uint16_t*)&dlf.x[e] = (uint16_t)(packed >> 16);
                                    }
                                }
                            }
                        } else {
                            du_load_matrix_sync(dlf, pt2_lds + 4 * 256 + warp * 256, 16);
                        }
                        if constexpr (DQ_KBUFFER) { cnt = prefetch_keys(nkt, ck_for(nkt), SLICE / 8, KLD2, D0, pref); }
                        if constexpr (PHASE == 4) {
                            // Each matrix read returns even/odd column fragments for
                            // a 16-key x 32-column tile. Issue four independent reads
                            // before waiting, then consume the packed BF16 operands.
                            // Both gfx936/gfx938 emit this source-backed DS opcode.
                            typedef unsigned int mat4 __attribute__((ext_vector_type(4)));
#    pragma unroll
                            for (int d16 = 0; d16 < NDS; d16 += 2 * DQ_READ_GROUP) {
                                // D576's final 256-column slab contains only 64
                                // real columns. Keep the existing grid/pipeline,
                                // but omit LDS reads and MMACs for its zero tail.
                                if constexpr (ND % NDS != 0) {
                                    if (D0 + d16 * 16 >= D) break;
                                }
                                mat4 packed[DQ_READ_GROUP];
#    pragma unroll
                                for (int z = 0; z < DQ_READ_GROUP; z++) {
                                    if constexpr (ND % NDS != 0 && !FUSED_TAIL && !SmallRopeDq) {
                                        if (D0 + (d16 + 2 * z) * 16 >= D) break;
                                    }
                                    const unsigned addr =
                                        (unsigned)(size_t)(k2_lds + (d16 / 2 + z) * 512 +
                                                           (DQ_PAIR_PADDING && !SlimDq ? ((d16 / 2 + z + 1) / 2) * 32
                                                                                       : 0) +
                                                           ((lane / 4) ^ (SlimDq ? (d16 / 2 + z) & 1 : 0)) * 32 +
                                                           (lane % 4) * 8);
                                    asm volatile("ds_read_m32x16_b16_alt %0, %1"
                                                 : "=v"(packed[z])
                                                 : "v"(addr)
                                                 : "memory");
                                }
                                // Drain one fragment at a time instead of waiting
                                // for the whole group. the dependency counter releases the
                                // z-th read (0 = oldest) as soon as it lands, so the
                                // MMAC pair for z runs while reads z+1..3 are still
                                // in flight. Reads, MMAC count, order and operands
                                // are unchanged; only the wait granularity is finer.
                                // The short D576 tail keeps the original full drain.
                                constexpr bool overlap_rope = ND == 36 && NDS == 16 &&
                                                              (DISPATCH_GUARD == 16 || wide_dq || SmallRopeDq) &&
                                                              !FUSED_TAIL;
                                // Guarded H32 groups contain two matrix reads, including the
                                // final 64 RoPE columns. Bind the wait to the values
                                // consumed by the MMACs.
#    if defined(__gfx938__)
                                constexpr bool bound_rope_wait = overlap_rope;
#    else
                                constexpr bool bound_rope_wait = false;
#    endif
                                const bool full_slice = bound_rope_wait || D0 + SLICE <= D;
                                if constexpr (glm_short_dq) {
                                    static_assert(DQ_READ_GROUP == 2 && ND % NDS == 0);
                                    asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(packed[0]), "+v"(packed[1])::"memory");
                                } else if constexpr (TOPK == 640) {
                                    static_assert(DQ_READ_GROUP == 4 && ND % NDS == 0);
                                    // Bind the full LDS drain to all matrix-read results.
                                    asm volatile(
                                        "s_waitcnt lgkmcnt(0)"
                                        : "+v"(packed[0]), "+v"(packed[1]), "+v"(packed[2]), "+v"(packed[3])::"memory");
                                } else if constexpr (ND % NDS != 0 && !FUSED_TAIL) {
                                    if (!overlap_rope || !full_slice) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                                }
#    pragma unroll
                                for (int z = 0; z < DQ_READ_GROUP; z++) {
                                    if constexpr (ND % NDS != 0 && !FUSED_TAIL) {
                                        if (!SmallRopeDq && D0 + (d16 + 2 * z) * 16 >= D) break;
                                        if constexpr (overlap_rope) {
                                            if (full_slice)
                                                asm volatile("s_waitcnt lgkmcnt(%1)"
                                                             : "+v"(packed[z])
                                                             : "n"(DQ_READ_GROUP - 1 - z)
                                                             : "memory");
                                        }
                                    } else if constexpr (TOPK != 640 && !glm_short_dq) {
                                        asm volatile("s_waitcnt lgkmcnt(%1)"
                                                     : "+v"(packed[z])
                                                     : "n"(DQ_READ_GROUP - 1 - z)
                                                     : "memory");
                                    }
                                    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
                                    ((uint32_t*)&b0.x[0])[0] = packed[z][0];
                                    ((uint32_t*)&b0.x[0])[1] = packed[z][1];
                                    ((uint32_t*)&b1.x[0])[0] = packed[z][2];
                                    ((uint32_t*)&b1.x[0])[1] = packed[z][3];
#    if defined(__gfx938__)
                                    if constexpr (DQ_NATIVE_LIT) {
                                        saf_mmac_bf16_lit(dqacc[d16 + 2 * z], dlf, b0, dqacc[d16 + 2 * z]);
                                        saf_mmac_bf16_lit(dqacc[d16 + 2 * z + 1], dlf, b1, dqacc[d16 + 2 * z + 1]);
                                    } else
#    endif
                                    {
                                        du_mma_sync(dqacc[d16 + 2 * z], dlf, b0, dqacc[d16 + 2 * z]);
                                        du_mma_sync(dqacc[d16 + 2 * z + 1], dlf, b1, dqacc[d16 + 2 * z + 1]);
                                    }
                                }
                            }
                        } else {
#    pragma unroll
                            for (int d16 = 0; d16 + 1 < NDS; d16 += 2) {
                                DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
                                du_load_matrix_sync(b0, k2_lds + (size_t)d16 * 16, KLD2);
                                du_load_matrix_sync(b1, k2_lds + (size_t)(d16 + 1) * 16, KLD2);
                                du_mma_sync(dqacc[d16], dlf, b0, dqacc[d16]);
                                du_mma_sync(dqacc[d16 + 1], dlf, b1, dqacc[d16 + 1]);
                            }
                        }
                        if constexpr ((NDS & 1) != 0) {
                            DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b;
                            du_load_matrix_sync(b, k2_lds + (size_t)(NDS - 1) * 16, KLD2);
                            du_mma_sync(dqacc[NDS - 1], dlf, b, dqacc[NDS - 1]);
                        }
                    }
                    if constexpr (DQ_KBUFFER) {
                        if (!(active && hq < H)) cnt = prefetch_keys(nkt, ck_for(nkt), SLICE / 8, KLD2, D0, pref);
                    }
                    __syncthreads();
                    if (nkt < ntiles) commit_keys(ck_for(nkt), SLICE / 8, KLD2, 16, k2_lds, pref, cnt);
                    __syncthreads();
                }

                // dq epilogue: this block's head slab, slice columns only.
                if (lane_ok) {
                    bf16* dqbase = dq + ((size_t)t * head_stride + h) * D + D0;
                    if constexpr (PHASE == 4) {
#    pragma unroll
                        for (int d16 = 0; d16 < NDS; d16 += 2) {
                            const int dcol = (d16 / 2) * 32 + g * 8;
                            if constexpr (ND % NDS != 0) {
                                if (D0 + dcol >= D) continue;
                            }
                            // Transpose already-rounded pairs within each head,
                            // preserving NaN canonicalization and every output bit.
                            uint32_t v[4], x[4], y[4];
#    pragma unroll
                            for (int z = 0; z < 4; ++z) {
                                const float a = dqacc[d16].x[z], b = dqacc[d16 + 1].x[z];
                                const uint32_t lo = (a != a) ? (uint16_t)0x7FC0 : hip_dsa_numeric::bf16_rne(a);
                                const uint32_t hi = (b != b) ? (uint16_t)0x7FC0 : hip_dsa_numeric::bf16_rne(b);
                                v[z]              = lo | (hi << 16);
                            }
#    if defined(__gfx938__)
                            if constexpr (DQ_NATIVE_LIT) {
#        pragma unroll
                                for (int z = 0; z < 4; ++z) y[z] = v[z];
                            } else
#    endif
                            {
#    pragma unroll
                                for (int z = 0; z < 4; z++) {
                                    uint32_t peer = __shfl_xor(v[z ^ 1], 16);
                                    x[z]          = ((g ^ z) & 1) ? peer : v[z];
                                }
#    pragma unroll
                                for (int z = 0; z < 4; z++) {
                                    uint32_t peer = __shfl_xor(x[z ^ 2], 32);
                                    y[z]          = ((g ^ z) & 2) ? peer : x[z];
                                }
                            }
                            __builtin_nontemporal_store((saf_u4e){y[0], y[1], y[2], y[3]}, (saf_u4e*)(dqbase + dcol));
                        }
                    } else {
#    pragma unroll
                        for (int d16 = 0; d16 < NDS; d16++) {
                            // DS-read ALT interleaves the even/odd output columns.
                            const int dcol = PHASE == 4 ? (d16 / 2) * 32 + (d16 % 2) + g * 2 : d16 * 16 + g;
                            if constexpr (ND % NDS != 0) {
                                if (D0 + dcol >= D) continue;
                            }
                            const float q0   = dqacc[d16].x[0];
                            const float q1   = dqacc[d16].x[1];
                            const float q2   = dqacc[d16].x[2];
                            const float q3   = dqacc[d16].x[3];
                            dqbase[dcol + 0] = (q0 != q0) ? (uint16_t)0x7FC0 : hip_dsa_numeric::bf16_rne(q0);
                            dqbase[dcol + (PHASE == 4 ? 8 : 4)] =
                                (q1 != q1) ? (uint16_t)0x7FC0 : hip_dsa_numeric::bf16_rne(q1);
                            dqbase[dcol + (PHASE == 4 ? 16 : 8)] =
                                (q2 != q2) ? (uint16_t)0x7FC0 : hip_dsa_numeric::bf16_rne(q2);
                            dqbase[dcol + (PHASE == 4 ? 24 : 12)] =
                                (q3 != q3) ? (uint16_t)0x7FC0 : hip_dsa_numeric::bf16_rne(q3);
                        }
                    }
                }
            }
        }  // dq_role
        // The last gradient block casts dkv_float after every block has
        // committed its dkv/dsink atomics.
        if (dkv_role) {
            __threadfence();
            __syncthreads();
            __shared__ int fused_last;
            if (threadIdx.x == 0) fused_last = atomicAdd(done_count, 1);
            __syncthreads();
            // Split-role dQ blocks do not participate in done_count; the dKV
            // role count remains grid.x * grid.y.
            const int dkv_blocks = (int)(gridDim.x * gridDim.y);
            saf_multi_cast_swizzled(done_count, dkv_float, dkv, T_kv, D, dkv_blocks, fused_last);
        }
    }  // PHASE != 1
}

// Short-row full backward fusion. Packed BF16 P/dS stay in per-lane VGPRs.
// Stats, dKV, dQ, and the final dKV cast share one compute launch.

__device__ __forceinline__ static unsigned saf_lds_load_u32(const void* p) { return *(const unsigned*)p; }
__device__ __forceinline__ static unsigned long long saf_lds_load_u64(const void* p) {
    return *(const unsigned long long*)p;
}

template<int ND, int NDS, int TOPK = 0, int PHASE = 0, int GDKV = 5, bool SPLIT_ROLES = false, int DQ_WAVES = 4,
         bool DQ_BUFFER = false, bool DQ_KBUFFER = false, int FIXED_H = 0, bool FUSE_DKV = false,
         int DISPATCH_GUARD = 0, bool ORDERED = false>
__global__ static void __launch_bounds__((PHASE == 4 ? DQ_WAVES * 64 : SAF_THREADS), 1)
    sparse_attn_bwd_full_regs_kernel(
        const bf16* __restrict__ q,           // (T, H, D)
        const bf16* __restrict__ kv,          // (T_kv, D)
        const bf16* __restrict__ out,         // (T, H, D) fwd output (bf16)
        const bf16* __restrict__ dout,        // (T, H, D)
        const float* __restrict__ lse,        // (T, H) KV-only logsumexp (fwd)
        const float* __restrict__ attn_sink,  // (H,)
        const int* __restrict__ idxs,         // (T, topk)
        const int* __restrict__ topk_length,
        float* __restrict__ dkv_float,         // (T_kv, D) f32; fused2 uses tile-swizzled private layout
        float* __restrict__ dsink,             // (H,) f32 (zeroed by caller)
        uint32_t* __restrict__ unused_pdl_ws,  // (T, topk, H) packed: low=P, high=dl bf16
        bf16* __restrict__ dq,                 // (T, H, D)
        bf16* __restrict__ dkv,                // (T_kv, D) bf16 output
        int* __restrict__ done_count,          // zeroed by caller; last-block cast
        int T, int H, int D_rt, int T_kv, int topk_rt, float softmax_scale, const int* dispatch_guard = nullptr,
        uint4* ordered_operands = nullptr) {
    // Internal stats specialization: expose the actual head stride to the
    // compiler while retaining head/key guards and the arithmetic order.
    if constexpr (DISPATCH_GUARD != 0) {
        const bool fuse = (dispatch_guard[0] & 1) == 0 && (int64_t)dispatch_guard[1] * 4 >= (int64_t)T * topk_rt;
        if (fuse != (DISPATCH_GUARD > 0)) return;
        if constexpr (DISPATCH_GUARD > 0) {
            // Both kernels execute the same query/key arithmetic; the GPU
            // selects one private FP32 accumulator layout for the whole call.
            const bool packed = (dispatch_guard[0] & 2) == 0 && T_kv % 8 == 0;
            if (packed != (DISPATCH_GUARD == 2)) return;
        }
    }
    if constexpr (FIXED_H > 0) H = FIXED_H;

    // dQ shares one K tile across all 128 heads when launched with eight waves.
    // Other phases retain their four-wave ownership and resource budgets.
    constexpr int THREADS = PHASE == 4 ? DQ_WAVES * 64 : SAF_THREADS;
    constexpr int D       = ND * 16;
    constexpr int SLICE   = NDS * 16;
    static_assert(PHASE != 4 || (NDS % 8 == 0 && (16 * (SLICE / 8)) % THREADS == 0),
                  "dQ matrix reads require complete staging and eight-column-tile groups");
    const int topk = (TOPK > 0) ? TOPK : topk_rt;
    (void)D_rt;
    // Consecutive H128 stats CTAs share the same sparse K rows. Pair the
    // two head slabs in launch order for prompt L2 reuse, retaining the
    // four-wave resource budget of each CTA.
    const bool pair_heads = PHASE == 1 && ND == 32 && H == 128;
    const int linear      = blockIdx.y * gridDim.x + blockIdx.x;
    // Keep this query's column slices adjacent in the launch grid.
    // Each output still has one owner and preserves its original key/MMAC order.
    // Long D512/D576 traversals reuse P/dS across these column slices.
    constexpr int DQ_ORDER_GROUP = 1;
    constexpr int DQ_NSLICES     = (ND + NDS - 1) / NDS;
    // Pairing the two column-slice roles of one query in launch order lets the
    // second role read the same P/dS from L2.  That reuse does not depend on
    // the row length: the short CSA rows (topk 128/160) pay for the same
    // 2x P/dS read, so keep the pairing for them too.
    const bool dq_order =
        PHASE == 4 && (ND == 32 || ND == 36) && (H == 64 || H == 128) && topk >= 128 && T % DQ_ORDER_GROUP == 0;
    const int dq_linear = (int)blockIdx.z * gridDim.x + (int)blockIdx.x;
    const int dq_group  = dq_linear / (DQ_ORDER_GROUP * DQ_NSLICES);
    const int dq_within = dq_linear % (DQ_ORDER_GROUP * DQ_NSLICES);
    const int t         = dq_order ? dq_group * DQ_ORDER_GROUP + dq_within % DQ_ORDER_GROUP
                                   : (pair_heads ? (linear >> 1) : (int)blockIdx.x);
    const int hb        = (pair_heads ? (linear & 1) : (int)blockIdx.y) * (PHASE == 4 ? DQ_WAVES * 16 : SAF_HBLK);
    if (hb >= H) return;
    const int lane = threadIdx.x & 63;
    // Wave ownership is scalar; avoid keeping duplicate address state in VGPRs.
    const int warp = ((ND == 32 || ND == 36) && (PHASE == 1 || PHASE == 4))
                         ? __builtin_amdgcn_readfirstlane(threadIdx.x >> 6)
                         : threadIdx.x >> 6;
    const int r0   = warp * 16;
    const int r    = lane & 15;
    const int g    = lane >> 4;
    // In the split phase-2 schedule z=0 owns dKV atomics and z=1..NSL
    // each owns one dQ slice.  The phase-1 and legacy phase-2 launches use
    // z=0 for the single combined role.
    // PHASE=4 is the dQ-only consumer used alongside cached dKV.
    const int role =
        dq_order ? dq_within / DQ_ORDER_GROUP + 1 : (SPLIT_ROLES ? (int)blockIdx.z + (PHASE == 4 ? 1 : 0) : 0);
    // Make the dQ-only role a compile-time fact: z + 1 alone does not
    // let the compiler eliminate the unreachable dKV MMAC/atomic body.
    const bool dkv_role = false;
    const bool dq_role  = PHASE == 4 || !SPLIT_ROLES || role > 0;
    // Stats B fragments read four BF16 values per lane. An eight-byte
    // row skew separates their LDS banks while preserving 16-byte global
    // transfers (the direct-to-LDS row base may be eight-byte aligned).
    // Other phases keep their original row/slice layouts.
    constexpr int CH = 16;
    const int KLD1   = PHASE == 1 ? D + 4 : D + 24;
    const int KLD2   = SLICE + 8;

    extern __shared__ char smem_raw[];
    uint32_t* pdl_ws = unused_pdl_ws;
    using PDVector   = uint32_t __attribute__((ext_vector_type(32)));
    using PDTail     = uint32_t __attribute__((ext_vector_type(8)));
    PDVector pd_regs = {};
    PDTail pd_tail   = {};
    static_assert(PHASE == 1 && FUSE_DKV && (FIXED_H == 64 || FIXED_H == 128) && (TOPK == 128 || TOPK == 160));
    // One aliased LDS region serves pass-1 K rows, pass-2 P/dl tiles and the
    // pass-2 K slice at non-overlapping times. Top-k indices are read from L2.
    hbf16* k_lds   = (hbf16*)smem_raw;                               // pass-1 K rows / aliased P/dl
    hbf16* pt2_lds = (hbf16*)(smem_raw + 4096);                      // pass-2 dl^T tiles (byte 6144..10240)
    hbf16* k2_lds  = (hbf16*)(smem_raw + (PHASE == 4 ? 0 : 10240));  // pass-2 K slice rows (after dl tiles)
    // In split phase-2 blocks the dQ roles do not execute the dKV staging
    // path, so the dead pass-1/P-dl region can hold a second K tile.  This
    // gives dQ a true two-buffer key pipeline without increasing the dynamic
    // LDS allocation: [K0][K1][dl] is packed inside the existing 21 KB slab.
    constexpr bool DQ_PIPE_LAYOUT = SPLIT_ROLES && (PHASE == 2);
    hbf16* dq_k0                  = DQ_PIPE_LAYOUT ? (hbf16*)smem_raw : k2_lds;
    hbf16* dq_k1                  = DQ_PIPE_LAYOUT ? dq_k0 + (size_t)16 * KLD2 : k2_lds;
    hbf16* dq_dl                  = DQ_PIPE_LAYOUT ? dq_k1 + (size_t)16 * KLD2 : pt2_lds + 4 * 256;

    int n_valid_t = topk;
    if (topk_length != NULL) {
        int tl = topk_length[t];
        if (tl < n_valid_t) n_valid_t = tl > 0 ? tl : 0;
    }

    const hbf16* qrow = (const hbf16*)(q + (size_t)t * H * D);
    // GLM phase 1 accepts compact 512-wide O/dO or legacy padded D-wide
    // values via D_rt. Q/K width and every MMAC contraction remain D.
    const int value_stride        = PHASE == 1 && ND == 36 ? D_rt : D;
    const hbf16* orow             = (const hbf16*)(out + (size_t)t * H * value_stride);
    const hbf16* drow             = (const hbf16*)(dout + (size_t)t * H * value_stride);
    const int* irow               = idxs + (size_t)t * topk;
    constexpr bool CACHE_DQ_INDEX = PHASE == 4 && ND == 32 && NDS == 16 && DQ_WAVES == 8;
    int* dq_idx_lds               = (int*)(smem_raw + 8448);
    if constexpr (CACHE_DQ_INDEX) {
        if (topk <= SAF_DQ_INDEX_MAX_TOPK) {
            // The four-wave path is faster without this extra LDS traffic.
            // Initialize physical tail indices too: the final K prefetch
            // reads them before applying the logical-length mask.
            for (int i = threadIdx.x; i < topk; i += THREADS) dq_idx_lds[i] = irow[i];
            __syncthreads();
        }
    }
    // Short, constant-stride stats traversals benefit from removing the
    // dependent global index load ahead of each K gather. Keep the complete
    // row bounded: larger rows increase LDS pressure and regress training.
    constexpr bool CACHE_STATS_INDEX = PHASE == 1 && ND == 32 && TOPK > 0 && TOPK <= 1024;
    int* stats_idx_lds               = (int*)(smem_raw + 19456);
    if constexpr (CACHE_STATS_INDEX) {
        for (int i = threadIdx.x; i < topk; i += THREADS) stats_idx_lds[i] = irow[i];
        __syncthreads();
    }
    auto load_index = [&](int i) -> int {
        if constexpr (CACHE_STATS_INDEX) return stats_idx_lds[i];
        if constexpr (CACHE_DQ_INDEX) {
            if (topk <= SAF_DQ_INDEX_MAX_TOPK) return dq_idx_lds[i];
        }
        return irow[i];
    };
    // Every backward consumer uses this same logical tile bound (including
    // cached dKV). Wholly masked suffix tiles need no workspace writes,
    // gathers or barriers. ck_for retains the physical stride and initializes
    // the final partial tile, so no consumer reads uninitialized P/dS there.
    const int ntiles = (n_valid_t + CH - 1) / CH;

    // One 16-bit mask per logical key tile replaces repeated global index
    // ballots, including rows whose physical sparse list contains holes.
    constexpr bool CACHE_TILE_MASK = ND == 32 && (PHASE == 1 || PHASE == 4) && TOPK > 0 && TOPK <= 2048;
    __shared__ uint16_t tile_masks[CACHE_TILE_MASK ? ((TOPK + 63) / 64) * 4 : 1];
    __shared__ int keys_all_valid;
    {
        // This flag covers the logical prefix. Compact rows can still contain
        // only valid indices; the final tile retains its explicit length mask.
        if (threadIdx.x == 0) keys_all_valid = ((PHASE == 1 || PHASE == 4) && ND == 32) || (n_valid_t == topk);
        __syncthreads();
        for (int i = threadIdx.x; i < n_valid_t; i += THREADS) {
            const int idx = load_index(i);
            if constexpr (CACHE_TILE_MASK) {
                const unsigned long long bits = __ballot(idx >= 0 && idx < T_kv);
                if ((lane & 15) == 0) tile_masks[i / 16] = (uint16_t)(bits >> ((lane / 16) * 16));
                const bool bad = __any(idx < 0 || idx >= T_kv);
                if (lane == 0 && bad) atomicExch(&keys_all_valid, 0);
            } else if (idx < 0 || idx >= T_kv)
                atomicExch(&keys_all_valid, 0);
        }
        __syncthreads();
    }

    // The CTA validity reduction is immutable after the preceding barrier.
    // Keep its result in a wave-uniform register across all key tiles.
    const bool all_keys_valid = __builtin_amdgcn_readfirstlane(keys_all_valid) != 0;
    const int h               = hb + r0 + r;
    const bool lane_ok        = (h < H);
    const int hq              = hb + r0;

    const int nsub = (H - hb + 15) >> 4;
    const int ns   = (nsub < 4) ? nsub : 4;
    auto ck_for    = [&](int kkt) {
        int c = topk - kkt * CH;
        return (c > CH) ? CH : (c < 0 ? 0 : c);
    };

    constexpr int PREF1      = 2 * ((16 * (D / 8) + THREADS - 1) / THREADS);
    constexpr int PREF2      = 2 * ((16 * (SLICE / 8) + THREADS - 1) / THREADS);
    const uint64_t dq_kaddr  = (uint64_t)kv;
    const saf_intx4 dq_kdesc = {
        (int)(uint32_t)dq_kaddr,
        (int)((dq_kaddr >> 32) |
              ((PHASE == 4 && (ND == 32 || ND == 36) && NDS == 16 && DQ_WAVES == 4 && DQ_KBUFFER) ? 0u : 0x40000000u)),
        (int)0x80000000u,
        0x00020000};
    constexpr bool DQ_INDEX_AHEAD = PHASE == 4 && (ND == 32 || ND == 36) && NDS == 16 && DQ_WAVES == 4 && DQ_KBUFFER;
    int dq_future_index[2];
    bool dq_future_ready          = false;
    const uint64_t dq_index_addr  = (uint64_t)irow;
    const saf_intx4 dq_index_desc = {(int)(uint32_t)dq_index_addr, (int)(dq_index_addr >> 32), TOPK * 4, 0x00020000};
    auto prefetch_keys            = [&](int kt, int ck, int d8n, int stride, int col0, uint64_t* regs) -> int {
        if constexpr (PHASE == 1) {
            // All waves inspect the same 16 keys. An empty stats tile has
            // no LDS consumer: its P/dS outputs are explicitly zeroed below.
            // Return no payload, so commit_keys also skips its LDS writes;
            // retain both loop barriers and the next nonempty tile's gather.
            if (!all_keys_valid) {
                const int ti  = kt * CH + r;
                const int key = ti < n_valid_t ? load_index(ti) : -1;
                if (!__builtin_amdgcn_readfirstlane(__any(key >= 0 && key < T_kv))) return 0;
            }
        }

        if constexpr (PHASE == 4) {
            // Fixed slots permit register scalarization and unrolling.  Every
            // slot is initialized, including masked rows in the last tile.
            constexpr int count = (16 * (SLICE / 8) + THREADS - 1) / THREADS;
            // Resolve the complete index batch before loading K payloads.
            // Four-wave dQ needs two keys per lane; interleaving their index
            // and payload loads serializes the second gather on gfx93x.
            int gather_idx[count];
#    pragma unroll
            for (int j = 0; j < count; j++) {
                const int n = (threadIdx.x + j * THREADS) / d8n;
                if constexpr (DQ_INDEX_AHEAD) {
                    gather_idx[j] = dq_future_ready ? dq_future_index[j] : (n < ck ? load_index(kt * CH + n) : 0);
                } else
                    gather_idx[j] = n < ck ? load_index(kt * CH + n) : 0;
            }
            if constexpr (count == 2) asm volatile("" ::"v"(gather_idx[0]), "v"(gather_idx[1]) : "memory");
#    pragma unroll
            for (int j = 0; j < count; j++) {
                const int u = threadIdx.x + j * THREADS;
                const int n = u / d8n, d8 = u % d8n;
                const int key = kt * CH + n;
                const int idx = gather_idx[j];
                const bool valid =
                    n < ck && (key < n_valid_t && idx >= 0 && idx < T_kv && (ND % NDS == 0 || col0 + d8 * 8 < D));
                if constexpr (DQ_KBUFFER) {
                    // Invalid lanes use the descriptor's out-of-range zero fill,
                    // avoiding divergent masked-load PHIs and their early waits.
                    const unsigned off = valid ? ((unsigned)idx * D + col0 + d8 * 8) * 2u : 0x80000000u;
                    const saf_intx4 v  = saf_raw_buffer_load_i32x4(dq_kdesc, off, 0, 0);
                    regs[2 * j]        = ((const uint64_t*)&v)[0];
                    regs[2 * j + 1]    = ((const uint64_t*)&v)[1];
                } else {
                    const uint64_t* src = (const uint64_t*)(kv + (size_t)(valid ? idx : 0) * D + col0 + d8 * 8);
                    regs[2 * j]         = valid ? src[0] : 0;
                    regs[2 * j + 1]     = valid ? src[1] : 0;
                }
            }
            return count;
        }
        int cnt = 0;
        if (all_keys_valid && n_valid_t == topk) {
            for (int u = threadIdx.x; u < ck * d8n; u += THREADS) {
                int n               = u / d8n;
                int d8              = u - n * d8n;
                const int idx       = load_index(kt * CH + n);
                const uint64_t* src = (const uint64_t*)(kv + (size_t)idx * D + col0 + d8 * 8);
                regs[2 * cnt]       = src[0];
                regs[2 * cnt + 1]   = src[1];
                cnt++;
            }
            return cnt;
        }
        for (int u = threadIdx.x; u < ck * d8n; u += THREADS) {
            int n               = u / d8n;
            int d8              = u - n * d8n;
            const int key       = kt * CH + n;
            int idx             = load_index(key);
            const bool valid    = key < n_valid_t && idx >= 0 && idx < T_kv;
            const int safe_idx  = valid ? idx : 0;
            const uint64_t* src = (const uint64_t*)(kv + (size_t)safe_idx * D + col0 + d8 * 8);
            const uint64_t x0 = src[0], x1 = src[1];
            regs[2 * cnt]     = valid ? x0 : 0;
            regs[2 * cnt + 1] = valid ? x1 : 0;
            cnt++;
        }
        return cnt;
    };
    auto commit_keys = [&](int ck, int d8n, int stride, int nrows, hbf16* base, const uint64_t* regs, int cnt) {
#    pragma unroll
        for (int j = 0; j < (PHASE == 4 && (ND == 32 || ND == 36) ? (16 * (SLICE / 8) + THREADS - 1) / THREADS : cnt);
             j++) {
            int u  = threadIdx.x + j * THREADS;
            int n  = u / d8n;
            int d8 = u - n * d8n;
            // Matrix-read dQ uses contiguous [D/32][16 keys][32 columns] tiles.
            // Preserve aligned 16-byte writes; other phases retain row-major K.
            uint64_t* dst = (uint64_t*)(base + (PHASE == 4 ? (size_t)(d8 / 4) * 512 + n * 32 + (d8 % 4) * 8
                                                           : (size_t)n * stride + d8 * 8));
            dst[0]        = regs[2 * j];
            dst[1]        = regs[2 * j + 1];
        }
        // PHASE4 prefetch initializes all 16 rows, including masked/tail slots.
        if constexpr (PHASE == 4) return;
        if (ck < nrows) {
            for (int u = threadIdx.x; u < nrows * stride; u += THREADS) {
                if (u / stride >= ck) base[u] = hbf16(0);
            }
        }
    };
    uint64_t dq_load_masks[PREF2 / 2];
    auto prefetch_dq_keys = [&](int kt, int ck, int d8n, int stride, int col0, uint64_t* regs) -> int {
        {
            // Fixed slots permit register scalarization and unrolling.  Every
            // slot is initialized, including masked rows in the last tile.
            constexpr int count = (16 * (SLICE / 8) + THREADS - 1) / THREADS;
            // Resolve the complete index batch before loading K payloads.
            // Four-wave dQ needs two keys per lane; interleaving their index
            // and payload loads serializes the second gather on gfx93x.
            int gather_idx[count];
#    pragma unroll
            for (int j = 0; j < count; j++) {
                const int n = (threadIdx.x + j * THREADS) / d8n;
                if constexpr (DQ_INDEX_AHEAD) {
                    gather_idx[j] = dq_future_ready ? dq_future_index[j] : (n < ck ? load_index(kt * CH + n) : 0);
                } else
                    gather_idx[j] = n < ck ? load_index(kt * CH + n) : 0;
            }
            if constexpr (count == 2) asm volatile("" ::"v"(gather_idx[0]), "v"(gather_idx[1]) : "memory");
#    pragma unroll
            for (int j = 0; j < count; j++) {
                const int u = threadIdx.x + j * THREADS;
                const int n = u / d8n, d8 = u % d8n;
                const int key = kt * CH + n;
                const int idx = gather_idx[j];
                const bool valid =
                    n < ck && (key < n_valid_t && idx >= 0 && idx < T_kv && (ND % NDS == 0 || col0 + d8 * 8 < D));
                if constexpr (DQ_KBUFFER) {
                    // Invalid lanes use the descriptor's out-of-range zero fill,
                    // avoiding divergent masked-load PHIs and their early waits.
                    const unsigned off = valid ? ((unsigned)idx * D + col0 + d8 * 8) * 2u : 0x80000000u;
                    const saf_intx4 v  = saf_raw_buffer_load_i32x4(dq_kdesc, off, 0, 0);
                    regs[2 * j]        = ((const uint64_t*)&v)[0];
                    regs[2 * j + 1]    = ((const uint64_t*)&v)[1];
                } else {
                    const uint64_t* src = (const uint64_t*)(kv + (size_t)(valid ? idx : 0) * D + col0 + d8 * 8);
                    // Keep the payload load independent of masked-value selection.
                    // The opaque integer mask prevents conversion back to a divergent
                    // load/PHI with an early VMEM drain. Empty KV remains load-free.
                    dq_load_masks[j] = valid ? ~uint64_t(0) : uint64_t(0);
                    saf_u4e payload  = {0, 0, 0, 0};
                    if (T_kv > 0) payload = *(const saf_u4e*)src;
                    // Do not consume the prefetched VMEM results until LDS commit.
                    regs[2 * j]     = ((const uint64_t*)&payload)[0];
                    regs[2 * j + 1] = ((const uint64_t*)&payload)[1];
                }
            }
            return count;
        }
    };
    auto commit_dq_keys = [&](int ck, int d8n, int stride, int nrows, hbf16* base, const uint64_t* regs, int cnt) {
#    pragma unroll
        for (int j = 0; j < (true && (ND == 32 || ND == 36) ? (16 * (SLICE / 8) + THREADS - 1) / THREADS : cnt); j++) {
            int u  = threadIdx.x + j * THREADS;
            int n  = u / d8n;
            int d8 = u - n * d8n;
            // Matrix-read dQ uses contiguous [D/32][16 keys][32 columns] tiles.
            // Preserve aligned 16-byte writes; other phases retain row-major K.
            uint64_t* dst = (uint64_t*)(base + ((size_t)(d8 / 4) * 512 + n * 32 + (d8 % 4) * 8));
            uint64_t mask = dq_load_masks[j];
            // This barrier depends only on the mask, never on the payload.
            // Place masked consumption after the current tile's MMACs/barrier.
            asm volatile("" : "+v"(mask)::"memory");
            dst[0] = regs[2 * j] & mask;
            dst[1] = regs[2 * j + 1] & mask;
        }
        // PHASE4 prefetch initializes all 16 rows, including masked/tail slots.
        { return; }
    };
    if constexpr (PHASE == 0 || PHASE == 1) {
        // ---- Prologue: m/inv_l from lse/sink and avg = dO . O ----
        // The public value width is 512, with compact or padded O/dO storage.
        // Keep the RoPE columns in QK, but omit their zero dO products.
        constexpr int VALUE_ND   = PHASE == 1 && ND == 36 ? 32 : ND;
        constexpr bool REUSE_DOT = PHASE == 1 && (ND == 32 || ND == 36);
        bool avg_enabled         = false;
        float m = 0.0f, inv_l = 0.0f, P_sink = 0.0f, avg = 0.0f;
        if (lane_ok) {
            const float lse_h  = lse[(size_t)t * H + h];
            const float sink_h = attn_sink[h];
            saf_backward_normalization(lse_h, sink_h, m, inv_l, P_sink);
            {
                avg_enabled = true;
                if constexpr (!REUSE_DOT) {
                    const hbf16* orp = orow + (size_t)h * value_stride;
                    const hbf16* dr  = drow + (size_t)h * value_stride;
                    float p          = 0.0f;
#    pragma unroll
                    for (int kk = 0; kk < VALUE_ND; kk++) {
                        const int c  = kk * 16 + (g << 2);
                        p           += (float)orp[c + 0] * (float)dr[c + 0];
                        p           += (float)orp[c + 1] * (float)dr[c + 1];
                        p           += (float)orp[c + 2] * (float)dr[c + 2];
                        p           += (float)orp[c + 3] * (float)dr[c + 3];
                    }
                    avg = p;
                }
            }
        }
        if constexpr (!REUSE_DOT) {
            avg += __shfl_xor(avg, 16);
            avg += __shfl_xor(avg, 32);
        }

        // ---- Pass 1: S/DV -> P/dl -> dkv atomics + dl_ws ----
        constexpr int QD_CACHE = VALUE_ND;  // dO cached in registers across chunks
        constexpr int QCACHE   = ND;        // Q cached in registers across chunks
        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> qf[QCACHE], df[QD_CACHE];
        auto load_d = [&](int kk, DUFragment<matrix_a, 16, 16, 16, hbf16, row_major>& dfr) {
            const int row_h = lane_ok ? h : (H - 1);
            const hbf16* dp = (const hbf16*)(drow + (size_t)row_h * value_stride + kk * 16);
            if constexpr (ND == 32 && FIXED_H == 64) {
                const uint64_t address = (uint64_t)drow;
                const saf_u4e desc     = {
                    (unsigned)address, (unsigned)(address >> 32) | ((D * 2) << 16) | 0x40000000u, 64u, 0x00020000u};
                auto packed = __builtin_amdgcn_buffer_load_dwordx2(desc, row_h, (kk * 16 + g * 4) * 2, false, false);
                *(uint64_t*)&dfr.x[0] = *(const uint64_t*)&packed;
            } else {
                *(uint64_t*)&dfr.x[0] = *(const uint64_t*)(dp + (g << 2));
            }
            if (!lane_ok) { dfr.x[0] = dfr.x[1] = dfr.x[2] = dfr.x[3] = hbf16(0); }
        };
        auto load_q = [&](int kk, DUFragment<matrix_a, 16, 16, 16, hbf16, row_major>& qfr) {
            const int row_h = lane_ok ? h : (H - 1);
            const hbf16* qp = (const hbf16*)(qrow + (size_t)row_h * D + kk * 16);
            if constexpr (ND == 32 && FIXED_H == 64) {
                // Same raw 64-bit BF16 fragment, now through the FlashMLA buffer
                // builtin (csrc/extension/utils.h:562) and strided Q descriptor.
                const uint64_t address = (uint64_t)qrow;
                const saf_u4e desc     = {
                    (unsigned)address, (unsigned)(address >> 32) | ((D * 2) << 16) | 0x40000000u, 64u, 0x00020000u};
                auto packed = __builtin_amdgcn_buffer_load_dwordx2(desc, row_h, (kk * 16 + g * 4) * 2, false, false);
                *(uint64_t*)&qfr.x[0] = *(const uint64_t*)&packed;
            } else {
                *(uint64_t*)&qfr.x[0] = *(const uint64_t*)(qp + (g << 2));
            }
            if (!lane_ok) { qfr.x[0] = qfr.x[1] = qfr.x[2] = qfr.x[3] = hbf16(0); }
        };

        if constexpr (!REUSE_DOT) {
#    pragma unroll
            for (int kk = 0; kk < ND; kk++) load_q(kk, qf[kk]);
        }
        // dO has the same re-read pattern as Q (one A-fragment per 16-d tile,
        // re-read every key chunk); cache it once per block so pass-1 touches
        // dO from DRAM a single time instead of once per chunk.
        if constexpr (REUSE_DOT && ND == 32 && (TOPK == 128 || TOPK == 160)) {
// Short CSA rows expose the prologue latency most strongly.
// Issue a small group of independent dO/O loads before consuming
// them. Preserve ascending kk/element FP32 dot accumulation.
#    pragma unroll
            for (int kk = 0; kk < VALUE_ND; kk += 8) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> ofr[8];
#    pragma unroll
                for (int j = 0; j < 8; j++) {
                    load_d(kk + j, df[kk + j]);
                    if (avg_enabled) {
                        if constexpr (FIXED_H == 64) {
                            const uint64_t address = (uint64_t)orow;
                            const saf_u4e desc     = {(unsigned)address,
                                                      (unsigned)(address >> 32) | ((D * 2) << 16) | 0x40000000u,
                                                      64u,
                                                      0x00020000u};
                            auto packed            = __builtin_amdgcn_buffer_load_dwordx2(
                                desc, h, ((kk + j) * 16 + g * 4) * 2, false, false);
                            *(uint64_t*)&ofr[j].x[0] = *(const uint64_t*)&packed;
                        } else
                            *(uint64_t*)&ofr[j].x[0] =
                                *(const uint64_t*)(orow + (size_t)h * value_stride + (kk + j) * 16 + g * 4);
                    }
                }
                if (avg_enabled) {
#    pragma unroll
                    for (int j = 0; j < 8; j++) {
                        avg += (float)ofr[j].x[0] * (float)df[kk + j].x[0];
                        avg += (float)ofr[j].x[1] * (float)df[kk + j].x[1];
                        avg += (float)ofr[j].x[2] * (float)df[kk + j].x[2];
                        avg += (float)ofr[j].x[3] * (float)df[kk + j].x[3];
                    }
                }
                asm volatile("" ::"v"(avg) : "memory");
            }
        } else {
#    pragma unroll
            for (int kk = 0; kk < VALUE_ND; kk++) {
                load_d(kk, df[kk]);
                if constexpr (REUSE_DOT) {
                    if (avg_enabled) {
                        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> ofr;
                        *(uint64_t*)&ofr.x[0] = *(const uint64_t*)(orow + (size_t)h * value_stride + kk * 16 + g * 4);
                        // Identical ascending kk/element FP32 accumulation as dO.O.
                        avg += (float)ofr.x[0] * (float)df[kk].x[0];
                        avg += (float)ofr.x[1] * (float)df[kk].x[1];
                        avg += (float)ofr.x[2] * (float)df[kk].x[2];
                        avg += (float)ofr.x[3] * (float)df[kk].x[3];
                    }
                    asm volatile("" ::"v"(*(const uint64_t*)&df[kk].x[0]), "v"(avg) : "memory");
                }
            }
        }
        if constexpr (REUSE_DOT) {
            avg += __shfl_xor(avg, 16);
            avg += __shfl_xor(avg, 32);
            // Keep the Q loads after the dot to avoid extending their lifetimes.
            asm volatile("" ::"v"(avg) : "memory");
        }
        if constexpr (REUSE_DOT) {
#    pragma unroll
            for (int kk = 0; kk < ND; kk++) load_q(kk, qf[kk]);
        }

        DUFragment<accumulator, 16, 16, 16, float> sacc, dacc;

        // D=512 stats keep Q and dO resident. Direct global-to-LDS transfers
        // avoid the additional next-tile VGPR payload (224 -> 198 VGPR on
        // gfx936) and its explicit LDS stores. Use the same wave64 path on
        // gfx936/gfx938. D=576 uses a second, eight-lane copy for the RoPE
        // tail; the other phases retain their register prefetch.
        constexpr bool DIRECT_STATS = true;
        typedef int StatsDescriptor __attribute__((ext_vector_type(4)));
        const uint64_t kv_addr        = (uint64_t)kv;
        const StatsDescriptor kv_desc = {(int)(uint32_t)kv_addr, (int)(kv_addr >> 32), (int)0x80000000u, 0x00020000};
        auto gather_stats             = [&](int kt) {
            if constexpr (DIRECT_STATS) {
                // Entirely masked tiles have no matrix consumer. Preserve the
                // loop barriers and explicit zero P/dS stores below, but omit K.
                if (!all_keys_valid) {
                    if constexpr (CACHE_TILE_MASK) {
                        if (tile_masks[kt] == 0) return;
                    } else {
                        const int ki  = kt * CH + r;
                        const int key = ki < n_valid_t ? load_index(ki) : -1;
                        if (!__builtin_amdgcn_readfirstlane(__any(key >= 0 && key < T_kv))) return;
                    }
                }
                // One wave owns a key row; its 64 lanes transfer 16 bytes each.
                // Zero invalid rows so mixed-validity tiles cannot propagate NaN
                // from a masked key through the matrix products.
                // Load every index before issuing global-to-LDS transfers. A
                // later index load would otherwise wait for an earlier K transfer.
                int keys[4];
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int ki = kt * CH + warp + j * 4;
                    keys[j]      = ki < n_valid_t ? load_index(ki) : -1;
                }
                asm volatile("" ::"v"(keys[0]), "v"(keys[1]), "v"(keys[2]), "v"(keys[3]) : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int n      = warp + j * 4;
                    const int ki     = kt * CH + n;
                    const int key    = keys[j];
                    const bool valid = ki < n_valid_t && (all_keys_valid || (key >= 0 && key < T_kv));
#    pragma unroll
                    for (int dc = 0; dc < D; dc += 512) {
                        if (dc + lane * 8 < D) {
                            if (valid) {
                                __builtin_amdgcn_raw_buffer_load_lds(
                                    kv_desc,
                                    (__attribute__((address_space(3))) int*)(k_lds + n * KLD1 + dc),
                                    16,
                                    key * (D * 2) + dc * 2 + lane * 16,
                                    0,
                                    0,
                                    0);
                            } else {
                                uint64_t* dst = (uint64_t*)(k_lds + n * KLD1 + dc + lane * 8);
                                dst[0] = dst[1] = 0;
                            }
                        }
                    }
                }
            }
        };
        if constexpr (DIRECT_STATS) {
            gather_stats(0);
            // All direct transfers must complete before another wave reads K.
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        } else {
            uint64_t pref[PREF1];
            int cnt = prefetch_keys(0, ck_for(0), D / 8, KLD1, 0, pref);
            commit_keys(ck_for(0), D / 8, KLD1, CH, k_lds, pref, cnt);
        }
        __syncthreads();
#    pragma unroll 1
        for (int kt = 0; kt < ntiles; kt++) {
            uint32_t pd_current[4] = {};
            uint64_t pref[PREF1];
            int cnt       = 0;
            const int nkt = kt + 1;
            if constexpr (!DIRECT_STATS) {
                if (nkt < ntiles) cnt = prefetch_keys(nkt, ck_for(nkt), D / 8, KLD1, 0, pref);
            }
            const int ck = ck_for(kt);

            // The existing row-wide validity flag keeps fully populated rows
            // on the original path.  All four waves inspect the same 16 keys,
            // so an empty tile can bypass MMAC while retaining prefetch/barriers.
            const int ti       = kt * CH + r;
            const int tile_key = all_keys_valid ? 0 : (ti < n_valid_t ? load_index(ti) : -1);
            // The low 16 ballot bits describe the same key tile for every wave.
            // Reuse them for the four score columns instead of reloading each
            // index during softmax. ck also masks the final partial tile.
            const unsigned tile_mask = CACHE_TILE_MASK ? tile_masks[kt]
                                       : all_keys_valid
                                           ? ((1u << min(ck, n_valid_t - kt * CH)) - 1u)
                                           : ((unsigned)__ballot(tile_key >= 0 && tile_key < T_kv) & 0xffffu);
            const bool active        = tile_mask != 0;
            if (active) {
                du_fill_fragment(sacc, 0.0f);
                du_fill_fragment(dacc, 0.0f);
                if (hq < H) {
                    if constexpr (PHASE == 1 && (ND == 32 || ND == 36)) {
                        // Pair adjacent 16-channel BF16 fragments in the original MMAC order.
                        // After waiting for the current pair, prefetch the next pair
                        // before the current QK/dOV work. Only consume prefetched
                        // registers after the next LGKM wait; no extra LDS is needed.
                        using Read4 = unsigned __attribute__((ext_vector_type(4)));
                        Read4 packed[ND / 2];
#    pragma unroll
                        for (int z = 0; z < 2; ++z) {
                            unsigned address =
                                (unsigned)(size_t)(k_lds + (lane & 15) * KLD1 + (lane >> 4) * 4 + z * 32);
                            asm volatile("ds_read2_b64 %0, %1 offset0:0 offset1:4"
                                         : "=v"(packed[z])
                                         : "v"(address)
                                         : "memory");
                        }
#    pragma unroll
                        for (int k = 0; k < ND / 2; k += 2) {
                            // Bind the LDS results to the wait before register consumers.
                            asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(packed[k]), "+v"(packed[k + 1])::"memory");
#    pragma unroll
                            for (int z = 0; z < 2; ++z) {
                                if (k + 2 + z < ND / 2) {
                                    unsigned address = (unsigned)(size_t)(k_lds + (lane & 15) * KLD1 + (lane >> 4) * 4 +
                                                                          (k + 2 + z) * 32);
                                    asm volatile("ds_read2_b64 %0, %1 offset0:0 offset1:4"
                                                 : "=v"(packed[k + 2 + z])
                                                 : "v"(address)
                                                 : "memory");
                                }
                            }
#    pragma unroll
                            for (int z = 0; z < 2; ++z) {
                                if (k + z < ND / 2) {
                                    DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> bfr0, bfr1;
                                    ((unsigned*)&bfr0.x[0])[0] = packed[k + z][0];
                                    ((unsigned*)&bfr0.x[0])[1] = packed[k + z][1];
                                    ((unsigned*)&bfr1.x[0])[0] = packed[k + z][2];
                                    ((unsigned*)&bfr1.x[0])[1] = packed[k + z][3];
                                    du_mma_sync(sacc, qf[2 * (k + z)], bfr0, sacc);
                                    if (2 * (k + z) < VALUE_ND) du_mma_sync(dacc, df[2 * (k + z)], bfr0, dacc);
                                    du_mma_sync(sacc, qf[2 * (k + z) + 1], bfr1, sacc);
                                    if (2 * (k + z) + 1 < VALUE_ND) du_mma_sync(dacc, df[2 * (k + z) + 1], bfr1, dacc);
                                }
                            }
                        }
                    } else {
#    pragma unroll
                        for (int kk = 0; kk < ND; kk += 2) {
                            DUFragment<matrix_b, 16, 16, 16, hbf16, col_major> bfr0, bfr1;
                            du_load_matrix_sync(bfr0, k_lds + (size_t)kk * 16, KLD1);
                            du_load_matrix_sync(bfr1, k_lds + (size_t)(kk + 1) * 16, KLD1);
                            du_mma_sync(sacc, qf[kk], bfr0, sacc);
                            if (kk < VALUE_ND) du_mma_sync(dacc, df[kk], bfr0, dacc);
                            du_mma_sync(sacc, qf[kk + 1], bfr1, sacc);
                            if (kk + 1 < VALUE_ND) du_mma_sync(dacc, df[kk + 1], bfr1, dacc);
                        }
                    }
                }
            }
            if constexpr (DIRECT_STATS) {
                // All waves have finished reading K. Reuse the same LDS tile
                // while softmax and packed P/dS stores consume only registers.
                __syncthreads();
                if (nkt < ntiles) gather_stats(nkt);
            }
            if (active) {
                {
                    const bool ok0 = (tile_mask >> (g + 0)) & 1u;
                    const bool ok1 = (tile_mask >> (g + 4)) & 1u;
                    const bool ok2 = (tile_mask >> (g + 8)) & 1u;
                    const bool ok3 = (tile_mask >> (g + 12)) & 1u;
                    const float s0 = lane_ok ? sacc.x[0] * softmax_scale : -INFINITY;
                    const float s1 = lane_ok ? sacc.x[1] * softmax_scale : -INFINITY;
                    const float s2 = lane_ok ? sacc.x[2] * softmax_scale : -INFINITY;
                    const float s3 = lane_ok ? sacc.x[3] * softmax_scale : -INFINITY;
                    const float p0 = (ok0 && lane_ok) ? hip_dsa_numeric::softmax_exp(s0 - m) * inv_l : 0.0f;
                    const float p1 = (ok1 && lane_ok) ? hip_dsa_numeric::softmax_exp(s1 - m) * inv_l : 0.0f;
                    const float p2 = (ok2 && lane_ok) ? hip_dsa_numeric::softmax_exp(s2 - m) * inv_l : 0.0f;
                    const float p3 = (ok3 && lane_ok) ? hip_dsa_numeric::softmax_exp(s3 - m) * inv_l : 0.0f;
                    const float d0 = dacc.x[0], d1 = dacc.x[1];
                    const float d2 = dacc.x[2], d3 = dacc.x[3];
                    // cuDNN SM90 scales dS in FP32 before converting to the MMA
                    // operand again. Keep FP32 P here; its BF16 copy is only for PV.
                    const float dl0 = (ok0 && lane_ok) ? p0 * (d0 - avg) * softmax_scale : 0.0f;
                    const float dl1 = (ok1 && lane_ok) ? p1 * (d1 - avg) * softmax_scale : 0.0f;
                    const float dl2 = (ok2 && lane_ok) ? p2 * (d2 - avg) * softmax_scale : 0.0f;
                    const float dl3 = (ok3 && lane_ok) ? p3 * (d3 - avg) * softmax_scale : 0.0f;

                    // dl and P are stored transposed (T, topk, H): for a fixed key
                    // the 16 lane-heads write consecutive h (coalesced), and the
                    // dkv phase below re-reads them as 8B per-lane vectors.  Keys
                    // beyond ck / n_valid_t are zeroed (their K rows are zeroed
                    // too, so they cannot leak into dkv/dq).
                    // Wait for next K before issuing this tile's independent stores.
                    // The LDS barrier below then permits those stores to overlap the
                    // next QK/dOV contraction. No next-tile reader consumes P/dS here.
                    if constexpr (DIRECT_STATS) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");

                    if (lane_ok) {
                        // Streaming stores: the P/dS workspace is written once here and
                        // streamed by the dKV/dQ passes, so allocating it in L2 can
                        // evicts the KV rows this same kernel re-reads.
                        if (g + 0 < ck) {
                            const uint32_t packed = ok0 ? hip_dsa_numeric::bf16_pair(p0, dl0) : 0u;
                            pd_current[0]         = packed;
                        }
                        if (g + 4 < ck) {
                            const uint32_t packed = ok1 ? hip_dsa_numeric::bf16_pair(p1, dl1) : 0u;
                            pd_current[1]         = packed;
                        }
                        if (g + 8 < ck) {
                            const uint32_t packed = ok2 ? hip_dsa_numeric::bf16_pair(p2, dl2) : 0u;
                            pd_current[2]         = packed;
                        }
                        if (g + 12 < ck) {
                            const uint32_t packed = ok3 ? hip_dsa_numeric::bf16_pair(p3, dl3) : 0u;
                            pd_current[3]         = packed;
                        }
                    }
                }
            } else {
                if constexpr (DIRECT_STATS) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                if (lane_ok) {
// Holes inside the logical traversal still need initialized
// workspace; only whole tiles beyond n_valid_t are omitted.
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const int key = kt * CH + g + e * 4;
                        pd_current[e] = 0u;
                    }
                }
            }
            if constexpr (TOPK == 128) {
                const int store_index = __builtin_amdgcn_readfirstlane(kt) * 4;
#    pragma unroll
                for (int e = 0; e < 4; e++) {
                    if constexpr (TOPK == 160) {
                        if (store_index >= 32)
                            pd_tail[store_index - 32 + e] = pd_current[e];
                        else
                            pd_regs[store_index + e] = pd_current[e];
                    } else
                        pd_regs[store_index + e] = pd_current[e];
                }
            } else {
#    pragma unroll
                for (int slot = 0; slot < TOPK / 16; slot++) {
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        if (kt == slot) {
                            if (slot < 8)
                                pd_regs[slot * 4 + e] = pd_current[e];
                            else if constexpr (TOPK == 160)
                                pd_tail[(slot - 8) * 4 + e] = pd_current[e];
                        }
                    }
                }
            }
            if constexpr (!DIRECT_STATS) __syncthreads();
            if constexpr (DIRECT_STATS) {
                // Same barrier as sparse_attn_mla_common.h::lds_barrier: all
                // waves already waited for their global-to-LDS K transfers.
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                __syncthreads();
            } else {
                if (nkt < ntiles) commit_keys(ck_for(nkt), D / 8, KLD1, CH, k_lds, pref, cnt);
                __syncthreads();
            }
        }

        // Reuse the FP32 dO.O reduction, including the forward output rounding.

        if (lane_ok && g == 0) {
            if constexpr (ORDERED)
                dsink[size_t(t) * H + h] = -P_sink * avg;
            else
                atomicAdd(&dsink[h], -P_sink * avg);
        }

        if constexpr (FUSE_DKV) {
            static_assert(PHASE == 1 && ND == 32 && (FIXED_H == 64 || FIXED_H == 128));
            // One CTA owns all 64 heads of one query. Reuse the exact Q/dO
            // BF16 register bits. Exchange 128-column wave slices through a
            // 16-KiB LDS tile, replacing only already-consumed fragments.
            // Constant register indices avoid local-memory array addressing.
            // Four wave-permutation rounds; aligned rows enable native LDS transpose.
            constexpr int TP = 136, TS = 16 * TP;
            hbf16* tx = (hbf16*)smem_raw;
            using Ex4 = unsigned __attribute__((ext_vector_type(4)));
            if (warp == 0) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 0 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&qf[0 * 8 + j].x[0];
            }
            if (warp == 1) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 1 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&qf[1 * 8 + j].x[0];
            }
            if (warp == 2) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 2 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&qf[2 * 8 + j].x[0];
            }
            if (warp == 3) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 3 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&qf[3 * 8 + j].x[0];
            }
            __syncthreads();
            if (warp == 0) {
                const unsigned adr = (unsigned)(size_t)(tx + 0 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&qf[0 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&qf[0 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 1) {
                const unsigned adr = (unsigned)(size_t)(tx + 1 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&qf[1 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&qf[1 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 2) {
                const unsigned adr = (unsigned)(size_t)(tx + 2 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&qf[2 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&qf[2 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 3) {
                const unsigned adr = (unsigned)(size_t)(tx + 3 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&qf[3 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&qf[3 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            __syncthreads();
            if (warp == 0) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 0 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&df[0 * 8 + j].x[0];
            }
            if (warp == 1) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 1 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&df[1 * 8 + j].x[0];
            }
            if (warp == 2) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 2 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&df[2 * 8 + j].x[0];
            }
            if (warp == 3) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 3 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&df[3 * 8 + j].x[0];
            }
            __syncthreads();
            if (warp == 0) {
                const unsigned adr = (unsigned)(size_t)(tx + 0 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&df[0 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&df[0 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 1) {
                const unsigned adr = (unsigned)(size_t)(tx + 1 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&df[1 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&df[1 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 2) {
                const unsigned adr = (unsigned)(size_t)(tx + 2 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&df[2 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&df[2 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 3) {
                const unsigned adr = (unsigned)(size_t)(tx + 3 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&df[3 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&df[3 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            __syncthreads();
            if (warp == 0) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 0 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&qf[1 * 8 + j].x[0];
            }
            if (warp == 1) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 1 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&qf[0 * 8 + j].x[0];
            }
            if (warp == 2) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 2 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&qf[3 * 8 + j].x[0];
            }
            if (warp == 3) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 3 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&qf[2 * 8 + j].x[0];
            }
            __syncthreads();
            if (warp == 0) {
                const unsigned adr = (unsigned)(size_t)(tx + 1 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&qf[1 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&qf[1 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 1) {
                const unsigned adr = (unsigned)(size_t)(tx + 0 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&qf[0 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&qf[0 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 2) {
                const unsigned adr = (unsigned)(size_t)(tx + 3 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&qf[3 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&qf[3 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 3) {
                const unsigned adr = (unsigned)(size_t)(tx + 2 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&qf[2 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&qf[2 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            __syncthreads();
            if (warp == 0) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 0 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&df[1 * 8 + j].x[0];
            }
            if (warp == 1) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 1 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&df[0 * 8 + j].x[0];
            }
            if (warp == 2) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 2 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&df[3 * 8 + j].x[0];
            }
            if (warp == 3) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 3 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&df[2 * 8 + j].x[0];
            }
            __syncthreads();
            if (warp == 0) {
                const unsigned adr = (unsigned)(size_t)(tx + 1 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&df[1 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&df[1 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 1) {
                const unsigned adr = (unsigned)(size_t)(tx + 0 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&df[0 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&df[0 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 2) {
                const unsigned adr = (unsigned)(size_t)(tx + 3 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&df[3 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&df[3 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 3) {
                const unsigned adr = (unsigned)(size_t)(tx + 2 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&df[2 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&df[2 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            __syncthreads();
            if (warp == 0) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 0 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&qf[2 * 8 + j].x[0];
            }
            if (warp == 1) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 1 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&qf[3 * 8 + j].x[0];
            }
            if (warp == 2) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 2 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&qf[0 * 8 + j].x[0];
            }
            if (warp == 3) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 3 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&qf[1 * 8 + j].x[0];
            }
            __syncthreads();
            if (warp == 0) {
                const unsigned adr = (unsigned)(size_t)(tx + 2 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&qf[2 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&qf[2 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 1) {
                const unsigned adr = (unsigned)(size_t)(tx + 3 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&qf[3 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&qf[3 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 2) {
                const unsigned adr = (unsigned)(size_t)(tx + 0 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&qf[0 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&qf[0 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 3) {
                const unsigned adr = (unsigned)(size_t)(tx + 1 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&qf[1 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&qf[1 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            __syncthreads();
            if (warp == 0) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 0 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&df[2 * 8 + j].x[0];
            }
            if (warp == 1) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 1 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&df[3 * 8 + j].x[0];
            }
            if (warp == 2) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 2 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&df[0 * 8 + j].x[0];
            }
            if (warp == 3) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 3 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&df[1 * 8 + j].x[0];
            }
            __syncthreads();
            if (warp == 0) {
                const unsigned adr = (unsigned)(size_t)(tx + 2 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&df[2 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&df[2 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 1) {
                const unsigned adr = (unsigned)(size_t)(tx + 3 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&df[3 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&df[3 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 2) {
                const unsigned adr = (unsigned)(size_t)(tx + 0 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&df[0 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&df[0 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 3) {
                const unsigned adr = (unsigned)(size_t)(tx + 1 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&df[1 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&df[1 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            __syncthreads();
            if (warp == 0) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 0 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&qf[3 * 8 + j].x[0];
            }
            if (warp == 1) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 1 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&qf[2 * 8 + j].x[0];
            }
            if (warp == 2) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 2 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&qf[1 * 8 + j].x[0];
            }
            if (warp == 3) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 3 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&qf[0 * 8 + j].x[0];
            }
            __syncthreads();
            if (warp == 0) {
                const unsigned adr = (unsigned)(size_t)(tx + 3 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&qf[3 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&qf[3 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 1) {
                const unsigned adr = (unsigned)(size_t)(tx + 2 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&qf[2 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&qf[2 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 2) {
                const unsigned adr = (unsigned)(size_t)(tx + 1 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&qf[1 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&qf[1 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 3) {
                const unsigned adr = (unsigned)(size_t)(tx + 0 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&qf[0 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&qf[0 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            __syncthreads();
            if (warp == 0) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 0 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&df[3 * 8 + j].x[0];
            }
            if (warp == 1) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 1 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&df[2 * 8 + j].x[0];
            }
            if (warp == 2) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 2 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&df[1 * 8 + j].x[0];
            }
            if (warp == 3) {
#    pragma unroll
                for (int j = 0; j < 8; j++)
                    *(uint64_t*)(tx + 3 * TS + r * TP + j * 16 + g * 4) = *(uint64_t*)&df[0 * 8 + j].x[0];
            }
            __syncthreads();
            if (warp == 0) {
                const unsigned adr = (unsigned)(size_t)(tx + 3 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&df[3 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&df[3 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 1) {
                const unsigned adr = (unsigned)(size_t)(tx + 2 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&df[2 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&df[2 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 2) {
                const unsigned adr = (unsigned)(size_t)(tx + 1 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&df[1 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&df[1 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            if (warp == 3) {
                const unsigned adr = (unsigned)(size_t)(tx + 0 * TS + (lane / 4) * TP + (lane % 4) * 8);
                Ex4 mat[4];
#    pragma unroll
                for (int j = 0; j < 4; j++)
                    asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                                 : "=v"(mat[j])
                                 : "v"(adr), "n"(j * 64)
                                 : "memory");
#    pragma unroll
                for (int j = 0; j < 4; j++) {
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - j) : "memory");
                    *(uint64_t*)&df[0 * 8 + j * 2].x[0]     = ((uint64_t*)&mat[j])[0];
                    *(uint64_t*)&df[0 * 8 + j * 2 + 1].x[0] = ((uint64_t*)&mat[j])[1];
                }
            }
            __syncthreads();
            if constexpr (ORDERED) {
                static_assert(PHASE == 1 && FIXED_H == 64 && ND == 32 && (TOPK == 128 || TOPK == 160));
                auto* packed       = reinterpret_cast<saf_u4e*>(ordered_operands);
                unsigned nonfinite = 0;
                // Transposed Q and dO use the same BF16 operand layout as the separate packer.
#    pragma unroll
                for (int hg = 0; hg < 4; ++hg) {
#    pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const auto qbits = *reinterpret_cast<const uint64_t*>(&qf[hg * 8 + j].x[0]);
                        const auto dbits = *reinterpret_cast<const uint64_t*>(&df[hg * 8 + j].x[0]);
                        const saf_u4e bits{
                            uint32_t(qbits), uint32_t(qbits >> 32), uint32_t(dbits), uint32_t(dbits >> 32)};
#    pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            nonfinite |= (bits[e] & 0x7f80u) == 0x7f80u || (bits[e] & 0x7f800000u) == 0x7f800000u;
                        }
                        __builtin_nontemporal_store(bits,
                                                    packed + (((size_t(t) * 32 + warp * 8 + j) * 4 + hg) * 64 + lane));
                    }
                }
                if (__any(nonfinite) && lane == 0) atomicOr(done_count, 2);
#    pragma unroll
                for (int kt = 0; kt < TOPK / 16; ++kt) {
#    pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        uint32_t bits;
                        if constexpr (TOPK == 160)
                            bits = kt < 8 ? pd_regs[kt * 4 + e] : pd_tail[(kt - 8) * 4 + e];
                        else
                            bits = pd_regs[kt * 4 + e];
                        pdl_ws[(size_t(t) * TOPK + kt * 16 + g + 4 * e) * 64 + h] = bits;
                    }
                }
            } else {
                // Stats used non-temporal stores; make this CTA's packed workspace
                // visible before the cross-wave dKV reads. No other query is read.
                __threadfence_block();
                __syncthreads();
                constexpr int PLD = 66, PTILE = 16 * PLD;
                hbf16* pd = (hbf16*)smem_raw;
                // Stats and Q/dO transpose have finished: reuse their LDS for indices.
                // 2*16*66 BF16 values + 3072 ints = 16512 B, within the existing
                // 64*68*sizeof(float) allocation. Larger K keeps global index reads.
                const bool cache_dkv_indices = topk <= 3072;
                int* cached_indices          = (int*)(pd + 2 * PTILE);
                if (cache_dkv_indices) {
                    for (int i = threadIdx.x; i < n_valid_t; i += 256) cached_indices[i] = idxs[(size_t)t * topk + i];
                    __syncthreads();
                }
                // With eight column tiles per wave, dKV has the same MMAC work
                // as the existing H128 cached prefetch path. Retain next P/dS in
                // registers while consuming the current LDS tile.
                const int u = threadIdx.x, row = u / 16, head = (u % 16) * 4;
                int carried_key =
                    r < n_valid_t ? (cache_dkv_indices ? cached_indices[r] : idxs[(size_t)t * topk + r]) : -1;
#    pragma unroll 1
                for (int kt = 0; kt < n_valid_t; kt += 16) {
                    const int key = carried_key;
                    carried_key   = kt + 16 + r < n_valid_t ? (cache_dkv_indices ? cached_indices[kt + 16 + r]
                                                                                 : idxs[(size_t)t * topk + kt + 16 + r])
                                                            : -1;
                    if (!__builtin_amdgcn_readfirstlane(__any(key >= 0 && key < T_kv))) { continue; }
                    uint32_t pd_current[4] = {};
                    const int pd_index     = __builtin_amdgcn_readfirstlane(kt / 16) * 4;
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        if constexpr (TOPK == 160) {
                            if (pd_index >= 32)
                                pd_current[e] = pd_tail[pd_index - 32 + e];
                            else
                                pd_current[e] = pd_regs[pd_index + e];
                        } else
                            pd_current[e] = pd_regs[pd_index + e];
                    }
#    pragma unroll
                    for (int e = 0; e < 4; e++) {
                        ((uint16_t*)pd)[(g + e * 4) * PLD + (h - hb)]         = (uint16_t)pd_current[e];
                        ((uint16_t*)pd)[PTILE + (g + e * 4) * PLD + (h - hb)] = (uint16_t)(pd_current[e] >> 16);
                    }
                    __syncthreads();
                    saf_floatx4 atomic_values[8];
                    constexpr int KEY_PACK = 8;
                    const uint64_t element_offset =
                        KEY_PACK == 8
                            ? (((uint64_t)(uint32_t)key / 8 * 32 + warp * 8) * 128 + g * 32 + ((uint32_t)key % 8) * 4)
                            : ((uint64_t)(uint32_t)key * 512 + warp * 128 + 4 * g);
                    uint64_t atomic_address    = (uint64_t)dkv_float + element_offset * sizeof(float);
                    const uint64_t atomic_mask = __ballot(key >= 0 && key < T_kv);
                    DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa[4], da[4];
#    pragma unroll
                    for (int hg = 0; hg < 4; hg++) {
                        du_load_matrix_sync(pa[hg], pd + hg * 16, PLD);
                        du_load_matrix_sync(da[hg], pd + PTILE + hg * 16, PLD);
                    }
#    pragma unroll
                    for (int j = 0; j < 8; j++) {
                        DUFragment<accumulator, 16, 16, 16, float> acc;
                        du_fill_fragment(acc, 0.f);
#    pragma unroll
                        for (int hg = 0; hg < 4; hg++) {
                            DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> qb, db;
#    pragma unroll
                            for (int e = 0; e < 4; e++) {
                                qb.x[e] = qf[hg * 8 + j].x[e];
                                db.x[e] = df[hg * 8 + j].x[e];
                            }
                            du_mma_sync(acc, pa[hg], db, acc);
                            du_mma_sync(acc, da[hg], qb, acc);
                        }
                        atomic_values[j] = {acc.x[0], acc.x[1], acc.x[2], acc.x[3]};
                        // Preserve real atomic return/value registers until completion.
                        // Mask only the atomic, keeping C++ control flow uniform.
                        uint64_t saved_exec;
#    if defined(__gfx92a__)
                        if ((atomic_mask >> (threadIdx.x & 63)) & 1u) {
                            auto* dst = reinterpret_cast<float*>(atomic_address + (j * 64 * KEY_PACK));
#        pragma unroll
                            for (int element = 0; element < 4; ++element)
                                atomic_values[j][element] = atomicAdd(dst + element, atomic_values[j][element]);
                        }
#    else
                        asm volatile("s_and_saveexec_b64 %1, %3\n\t"
                             "global_atomic_add_f32_x4 %0, %2, %0, off offset:%4 glc\n\t"
                             "s_mov_b64 exec, %1"
                    : "+v"(atomic_values[j]), "=&s"(saved_exec), "+v"(atomic_address)
                    : "s"(atomic_mask), "n"(j*64*KEY_PACK) : "exec", "memory");
#    endif
                    }
                    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#    pragma unroll
                    for (int j = 0; j < 8; j++)
                        asm volatile("" ::"v"(atomic_values[j]), "v"(atomic_address) : "memory");
                    __syncthreads();
                }
            }
        }
    }  // stats phase

    // Separate phase launches are ordered by their HIP stream. Only the
    // one-code-object fallback needs an intra-kernel workspace hand-off.
    if constexpr (PHASE == 0) {
        __threadfence();
        __syncthreads();
    }

    {
        // ---- dkv: P/dl tiles for G chunks are staged from this block's own
        // p_ws / dl_ws scratch (written by pass 1 above) into LDS, then the
        // dO/Q B-fragments are register-cached per (d-tile group, head
        // sub-block) and reused across the G chunks (the old layout re-read
        // dO/Q from global once per chunk).  Atomics stay per key-chunk, so
        // nothing else changes; dO/Q global loads drop ~Gx. ----
        if (dkv_role) {
            constexpr int G = GDKV;  // P/dl chunk pairs resident in LDS
            // A 66-element row keeps the cooperative uint32 staging aligned and
            // fits five P/dl chunk pairs in a 21120-byte aliased LDS region.
            constexpr int PLDM    = 66;
            constexpr int PTILE   = 16 * PLDM;  // bf16 per P or dl tile
            const int dkv_hb      = hb;
            const int dkv_hgroups = 4;
            const int dkv_h4      = 32;
            // Partial 64-head slabs may have fewer than four active waves.  Split
            // the D tiles across those waves so every column is covered; using a
            // fixed divisor of four dropped the upper D tiles for H < 49.
            const int dkv_ns = ns;
            const int t0     = (warp * ND) / dkv_ns;
            const int t1     = ((warp + 1) * ND) / dkv_ns;
            // Stage G chunks of P/dl (16 keys x 64 heads, padded ldm) into the
            // pass-1 K region, which is dead after pass 1.  Tiles beyond the
            // chunk count / ck rows are zeroed (their K rows are zeroed too).
            saf_intx4 pdl_desc;
            // Rebase the descriptor per query.  A Pro workspace already exceeds
            // 2 GiB at T=4096 and 4 GiB at T=8192; a whole-workspace voffset
            // would hit the descriptor bound or wrap.  soffset is a byte offset,
            // not the high 32 bits of a 64-bit address.
            const uint64_t pdl_addr = (uint64_t)(pdl_ws);
            pdl_desc[0]             = __builtin_amdgcn_readfirstlane((int)(uint32_t)(pdl_addr & 0xffffffffu));
            pdl_desc[1]             = __builtin_amdgcn_readfirstlane((int)((uint32_t)(pdl_addr >> 32) | 0x40000000u));
            pdl_desc[2]             = __builtin_amdgcn_readfirstlane((int)0x80000000u);
            pdl_desc[3]             = __builtin_amdgcn_readfirstlane((int)0x00020000u);
            for (int ktG = 0; ktG < ntiles; ktG += G) {
                hbf16* pd = k_lds;
                // A full slab has an even, contiguous head range.  Load four
                // packed P/dl words (four heads) with one 16B buffer instruction,
                // unpack them into two P and two dl dwords, and write both LDS
                // planes.  The old scalar path remains for partial slabs.
                const bool full_slab = H >= dkv_hb + 2 * dkv_h4;
                if (full_slab) {
                    const int hp = (dkv_h4 + 1) >> 1;
                    for (int u = threadIdx.x; u < G * 16 * hp; u += THREADS) {
                        const int c    = u / (16 * hp);
                        const int rem  = u - c * (16 * hp);
                        const int key  = rem / hp;
                        const int slot = (rem - key * hp) << 1;
                        const int kk   = ktG + c;
                        uint32_t* dstp = (uint32_t*)(pd + c * (2 * PTILE) + key * PLDM + slot * 2);
                        uint32_t* dstd = (uint32_t*)(pd + c * (2 * PTILE) + PTILE + key * PLDM + slot * 2);
                        if (kk < ntiles && key < ck_for(kk)) {
                            const uint64_t boff = (((size_t)kk * CH + key) * H + dkv_hb + slot * 2) * sizeof(uint32_t);
                            const int voff      = (int)(uint32_t)boff;
                            const saf_intx4 x   = saf_raw_buffer_load_i32x4(pdl_desc, voff, 0, 3);
                            const uint32_t p0   = (uint32_t)x[0];
                            const uint32_t p1   = (uint32_t)x[1];
                            const uint32_t p2   = (uint32_t)x[2];
                            const uint32_t p3   = (uint32_t)x[3];
                            dstp[0]             = (p0 & 0xffffu) | ((p1 & 0xffffu) << 16);
                            dstd[0]             = (p0 >> 16) | ((p1 >> 16) << 16);
                            if (slot + 1 < dkv_h4) {
                                dstp[1] = (p2 & 0xffffu) | ((p3 & 0xffffu) << 16);
                                dstd[1] = (p2 >> 16) | ((p3 >> 16) << 16);
                            }
                        } else {
                            dstp[0] = dstd[0] = 0;
                            if (slot + 1 < dkv_h4) dstp[1] = dstd[1] = 0;
                        }
                    }
                } else {
                    // 4B staging stores cover 2 bf16 heads each; the tile keeps
                    // 64 heads per key (local slab head = hb + head4*2).
                    for (int u = threadIdx.x; u < G * 2 * 16 * dkv_h4; u += THREADS) {
                        const int c   = u / (2 * 16 * dkv_h4);
                        const int rem = u - c * (2 * 16 * dkv_h4);
                        const int arr = rem / (16 * dkv_h4);
                        const int key = (rem % (16 * dkv_h4)) / dkv_h4;
                        const int h4  = rem % dkv_h4;
                        const int kk  = ktG + c;
                        uint32_t* dst = (uint32_t*)(pd + c * (2 * PTILE) + arr * PTILE + key * PLDM + h4 * 2);
                        if (kk < ntiles && key < ck_for(kk)) {
                            const int hs        = dkv_hb + h4 * 2;
                            const uint32_t* src = pdl_ws + (kk * CH + key) * H + hs;
                            if (hs + 1 < H) {
                                const uint64_t x     = saf_lds_load_u64((const void*)src);
                                const uint32_t ppack = (x & 0xFFFFu) | (((x >> 32) & 0xFFFFu) << 16);
                                const uint32_t dpack = ((x >> 16) & 0xFFFFu) | (((x >> 48) & 0xFFFFu) << 16);
                                *dst                 = (arr == 0) ? ppack : dpack;
                            } else if (hs < H) {
                                const uint32_t x = saf_lds_load_u32((const void*)src);
                                *dst             = (arr == 0) ? (x & 0xFFFFu) : (x >> 16);
                            } else {
                                *dst = 0;
                            }
                        } else {
                            *dst = 0;
                        }
                    }
                }
                __syncthreads();  // P/dl tiles visible to all warps
                if (warp < ns) {
                    for (int tg = t0; tg < t1; tg += 4) {
                        const int t_hi = (tg + 4 < t1) ? tg + 4 : t1;
                        DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> bb[8][4], qb[8][4];
#    pragma unroll
                        for (int s = 0; s < dkv_hgroups; s++) {
                            const int h0s = dkv_hb + s * 16;
                            if (h0s >= H) break;
#    pragma unroll
                            for (int j = 0; j < 4; j++) {
                                const int tt = tg + j;
                                if (tt >= t_hi) break;
                                const hbf16* bp  = drow + (size_t)h0s * value_stride + (tt * 16 + r);
                                const hbf16* qp2 = qrow + (size_t)h0s * D + (tt * 16 + r);
                                const int fr     = h0s + (g << 2);
                                bb[s][j].x[0]    = (fr < H) ? bp[(size_t)(g << 2) * D] : hbf16(0);
                                bb[s][j].x[1]    = (fr + 1 < H) ? bp[((size_t)(g << 2) + 1) * D] : hbf16(0);
                                bb[s][j].x[2]    = (fr + 2 < H) ? bp[((size_t)(g << 2) + 2) * D] : hbf16(0);
                                bb[s][j].x[3]    = (fr + 3 < H) ? bp[((size_t)(g << 2) + 3) * D] : hbf16(0);
                                qb[s][j].x[0]    = (fr < H) ? qp2[(size_t)(g << 2) * D] : hbf16(0);
                                qb[s][j].x[1]    = (fr + 1 < H) ? qp2[((size_t)(g << 2) + 1) * D] : hbf16(0);
                                qb[s][j].x[2]    = (fr + 2 < H) ? qp2[((size_t)(g << 2) + 2) * D] : hbf16(0);
                                qb[s][j].x[3]    = (fr + 3 < H) ? qp2[((size_t)(g << 2) + 3) * D] : hbf16(0);
                            }
                        }
#    pragma unroll
                        for (int c = 0; c < G; c++) {
                            const int kt = ktG + c;
                            if (kt >= ntiles) break;
                            const int ck = ck_for(kt);
                            DUFragment<accumulator, 16, 16, 16, float> kacc[4];
#    pragma unroll
                            for (int j = 0; j < 4; j++) du_fill_fragment(kacc[j], 0.0f);
#    pragma unroll
                            for (int s = 0; s < dkv_hgroups; s++) {
                                const int h0s = dkv_hb + s * 16;
                                if (h0s >= H) break;
                                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa, da;
                                du_load_matrix_sync(pa, pd + c * (2 * PTILE) + s * 16, PLDM);
                                du_load_matrix_sync(da, pd + c * (2 * PTILE) + PTILE + s * 16, PLDM);
#    pragma unroll
                                for (int j = 0; j < 4; j++) {
                                    if (tg + j < t_hi) {
                                        du_mma_sync(kacc[j], pa, bb[s][j], kacc[j]);
                                        du_mma_sync(kacc[j], da, qb[s][j], kacc[j]);
                                    }
                                }
                            }
                            const int kidx = (r < ck) ? load_index(kt * CH + r) : -1;
                            if (r < ck && kidx >= 0 && kidx < T_kv) {
#    pragma unroll
                                for (int j = 0; j < 4; j++) {
                                    if (tg + j < t_hi) {
                                        float* pk = dkv_float + (size_t)kidx * D + (tg + j) * 16;
                                        // MMAC lanes g=0..3 own columns
                                        // {g,g+4,g+8,g+12}.  The fused2 private
                                        // workspace stores exactly this interleaved
                                        // order, so one native x4 atomic can commit
                                        // the fragment without a lane permutation;
                                        // the final cast restores contiguous D.
                                        saf_atomic_add_mmac_row_swizzled(
                                            pk, g, kacc[j].x[0], kacc[j].x[1], kacc[j].x[2], kacc[j].x[3]);
                                    }
                                }
                            }
                        }
                    }
                }
                __syncthreads();  // P/dl tiles consumed; next group may overwrite
            }
        }  // dkv_role
        // After dKV, its Q/dO staging and cached indices are dead. Reuse the
        // first 16 KiB for two 8-KiB K slices. The immutable stats indices at
        // byte 19456 remain separate. Each wave transfers one 16-key x 32-col
        // tile: lane/4 selects key, lane%4 selects an aligned 16-byte vector.
        constexpr bool SHORT_DQ_DIRECT = FIXED_H == 64;
        const uint64_t direct_addr     = (uint64_t)kv;
        const saf_intx4 direct_desc    = {
            (int)(uint32_t)direct_addr, (int)(direct_addr >> 32), (int)0x80000000u, 0x00020000};
        auto gather_short_dq = [&](int kt, int col0, hbf16* destination) {
            const int ki     = kt * 16 + lane / 4;
            const int key    = ki < n_valid_t ? load_index(ki) : -1;
            const bool valid = ki < n_valid_t && key >= 0 && key < T_kv;
#    pragma unroll
            for (int j = 0; j < 2; j++) {
                const int tile = warp + j * 4;
                hbf16* dst     = destination + tile * 512;
                // Descriptor range ends at 2 GiB; the invalid offset is outside
                // that range. Validate zero-fill for holes, tails and empty rows.
                const unsigned offset =
                    valid ? (unsigned)key * (D * 2) + (col0 + tile * 32) * 2 + (lane % 4) * 16 : 0x80000000u;
                __builtin_amdgcn_raw_buffer_load_lds(
                    direct_desc, (__attribute__((address_space(3))) int*)dst, 16, offset, 0, 0, 0);
            }
        };
        // ---- Pass 2: dq, D-sliced (ND/NDS slice passes over the chunk loop) ----
        constexpr int NSL = (ND + NDS - 1) / NDS;
        if (dq_role) {
#    pragma unroll
            for (int slot = 0; slot < TOPK / 16; slot++) {
                uint32_t v[4], x[4], y[4];
#    pragma unroll
                for (int e = 0; e < 4; e++) {
                    if (slot < 8)
                        v[e] = pd_regs[slot * 4 + e];
                    else if constexpr (TOPK == 160)
                        v[e] = pd_tail[(slot - 8) * 4 + e];
                }
#    pragma unroll
                for (int e = 0; e < 4; e++) {
                    const uint32_t peer = __shfl_xor(v[e ^ 1], 16);
                    x[e]                = ((g ^ e) & 1) ? peer : v[e];
                }
#    pragma unroll
                for (int e = 0; e < 4; e++) {
                    const uint32_t peer = __shfl_xor(x[e ^ 2], 32);
                    y[e]                = ((g ^ e) & 2) ? peer : x[e];
                }
#    pragma unroll
                for (int e = 0; e < 4; e++) {
                    if (slot < 8)
                        pd_regs[slot * 4 + e] = y[e];
                    else if constexpr (TOPK == 160)
                        pd_tail[(slot - 8) * 4 + e] = y[e];
                }
            }

            // Relocate the descriptor for every query using a 64-bit base. Only
            // the bounded offset within that query uses buffer addressing; the
            // full workspace can cross 2/4 GiB. Keep flat loads for a single
            // query whose workspace itself exceeds the descriptor's range.
            // DQ_BUFFER is selected by the HIP launcher, so the common loop
            // carries neither a range branch nor a live fallback address.
            const uint32_t* dq_pdl_query = pdl_ws;
            const uint64_t dq_pdl_addr   = (uint64_t)dq_pdl_query;
            const saf_intx4 dq_pdl_desc  = {(int)(uint32_t)dq_pdl_addr,
                                            (int)((dq_pdl_addr >> 32) | (DQ_INDEX_AHEAD ? 0u : 0x40000000u)),
                                            (int)0x80000000u,
                                            0x00020000};
            // Split-role blocks execute exactly one slice.  The legacy block
            // executes all slices serially, preserving the old A/B path.
            const int sl_begin = SPLIT_ROLES ? (role - 1) : 0;
            const int sl_end   = SPLIT_ROLES ? role : NSL;
#    pragma unroll 1
            for (int sl = sl_begin; sl < sl_end; sl++) {
                const int D0 = sl * SLICE;
                if constexpr (DQ_INDEX_AHEAD) dq_future_ready = false;
                DUFragment<accumulator, 16, 16, 16, float> dqacc[NDS];
#    pragma unroll
                for (int d16 = 0; d16 < NDS; d16++) du_fill_fragment(dqacc[d16], 0.0f);

                if constexpr (SHORT_DQ_DIRECT) {
                    gather_short_dq(0, D0, (hbf16*)smem_raw);
                    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                } else {
                    uint64_t pref[PREF2];
                    int cnt = prefetch_dq_keys(0, ck_for(0), SLICE / 8, KLD2, D0, pref);
                    commit_dq_keys(ck_for(0), SLICE / 8, KLD2, 16, k2_lds, pref, cnt);
                }
                __syncthreads();
#    pragma unroll 1
                for (int kt = 0; kt < ntiles; kt++) {
                    uint64_t pref[PREF2];
                    int cnt       = 0;
                    const int nkt = kt + 1;
                    if constexpr (DQ_INDEX_AHEAD) {
                        const int next_ck = ck_for(nkt);
#    pragma unroll
                        for (int j = 0; j < 2; j++) {
                            const int n = (threadIdx.x + j * THREADS) / (SLICE / 8);
                            if constexpr (TOPK > 0 && TOPK <= 1152) {
                                // Constant physical row bound makes out-of-range
                                // future entries return zero without an EXEC branch.
                                dq_future_index[j] = saf_raw_buffer_load_i32(dq_index_desc, (nkt * CH + n) * 4, 0, 0);
                            } else
                                dq_future_index[j] = n < next_ck ? load_index(nkt * CH + n) : 0;
                        }
                        dq_future_ready = true;
                    }
                    unsigned direct_active = 0;
                    if constexpr (SHORT_DQ_DIRECT) {
                        // Read the immutable mask before issuing next-buffer LDS
                        // writes. Otherwise LLVM drains VMEM ahead of this LDS read.
                        direct_active =
                            __builtin_amdgcn_readfirstlane((unsigned)(all_keys_valid || tile_masks[kt] != 0));
                        asm volatile("" : "+s"(direct_active)::"memory");
                        k2_lds = (hbf16*)(smem_raw + (kt & 1) * 8192);
                        if (nkt < ntiles) gather_short_dq(nkt, D0, (hbf16*)(smem_raw + (nkt & 1) * 8192));
                    } else if constexpr (!DQ_KBUFFER) {
                        if (nkt < ntiles) cnt = prefetch_dq_keys(nkt, ck_for(nkt), SLICE / 8, KLD2, D0, pref);
                    }
                    const int ck = ck_for(kt);

                    // dl for this chunk from the block's own scratch; phantom
                    // heads read 0 (their dl slots were never written).  For
                    // CH < 16 chunks the tile rows beyond ck are zeroed (their
                    // K rows are zeroed too, so they cannot leak into dq).
                    const int ti       = kt * CH + r;
                    const int tile_key = all_keys_valid ? 0 : (ti < n_valid_t ? load_index(ti) : -1);
                    const bool active =
                        SHORT_DQ_DIRECT ? direct_active != 0
                                        : (CACHE_TILE_MASK ? tile_masks[kt] != 0
                                                           : all_keys_valid || __builtin_amdgcn_readfirstlane(__any(
                                                                                   tile_key >= 0 && tile_key < T_kv)));
                    if (active && hq < H) {
                        DUFragment<matrix_a, 16, 16, 16, hbf16, col_major> dlf;
                        uint32_t pd_current[4] = {};
                        const int pd_index     = __builtin_amdgcn_readfirstlane(kt) * 4;
#    pragma unroll
                        for (int e = 0; e < 4; e++) {
                            if constexpr (TOPK == 160) {
                                if (pd_index >= 32)
                                    pd_current[e] = pd_tail[pd_index - 32 + e];
                                else
                                    pd_current[e] = pd_regs[pd_index + e];
                            } else
                                pd_current[e] = pd_regs[pd_index + e];
                        }
#    pragma unroll
                        for (int e = 0; e < 4; e++) *(uint16_t*)&dlf.x[e] = (uint16_t)(pd_current[e] >> 16);
                        {
                            // Each matrix read returns even/odd column fragments for
                            // a 16-key x 32-column tile. Issue four independent reads
                            // before waiting, then consume the packed BF16 operands.
                            // Both gfx936/gfx938 emit this source-backed DS opcode.
                            typedef unsigned int mat4 __attribute__((ext_vector_type(4)));
#    pragma unroll
                            for (int d16 = 0; d16 < NDS; d16 += 8) {
                                // D576's final 256-column slab contains only 64
                                // real columns. Keep the existing grid/pipeline,
                                // but omit LDS reads and MMACs for its zero tail.
                                if constexpr (ND % NDS != 0) {
                                    if (D0 + d16 * 16 >= D) break;
                                }
                                mat4 packed[4];
#    pragma unroll
                                for (int z = 0; z < 4; z++) {
                                    if constexpr (ND % NDS != 0) {
                                        if (D0 + (d16 + 2 * z) * 16 >= D) break;
                                    }
                                    const unsigned addr = (unsigned)(size_t)(k2_lds + (d16 / 2 + z) * 512 +
                                                                             (lane / 4) * 32 + (lane % 4) * 8);
                                    asm volatile("ds_read_m32x16_b16_alt %0, %1"
                                                 : "=v"(packed[z])
                                                 : "v"(addr)
                                                 : "memory");
                                }
                                // Drain one fragment at a time instead of waiting
                                // for the whole group. `lgkmcnt(3-z)` releases the
                                // z-th read (0 = oldest) as soon as it lands, so the
                                // MMAC pair for z runs while reads z+1..3 are still
                                // in flight. Reads, MMAC count, order and operands
                                // are unchanged; only the wait granularity is finer.
                                // The short D576 tail keeps the original full drain.
                                if constexpr (ND % NDS != 0) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#    pragma unroll
                                for (int z = 0; z < 4; z++) {
                                    if constexpr (ND % NDS != 0) {
                                        if (D0 + (d16 + 2 * z) * 16 >= D) break;
                                    } else {
                                        asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(3 - z) : "memory");
                                    }
                                    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b0, b1;
                                    ((uint32_t*)&b0.x[0])[0] = packed[z][0];
                                    ((uint32_t*)&b0.x[0])[1] = packed[z][1];
                                    ((uint32_t*)&b1.x[0])[0] = packed[z][2];
                                    ((uint32_t*)&b1.x[0])[1] = packed[z][3];
                                    du_mma_sync(dqacc[d16 + 2 * z], dlf, b0, dqacc[d16 + 2 * z]);
                                    du_mma_sync(dqacc[d16 + 2 * z + 1], dlf, b1, dqacc[d16 + 2 * z + 1]);
                                }
                            }
                        }
                        if constexpr ((NDS & 1) != 0) {
                            DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> b;
                            du_load_matrix_sync(b, k2_lds + (size_t)(NDS - 1) * 16, KLD2);
                            du_mma_sync(dqacc[NDS - 1], dlf, b, dqacc[NDS - 1]);
                        }
                    }
                    if constexpr (DQ_KBUFFER) {
                        if (!(active && hq < H)) cnt = prefetch_dq_keys(nkt, ck_for(nkt), SLICE / 8, KLD2, D0, pref);
                    }
                    if constexpr (SHORT_DQ_DIRECT) {
                        // Finish next-buffer transfers and current-buffer reads
                        // before the CTA swaps their roles. One CTA barrier serves
                        // both handoffs; no pending VGPR payload is involved.
                        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                        __syncthreads();
                    } else {
                        __syncthreads();
                        if (nkt < ntiles) commit_dq_keys(ck_for(nkt), SLICE / 8, KLD2, 16, k2_lds, pref, cnt);
                        __syncthreads();
                    }
                }

                // dq epilogue: this block's head slab, slice columns only.
                if (lane_ok) {
                    bf16* dqbase = dq + ((size_t)t * H + h) * D + D0;
                    {
#    pragma unroll
                        for (int d16 = 0; d16 < NDS; d16 += 2) {
                            const int dcol = (d16 / 2) * 32 + g * 8;
                            if constexpr (ND % NDS != 0) {
                                if (D0 + dcol >= D) continue;
                            }
                            // Transpose already-rounded pairs within each head,
                            // preserving NaN canonicalization and every output bit.
                            uint32_t v[4], x[4], y[4];
#    pragma unroll
                            for (int z = 0; z < 4; ++z) {
                                const float a = dqacc[d16].x[z], b = dqacc[d16 + 1].x[z];
                                const uint32_t lo = (a != a) ? (uint16_t)0x7FC0 : hip_dsa_numeric::bf16_rne(a);
                                const uint32_t hi = (b != b) ? (uint16_t)0x7FC0 : hip_dsa_numeric::bf16_rne(b);
                                v[z]              = lo | (hi << 16);
                            }
#    pragma unroll
                            for (int z = 0; z < 4; z++) {
                                uint32_t peer = __shfl_xor(v[z ^ 1], 16);
                                x[z]          = ((g ^ z) & 1) ? peer : v[z];
                            }
#    pragma unroll
                            for (int z = 0; z < 4; z++) {
                                uint32_t peer = __shfl_xor(x[z ^ 2], 32);
                                y[z]          = ((g ^ z) & 2) ? peer : x[z];
                            }
                            __builtin_nontemporal_store((saf_u4e){y[0], y[1], y[2], y[3]}, (saf_u4e*)(dqbase + dcol));
                        }
                    }
                }
            }
        }  // dq_role
        // The last gradient block casts dkv_float after every block has
        // committed its dkv/dsink atomics.
        if (dkv_role) {
            __threadfence();
            __syncthreads();
            __shared__ int fused_last;
            if (threadIdx.x == 0) fused_last = atomicAdd(done_count, 1);
            __syncthreads();
            // Split-role dQ blocks do not participate in done_count; the dKV
            // role count remains grid.x * grid.y.
            const int dkv_blocks = (int)(gridDim.x * gridDim.y);
            saf_multi_cast_swizzled(done_count, dkv_float, dkv, T_kv, D, dkv_blocks, fused_last);
        }
        if constexpr (!ORDERED) {
            __threadfence();
            __syncthreads();
            __shared__ int fused_previous;
            if (threadIdx.x == 0) fused_previous = atomicAdd(done_count, 1);
            __syncthreads();
            { saf_multi_cast_keypacked(done_count, dkv_float, dkv, T_kv, 512, T * (FIXED_H / 64), fused_previous); }
        }
    }  // PHASE != 1
}

// Pair queries only when their current index tiles match exactly. Mismatched
// tiles retain two independent contractions and scatters; duplicates are legal.
__global__ static void __launch_bounds__(256, 1)
    sparse_dkv_glm_pair(const bf16* q, const bf16* dout, const uint32_t* pdl, const int* idx, const int* lengths,
                        float* dkvf, bf16* dkv, int* done, int T, int K, int S, int V) {
    constexpr int H = 32, D = 576, NC = 9, PLD = 36, PT = 16 * PLD;
    const int qb = blockIdx.x * 2, lane = threadIdx.x & 63, r = lane & 15, g = lane >> 4;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), dc0 = wave * NC;
    const int n = min(2, T - qb);
    int valid[2];
#    pragma unroll
    for (int qi = 0; qi < 2; qi++) valid[qi] = qi < n ? (lengths ? max(0, min(K, lengths[qb + qi])) : K) : 0;
    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> qc[2][2][NC], dc[2][2][NC];
#    pragma unroll
    for (int qi = 0; qi < 2; qi++) {
#    pragma unroll
        for (int hg = 0; hg < 2; hg++) {
#    pragma unroll
            for (int j = 0; j < NC; j++) {
#    pragma unroll
                for (int e = 0; e < 4; e++) {
                    int h = hg * 16 + g * 4 + e, col = (dc0 + j) * 16 + r;
                    qc[qi][hg][j].x[e] = qi < n ? ((const hbf16*)q)[((size_t)(qb + qi) * H + h) * D + col] : hbf16(0);
                    dc[qi][hg][j].x[e] =
                        (qi < n && col < V) ? ((const hbf16*)dout)[((size_t)(qb + qi) * H + h) * V + col] : hbf16(0);
                }
                asm volatile("" ::"v"(*(const uint64_t*)&qc[qi][hg][j].x[0]), "v"(*(const uint64_t*)&dc[qi][hg][j].x[0])
                             : "memory");
            }
        }
    }
    __shared__ hbf16 pd[4 * PT];
    for (int kt = 0; kt < max(valid[0], valid[1]); kt += 16) {
        int key[2];
#    pragma unroll
        for (int qi = 0; qi < 2; qi++) {
            key[qi] = kt + r < valid[qi] ? idx[(size_t)(qb + qi) * K + kt + r] : -1;
            if (key[qi] < 0 || key[qi] >= S) key[qi] = -1;
        }
        bool merge = __builtin_amdgcn_readfirstlane(__all(key[0] == key[1]));
        bool any0  = __builtin_amdgcn_readfirstlane(__any(key[0] >= 0));
        bool any1  = __builtin_amdgcn_readfirstlane(__any(key[1] >= 0));
        if (!any0 && !any1) continue;
#    pragma unroll
        for (int qi = 0; qi < 2; qi++) {
            if (threadIdx.x < 128) {
                const int row = threadIdx.x / 8, h = (threadIdx.x % 8) * 4;
                int ix    = kt + row < valid[qi] ? idx[(size_t)(qb + qi) * K + kt + row] : -1;
                saf_u4e x = {0, 0, 0, 0};
                if (ix >= 0 && ix < S) x = saf_nt_load_u4(pdl + ((size_t)(qb + qi) * K + kt + row) * H + h);
                uint32_t* p = (uint32_t*)(pd + qi * 2 * PT + row * PLD + h);
                uint32_t* d = (uint32_t*)(pd + qi * 2 * PT + PT + row * PLD + h);
                p[0]        = (x.x & 65535) | (x.y << 16);
                p[1]        = (x.z & 65535) | (x.w << 16);
                d[0]        = (x.x >> 16) | (x.y & 0xffff0000);
                d[1]        = (x.z >> 16) | (x.w & 0xffff0000);
            }
        }
        __syncthreads();
        DUFragment<accumulator, 16, 16, 16, float> acc[NC];
#    pragma unroll
        for (int j = 0; j < NC; j++) du_fill_fragment(acc[j], 0.f);
#    pragma unroll
        for (int qi = 0; qi < 2; qi++) {
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa[2], da[2];
#    pragma unroll
            for (int hg = 0; hg < 2; hg++) {
                du_load_matrix_sync(pa[hg], pd + qi * 2 * PT + hg * 16, PLD);
                du_load_matrix_sync(da[hg], pd + qi * 2 * PT + PT + hg * 16, PLD);
            }
#    pragma unroll
            for (int j = 0; j < NC; j++) {
#    pragma unroll
                for (int hg = 0; hg < 2; hg++) {
                    du_mma_sync(acc[j], pa[hg], dc[qi][hg][j], acc[j]);
                    du_mma_sync(acc[j], da[hg], qc[qi][hg][j], acc[j]);
                }
            }
            if (!merge || qi == 1) {
                const uint64_t mask = __ballot(key[qi] >= 0);
                uint64_t address    = (uint64_t)dkvf + ((uint64_t)(uint32_t)key[qi] * D + dc0 * 16 + g * 4) * 4;
                saf_floatx4 values[NC];
#    pragma unroll
                for (int j = 0; j < NC; j++) {
                    values[j] = {acc[j].x[0], acc[j].x[1], acc[j].x[2], acc[j].x[3]};
                    uint64_t saved;
#    if defined(__gfx92a__)
                    if ((mask >> (threadIdx.x & 63)) & 1u) {
                        auto* dst = reinterpret_cast<float*>(address + (j * 64));
#        pragma unroll
                        for (int element = 0; element < 4; ++element) atomicAdd(dst + element, values[j][element]);
                    }
#    else
                    asm volatile(
                        "s_and_saveexec_b64 %1, %3\n\tglobal_atomic_add_f32_x4 %2, %0, off offset:%4\n\ts_mov_b64 "
                        "exec, %1"
                        : "+v"(values[j]), "=&s"(saved), "+v"(address)
                        : "s"(mask), "n"(j * 64)
                        : "exec", "memory");
#    endif
                }
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#    pragma unroll
                for (int j = 0; j < NC; j++) {
                    asm volatile("" ::"v"(values[j]), "v"(address) : "memory");
                    du_fill_fragment(acc[j], 0.f);
                }
            }
        }
        __syncthreads();
    }
    __threadfence();
    __syncthreads();
    __shared__ int previous;
    if (threadIdx.x == 0) previous = atomicAdd(done, 1);
    __syncthreads();
    saf_multi_cast_swizzled(done, dkvf, dkv, S, D, (T + 1) / 2, previous);
}

template<bool PADDED_DISPATCH = false, int HC = 64, int TOPK = 2048>
__global__ static void stage130_build_inverse(const int* idx, const int* lens, int* inverse, int* guard, int T) {
    if constexpr (PADDED_DISPATCH)
        if ((guard[2] == 0) != (HC == 32)) return;
    const int t = blockIdx.x, n = lens ? max(0, min(TOPK, lens[t])) : TOPK;
    for (int p = threadIdx.x; p < n; p += blockDim.x) {
        const int key = idx[(size_t)t * TOPK + p];
        if (key >= 0 && key < 4096 && atomicCAS(inverse + (size_t)t * 4096 + key, 0, p + 1) != 0)
            atomicOr(guard, 1 << 28);
    }
}
__global__ static void sparse_dkv_cast_no_gridwait_kernel(const float* dkv_float, bf16* dkv, int T_kv, int D) {
    const float4* src4 = (const float4*)dkv_float;
    uint64_t* dst      = (uint64_t*)dkv;
    for (long tile  = (long)blockIdx.x * blockDim.x + threadIdx.x; tile < (long)T_kv * (D >> 4);
         tile      += (long)gridDim.x * blockDim.x) {
        const long base4   = tile * 4;
        const float4 a0    = src4[base4 + 0];
        const float4 a1    = src4[base4 + 1];
        const float4 a2    = src4[base4 + 2];
        const float4 a3    = src4[base4 + 3];
        const uint64_t b00 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a0.x);
        const uint64_t b01 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a1.x);
        const uint64_t b02 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a2.x);
        const uint64_t b03 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a3.x);
        const uint64_t b10 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a0.y);
        const uint64_t b11 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a1.y);
        const uint64_t b12 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a2.y);
        const uint64_t b13 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a3.y);
        const uint64_t b20 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a0.z);
        const uint64_t b21 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a1.z);
        const uint64_t b22 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a2.z);
        const uint64_t b23 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a3.z);
        const uint64_t b30 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a0.w);
        const uint64_t b31 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a1.w);
        const uint64_t b32 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a2.w);
        const uint64_t b33 = (uint64_t)(uint16_t)hip_dsa_numeric::bf16_rne(a3.w);
        const long out8    = tile * 4;
        dst[out8 + 0]      = b00 | (b01 << 16) | (b02 << 32) | (b03 << 48);
        dst[out8 + 1]      = b10 | (b11 << 16) | (b12 << 32) | (b13 << 48);
        dst[out8 + 2]      = b20 | (b21 << 16) | (b22 << 32) | (b23 << 48);
        dst[out8 + 3]      = b30 | (b31 << 16) | (b32 << 32) | (b33 << 48);
    }
}
template<int NT, int KB, int QG = 16, bool PADDED_DISPATCH = false, int HC = 64, int TOPK = 2048,
         bool CacheInverse = false>
__global__ __launch_bounds__(NT, 1) static void sparse_dkv_key_shared(const uint32_t* pd, const int* inv,
                                                                      const int* guard, float* dkvf, int T) {
    if constexpr (PADDED_DISPATCH)
        if ((guard[2] == 0) != (HC == 32)) return;
    if (guard[0] & (1 << 28)) return;
    const int lane = threadIdx.x & 63, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), r = lane & 15,
              g              = lane >> 4;
    constexpr bool buffer_qd = NT == 768 && KB == 6 && QG == 32 && PADDED_DISPATCH && HC == 64;
    constexpr int NW = NT / 64, BASE = 36 / NW, EXTRA = 36 % NW, MAXNC = BASE + (EXTRA > 0), KR = KB * 16, PLD = HC + 4,
                  PS  = KR * PLD;
    const int nc      = wave < EXTRA ? BASE + 1 : BASE,
              column  = wave < EXTRA ? wave * (BASE + 1) : EXTRA * (BASE + 1) + (wave - EXTRA) * BASE;
    const int keybase = blockIdx.x * KR, qbegin = blockIdx.y * QG;
    // One CTA handles two adjacent 32-query groups on long padded GLM rows.
    const bool pair_query_groups =
        PADDED_DISPATCH && HC == 32 && NT == 768 && KB == 6 && QG == 32 && (TOPK == 2048 || TOPK == 2051) && T >= 4096;
    if (pair_query_groups && (blockIdx.y & 1)) return;
    const int queries = pair_query_groups ? 2 * QG : QG;
    extern __shared__ char raw[];
    hbf16* pl              = reinterpret_cast<hbf16*>(raw);
    hbf16* dl              = pl + PS;
    auto* cached_positions = reinterpret_cast<uint16_t*>(dl + PS);
    static_assert(!CacheInverse || (HC == 64 && QG == 32 && TOPK == 2048));
    // Runtime inverse only: if every query/key in this CTA is absent, dKV is exactly zero.
    // This uniform early return precedes all accumulator initialization and loop PHIs.
    __shared__ int group_active;
    if (threadIdx.x == 0) group_active = 0;
    __syncthreads();
    unsigned found = 0;
    for (int i = threadIdx.x; i < min(queries, T - qbegin) * KR; i += NT) {
        if constexpr (CacheInverse) {
            const int key      = keybase + i % KR;
            const int position = key < 4096 ? inv[(size_t)(qbegin + i / KR) * 4096 + key] : 0;
            // The inverse stores 1-based sparse positions bounded by TOPK.
            cached_positions[i]  = static_cast<uint16_t>(position);
            found               |= position != 0;
        } else {
            found |= (keybase + i % KR < 4096 && inv[(size_t)(qbegin + i / KR) * 4096 + keybase + i % KR] != 0);
        }
    }
    const bool wave_active = __any(found);
    if (lane == 0 && wave_active) atomicOr(&group_active, 1);
    __syncthreads();
    if (!group_active) return;

    const saf_u4e* packed_qd = (const saf_u4e*)(pd + (size_t)T * TOPK * 64 + (size_t)T * 4096);
    DUFragment<accumulator, 16, 16, 16, float> acc[KB][MAXNC];
#    pragma unroll
    for (int k = 0; k < KB; k++) {
#    pragma unroll
        for (int j = 0; j < MAXNC; j++) du_fill_fragment(acc[k][j], 0.f);
    }
#    pragma unroll 1
    for (int t = qbegin; t < min(T, qbegin + queries); t++) {
        // Each quarter-wave owns one key row. Direct inverse reads trade
        // repeated cache-line accesses for the per-query inverse LDS barrier.
        constexpr int PD_LOADS = (KR * (HC / 4) + NT - 1) / NT;
        int positions[PD_LOADS];
#    pragma unroll
        for (int j = 0; j < PD_LOADS; j++) {
            const int i = threadIdx.x + j * NT, row = i / (HC / 4);
            if constexpr (CacheInverse) {
                positions[j] = i < KR * (HC / 4) ? cached_positions[(t - qbegin) * KR + row] : 0;
            } else {
                positions[j] = (i < KR * (HC / 4) && keybase + row < 4096) ? inv[(size_t)t * 4096 + keybase + row] : 0;
            }
        }
        __builtin_amdgcn_sched_barrier(0);
        saf_u4e staged_pd[PD_LOADS];
#    pragma unroll
        for (int j = 0; j < PD_LOADS; j++) {
            const int i = threadIdx.x + j * NT, row = i / (HC / 4), head = (i % (HC / 4)) * 4;
            staged_pd[j] = {0, 0, 0, 0};
            if (i < KR * (HC / 4)) {
                const int pos = positions[j];
                if (pos) staged_pd[j] = *(const saf_u4e*)(pd + ((size_t)t * TOPK + pos - 1) * HC + head);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
#    pragma unroll
        for (int j = 0; j < PD_LOADS; j++) {
            const int i = threadIdx.x + j * NT, row = i / (HC / 4), head = (i % (HC / 4)) * 4;
            if (i < KR * (HC / 4)) {
                saf_u4e v    = staged_pd[j];
                uint32_t* pp = (uint32_t*)(pl + row * PLD + head);
                uint32_t* dd = (uint32_t*)(dl + row * PLD + head);
                pp[0]        = (v.x & 65535) | (v.y << 16);
                pp[1]        = (v.z & 65535) | (v.w << 16);
                dd[0]        = (v.x >> 16) | (v.y & 0xffff0000);
                dd[1]        = (v.z >> 16) | (v.w & 0xffff0000);
            }
        }
        __syncthreads();
        saf_intx4 qd_resource{};
        if constexpr (buffer_qd) {
            constexpr unsigned query_bytes = 36 * 4 * 64 * sizeof(saf_u4e);
            const uint64_t base = (uint64_t)packed_qd + (uint64_t)__builtin_amdgcn_readfirstlane(t) * query_bytes;
            qd_resource         = {(int)(uint32_t)base, (int)(base >> 32), (int)query_bytes, 0x00020000};
        }
#    pragma unroll 1
        for (int hg = 0; hg < HC / 16; hg++) {
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa[KB], da[KB];
#    pragma unroll
            for (int k = 0; k < KB; k++) {
                du_load_matrix_sync(pa[k], pl + k * 16 * PLD + hg * 16, PLD);
                du_load_matrix_sync(da[k], dl + k * 16 * PLD + hg * 16, PLD);
            }
            saf_u4e operands[MAXNC];
#    pragma unroll
            for (int j = 0; j < MAXNC; j++) {
                operands[j] = {0, 0, 0, 0};
                if (j < nc) {
                    const unsigned offset = (((column + j) * 4 + hg) * 64 + lane);
                    if constexpr (buffer_qd) {
                        const saf_intx4 bits = saf_raw_buffer_load_i32x4(qd_resource, offset * sizeof(saf_u4e), 0, 0);
                        operands[j] = {(unsigned)bits[0], (unsigned)bits[1], (unsigned)bits[2], (unsigned)bits[3]};
                    } else {
                        operands[j] = packed_qd[(size_t)t * 36 * 4 * 64 + offset];
                    }
                }
            }
            __builtin_amdgcn_sched_barrier(0);
#    pragma unroll
            for (int j = 0; j < MAXNC; j++)
                if (j < nc) {
                    saf_u4e bits = operands[j];
                    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> qb, db;
                    ((uint32_t*)&qb.x[0])[0] = bits[0];
                    ((uint32_t*)&qb.x[0])[1] = bits[1];
                    ((uint32_t*)&db.x[0])[0] = bits[2];
                    ((uint32_t*)&db.x[0])[1] = bits[3];
#    pragma unroll
                    for (int k = 0; k < KB; k++) {
                        du_mma_sync(acc[k][j], pa[k], db, acc[k][j]);
                        du_mma_sync(acc[k][j], da[k], qb, acc[k][j]);
                    }
                }
        }
        __syncthreads();  // All P/dS readers finish before the next query rewrites LDS.
    }
#    pragma unroll
    for (int k = 0; k < KB; k++)
        if (keybase + k * 16 + r < 4096) {
            uint64_t addr       = (uint64_t)(dkvf + (size_t)(keybase + k * 16 + r) * 576 + column * 16 + g * 4);
            saf_floatx4 vals[3] = {
                {0, 0, 0, 0},
                {0, 0, 0, 0},
                {0, 0, 0, 0}
            };
#    pragma unroll
            for (int j = 0; j < MAXNC; j++)
                if (j < nc) {
                    vals[j % 3] = {acc[k][j].x[0], acc[k][j].x[1], acc[k][j].x[2], acc[k][j].x[3]};
#    if defined(__gfx92a__)
                    auto* dst = reinterpret_cast<float*>(addr + (j * 64));
#        pragma unroll
                    for (int element = 0; element < 4; ++element)
                        vals[j % 3][element] = atomicAdd(dst + element, vals[j % 3][element]);
#    else
                    asm volatile("global_atomic_add_f32_x4 %0, %1, %0, off offset:%2 glc"
                                 : "+v"(vals[j % 3]), "+v"(addr)
                                 : "n"(j * 64)
                                 : "memory");
#    endif
                    if ((j + 1) % 3 == 0 || j + 1 == nc) {
                        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#    pragma unroll
                        for (int z = 0; z < 3; z++) asm volatile("" ::"v"(vals[z]), "v"(addr) : "memory");
                    }
                }
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#    pragma unroll
            for (int z = 0; z < 3; z++) asm volatile("" ::"v"(vals[z]), "v"(addr) : "memory");
        }
    // Stream-ordered output conversion follows; no cross-CTA polling.
}
// One query, HC heads, 64*NC output columns per block.
// D=512 uses NC=4. D=576 defaults to NC=3; verified local H64 input
// uses NC=9 so one block retains all 576 columns and reads P/dS once.
// Retain Q/dO across the complete sparse traversal; for H=128 reduce
// both head slabs before the FP32 atomic commit. Public output stays BF16.
// Each wave caches Q/dO for its 16*NC columns across the complete key loop.
template<int HC = 128, int NC = 4, int D = 512, bool PREFETCH = true, bool IDX_LDS = true, bool GUARDED = false,
         bool DUP_GUARD = false, int HEAD_MODE = 0, bool PREFETCH_H64 = false, bool StreamCast = false>
__global__ static void __launch_bounds__(256, 1)
    sparse_dkv_cached_kernel(const bf16* q, const bf16* dout, const uint32_t* pdl, const int* idx, const int* lengths,
                             float* dkvf, bf16* dkv, int* done, int T, int H, int K, int Tkv,
                             const int* dispatch_guard = nullptr, int value_stride = D) {
    if constexpr (HEAD_MODE != 0)
        if ((done[3] == 0) != (HEAD_MODE == 32)) return;
    if constexpr (DUP_GUARD)
        if (!(dispatch_guard[0] & (1 << 28))) return;
    if constexpr (GUARDED) {
        const bool fuse = (dispatch_guard[0] & 1) == 0 && (int64_t)dispatch_guard[1] * 4 >= (int64_t)T * K;
        // The wide D576 variant is selected by the same whole-call locality
        // predicate that makes the guarded narrow variant return.
        if constexpr (HC == 64 && D == 576 && NC == 9) {
            if (!fuse) return;
        } else {
            if (fuse) return;
        }
    }

    constexpr int HG = HC / 16, PLDM = saf_dkv_ldm<HC, D>, TILE = 16 * PLDM;
    // Prefetch the next packed P/dS tile during the current contraction.
    constexpr bool PREFETCH_PD = PREFETCH && ((HC == 128 && D == 512) || (HC == 64 && D == 576)
#    if defined(__gfx938__)
                                              || (PREFETCH_H64 && HC == 64 && D == 512)
#    endif
                                             );
    const int t = blockIdx.x, ds = blockIdx.y;
    // A compact GLM dO has 512 physical columns. Materialize its zero
    // tail in registers, retaining the original MMAC and atomic order.
    const int dvalue = D == 576 ? value_stride : D;
    const int lane   = threadIdx.x & 63;
    const int wave   = PREFETCH_PD ? __builtin_amdgcn_readfirstlane(threadIdx.x >> 6) : threadIdx.x >> 6;
    const int r = lane & 15, g = lane >> 4;
    const int dc0   = (ds * 4 + wave) * NC;
    const int valid = lengths ? max(0, min(K, lengths[t])) : K;
    extern __shared__ hbf16 sm[];
    // The top-k index row is K int32 per query.  Reading it with one global load
    // per 16-key tile puts a full-latency, L2-thrashing access (T*K*4 bytes)
    // directly on the tile ballot's critical path. Preload the row cooperatively
    // so subsequent ballots consume LDS-resident indices. IDX_LDS is
    // false when the row cannot fit in the 64 KiB LDS budget, in which case the
    // launcher allocates no index region and the per-tile global fetch is kept.
    int* saf_idx_lds = IDX_LDS ? (int*)(sm + 2 * TILE) : nullptr;
    if constexpr (IDX_LDS) {
        for (int u = threadIdx.x; u < valid; u += 256) saf_idx_lds[u] = idx[(size_t)t * K + u];
        __syncthreads();
    }
    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> qq[HG][NC], dd[HG][NC];
#    pragma unroll
    for (int s = 0; s < HG; s++) {
#    pragma unroll
        for (int j = 0; j < NC; j++) {
#    pragma unroll
            for (int e = 0; e < 4; e++) {
                const int h    = s * 16 + g * 4 + e;
                const size_t a = ((size_t)t * H + h) * D + (dc0 + j) * 16 + r;
                qq[s][j].x[e]  = ((HC != 16 || h < H) && (D % (64 * NC) == 0 || (dc0 + j) * 16 + r < D))
                                     ? ((const hbf16*)q)[a]
                                     : hbf16(0);
                if constexpr (D == 576)
                    dd[s][j].x[e] = ((HC != 16 || h < H) && (dc0 + j) * 16 + r < dvalue)
                                        ? ((const hbf16*)dout)[((size_t)t * H + h) * dvalue + (dc0 + j) * 16 + r]
                                        : hbf16(0);
                else
                    dd[s][j].x[e] = ((HC != 16 || h < H) && (D % (64 * NC) == 0 || (dc0 + j) * 16 + r < D))
                                        ? ((const hbf16*)dout)[a]
                                        : hbf16(0);
            }
            if constexpr (PREFETCH_PD) {
                // Finish packing this Q/dO pair before starting the next global loads.
                // Otherwise LLVM overlaps the whole prologue and spills 19 VGPRs in
                // the H128 prefetch path. This compiler dependency emits no instruction;
                // both gfx936/gfx938 retain the same cached fragments and MMAC order.
                asm volatile("" ::"v"(*(const uint64_t*)&qq[s][j].x[0]), "v"(*(const uint64_t*)&dd[s][j].x[0])
                             : "memory");
            }
        }
    }
    // Streaming P/dS fetches: column CTAs reread this large workspace, which
    // would otherwise evict the FP32 dKV atomic accumulator from the 8 MB L2.
    saf_u4e packed[PREFETCH_PD ? (16 * (HC / 4) + 255) / 256 : 1];
    int carried_key = -1;
    if constexpr (PREFETCH_PD) carried_key = r < valid ? (IDX_LDS ? saf_idx_lds[r] : idx[(size_t)t * K + r]) : -1;
    auto prefetch_pd = [&](int next, int next_key) {
        if constexpr (PREFETCH_PD) {
            // P/dS for empty tiles need not be initialized by the stats pass.
            // Match the traversal's CTA-uniform ballot before reading that tile.
            if (!__builtin_amdgcn_readfirstlane(__any(next_key >= 0 && next_key < Tkv))) return;
#    pragma unroll
            for (int z = 0; z < (16 * (HC / 4) + 255) / 256; z++) {
                const int u = threadIdx.x + z * 256, key = u / (HC / 4), h = (u % (HC / 4)) * 4;
                packed[z] = (u < 16 * (HC / 4) && next + key < K)
                                ? saf_nt_load_u4((const void*)(pdl + ((size_t)t * K + next + key) * H + h))
                                : (saf_u4e){0, 0, 0, 0};
            }
        }
    };
    prefetch_pd(0, carried_key);
// Match stats/dQ's logical tile bound. Stats leaves wholly masked suffix
// tiles unwritten; the last partial tile is still fully initialized.
// P/dS loads are naturally contiguous over heads; Q/dO never reload.
#    pragma unroll 1
    for (int kt = 0; kt < valid; kt += 16) {
        const int key = PREFETCH_PD
                            ? carried_key
                            : (kt + r < valid ? (IDX_LDS ? saf_idx_lds[kt + r] : idx[(size_t)t * K + kt + r]) : -1);
        if constexpr (PREFETCH_PD)
            carried_key =
                kt + 16 + r < valid ? (IDX_LDS ? saf_idx_lds[kt + 16 + r] : idx[(size_t)t * K + kt + 16 + r]) : -1;
        // r spans the same 16 selections in every wave.  This branch is CTA-
        // uniform, including empty rows and holes, and precedes all LDS barriers.
        if (!__builtin_amdgcn_readfirstlane(__any(key >= 0 && key < Tkv))) {
            // Empty tiles still advance the prefetch to preserve holes/lengths.
            prefetch_pd(kt + 16, carried_key);
            continue;
        }
        if constexpr (PREFETCH_PD) {
#    pragma unroll
            for (int z = 0; z < (16 * (HC / 4) + 255) / 256; z++) {
                const int u = threadIdx.x + z * 256;
                if (u < 16 * (HC / 4)) {
                    const int key = u / (HC / 4), h = (u % (HC / 4)) * 4;
                    uint32_t* p     = (uint32_t*)(sm + key * PLDM + h);
                    uint32_t* d     = (uint32_t*)(sm + TILE + key * PLDM + h);
                    const saf_u4e x = packed[z];
                    p[0]            = (x.x & 65535) | (x.y << 16);
                    p[1]            = (x.z & 65535) | (x.w << 16);
                    d[0]            = (x.x >> 16) | (x.y & 0xffff0000);
                    d[1]            = (x.z >> 16) | (x.w & 0xffff0000);
                }
            }
        } else {
            for (int u = threadIdx.x; u < 16 * (HC / 4); u += 256) {
                const int key = u / (HC / 4), h = (u % (HC / 4)) * 4;
                uint32_t* p = (uint32_t*)(sm + key * PLDM + h);
                uint32_t* d = (uint32_t*)(sm + TILE + key * PLDM + h);
                if (kt + key < K && (HC != 16 || h + 3 < H)) {
                    const saf_u4e x = saf_nt_load_u4((const void*)(pdl + ((size_t)t * K + kt + key) * H + h));
                    p[0]            = (x.x & 65535) | (x.y << 16);
                    p[1]            = (x.z & 65535) | (x.w << 16);
                    d[0]            = (x.x >> 16) | (x.y & 0xffff0000);
                    d[1]            = (x.z >> 16) | (x.w & 0xffff0000);
                } else {
                    p[0] = p[1] = d[0] = d[1] = 0;
                }
            }
        }
        __syncthreads();
        // Reuse registers while the current tile remains in LDS. The existing
        // end-of-tile barrier protects LDS before the next iteration overwrites it.
        prefetch_pd(kt + 16, carried_key);
        constexpr bool COLUMN_ATOMICS = (HC == 64 && D == 576) || (HC == 128 && D == 512 && PREFETCH && IDX_LDS);
        if constexpr (COLUMN_ATOMICS && ((HC == 128 && D == 512) || (HC == 64 && D == 576 && NC == 9))) {
            saf_floatx4 atomic_values[NC];
            uint64_t atomic_address = (uint64_t)dkvf + ((uint64_t)(uint32_t)key * D + dc0 * 16 + 4 * g) * sizeof(float);
            const uint64_t atomic_mask = __ballot(key >= 0 && key < Tkv);
            // Cache each P/dS fragment once. Scatter each completed column while
            // computing the next, preserving the per-output FP32 accumulation order.
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa[HG], da[HG];
#    pragma unroll
            for (int s = 0; s < HG; s++) {
                du_load_matrix_sync(pa[s], sm + s * 16, PLDM);
                du_load_matrix_sync(da[s], sm + TILE + s * 16, PLDM);
            }
#    pragma unroll
            for (int j = 0; j < NC; j++) {
                DUFragment<accumulator, 16, 16, 16, float> acc;
                du_fill_fragment(acc, 0.f);
#    pragma unroll
                for (int s = 0; s < HG; s++) {
                    du_mma_sync(acc, pa[s], dd[s][j], acc);
                    du_mma_sync(acc, da[s], qq[s][j], acc);
                }
                atomic_values[j] = {acc.x[0], acc.x[1], acc.x[2], acc.x[3]};
                // Integer address arithmetic remains defined for masked invalid keys.
                // All VMEM operands stay live until the completion wait below.
                uint64_t saved_exec;
                // Keep C++ control flow uniform: no asynchronous return-value PHI
                // copies may execute before the final wait. Only the atomic is masked;
                // LDS fragment reads and MMAC execute with the original full-wave EXEC.
#    if defined(__gfx92a__)
                if ((atomic_mask >> (threadIdx.x & 63)) & 1u) {
                    auto* dst = reinterpret_cast<float*>(atomic_address + (j * 64));
#        pragma unroll
                    for (int element = 0; element < 4; ++element)
                        atomic_values[j][element] = atomicAdd(dst + element, atomic_values[j][element]);
                }
#    else
                asm volatile("s_and_saveexec_b64 %1, %3\n\t"
                   "global_atomic_add_f32_x4 %0, %2, %0, off offset:%4 glc\n\t"
                   "s_mov_b64 exec, %1"
       : "+v"(atomic_values[j]), "=&s"(saved_exec), "+v"(atomic_address)
       : "s"(atomic_mask), "n"(j*64) : "exec", "memory");
#    endif
            }
            // All native atomic return registers must be complete before reuse.
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#    pragma unroll
            for (int j = 0; j < NC; j++) asm volatile("" ::"v"(atomic_values[j]), "v"(atomic_address) : "memory");
        } else if constexpr (COLUMN_ATOMICS) {
            saf_floatx4 atomic_returns[NC], atomic_values[NC];
            uint64_t atomic_addresses[NC];
            const uint64_t atomic_mask = __ballot(key >= 0 && key < Tkv);
            // Cache each P/dS fragment once. Scatter each completed column while
            // computing the next, preserving the per-output FP32 accumulation order.
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa[HG], da[HG];
#    pragma unroll
            for (int s = 0; s < HG; s++) {
                du_load_matrix_sync(pa[s], sm + s * 16, PLDM);
                du_load_matrix_sync(da[s], sm + TILE + s * 16, PLDM);
            }
#    pragma unroll
            for (int j = 0; j < NC; j++) {
                DUFragment<accumulator, 16, 16, 16, float> acc;
                du_fill_fragment(acc, 0.f);
#    pragma unroll
                for (int s = 0; s < HG; s++) {
                    du_mma_sync(acc, pa[s], dd[s][j], acc);
                    du_mma_sync(acc, da[s], qq[s][j], acc);
                }
                atomic_values[j] = {acc.x[0], acc.x[1], acc.x[2], acc.x[3]};
                atomic_addresses[j] =
                    (uint64_t)dkvf + ((uint64_t)(uint32_t)key * D + (dc0 + j) * 16 + 4 * g) * sizeof(float);
                // Integer address arithmetic remains defined for masked invalid keys.
                // All VMEM operands stay live until the completion wait below.
                uint64_t saved_exec;
                // Keep C++ control flow uniform: no asynchronous return-value PHI
                // copies may execute before the final wait. Only the atomic is masked;
                // LDS fragment reads and MMAC execute with the original full-wave EXEC.
#    if defined(__gfx92a__)
                if ((atomic_mask >> (threadIdx.x & 63)) & 1u) {
                    auto* dst = reinterpret_cast<float*>(atomic_addresses[j]);
#        pragma unroll
                    for (int element = 0; element < 4; ++element)
                        atomic_returns[j][element] = atomicAdd(dst + element, atomic_values[j][element]);
                }
#    else
                asm volatile("s_and_saveexec_b64 %1, %4\n\t"
                   "global_atomic_add_f32_x4 %0, %2, %3, off glc\n\t"
                   "s_mov_b64 exec, %1"
       : "=&v"(atomic_returns[j]), "=&s"(saved_exec),
         "+v"(atomic_addresses[j]), "+v"(atomic_values[j])
       : "s"(atomic_mask) : "exec", "memory");
#    endif
            }
            // All native atomic return registers must be complete before reuse.
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#    pragma unroll
            for (int j = 0; j < NC; j++)
                asm volatile("" ::"v"(atomic_returns[j]), "v"(atomic_values[j]), "v"(atomic_addresses[j]) : "memory");
        } else {
            DUFragment<accumulator, 16, 16, 16, float> acc[NC];
#    pragma unroll
            for (int j = 0; j < NC; j++) du_fill_fragment(acc[j], 0.f);
#    pragma unroll
            for (int s = 0; s < HG; s++) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa, da;
                du_load_matrix_sync(pa, sm + s * 16, PLDM);
                du_load_matrix_sync(da, sm + TILE + s * 16, PLDM);
#    pragma unroll
                for (int j = 0; j < NC; j++) {
                    du_mma_sync(acc[j], pa, dd[s][j], acc[j]);
                    du_mma_sync(acc[j], da, qq[s][j], acc[j]);
                }
            }

            // Preserve every asynchronous physical return until the full completion wait.
            // Uniform C++ flow avoids compiler-generated return-value PHI copies.
            saf_floatx4 atomic_values[NC];
            uint64_t atomic_address = (uint64_t)dkvf + ((uint64_t)(uint32_t)key * D + dc0 * 16 + 4 * g) * sizeof(float);
#    pragma unroll
            for (int j = 0; j < NC; j++) {
                atomic_values[j]    = {acc[j].x[0], acc[j].x[1], acc[j].x[2], acc[j].x[3]};
                const uint64_t mask = __ballot(key >= 0 && key < Tkv && (D % (64 * NC) == 0 || (dc0 + j) * 16 < D));
                uint64_t saved_exec;
#    if defined(__gfx92a__)
                if ((mask >> (threadIdx.x & 63)) & 1u) {
                    auto* dst = reinterpret_cast<float*>(atomic_address + (j * 64));
#        pragma unroll
                    for (int element = 0; element < 4; ++element)
                        atomic_values[j][element] = atomicAdd(dst + element, atomic_values[j][element]);
                }
#    else
                asm volatile("s_and_saveexec_b64 %1, %3\n\t"
                "global_atomic_add_f32_x4 %0, %2, %0, off offset:%4 glc\n\t"
                "s_mov_b64 exec, %1"
    : "+v"(atomic_values[j]), "=&s"(saved_exec), "+v"(atomic_address)
    : "s"(mask), "n"(j*64) : "exec", "memory");
#    endif
            }
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#    pragma unroll
            for (int j = 0; j < NC; j++) asm volatile("" ::"v"(atomic_values[j]), "v"(atomic_address) : "memory");
        }
        __syncthreads();
    }
    if constexpr (HEAD_MODE != 0 || StreamCast) return;
    __threadfence();
    __syncthreads();
    __shared__ int prev;
    if (threadIdx.x == 0) prev = atomicAdd(done, 1);
    __syncthreads();
    saf_multi_cast_swizzled(done, dkvf, dkv, Tkv, D, T * gridDim.y, prev);
}

#else
__global__ static void sparse_dkv_glm_pair(const bf16*, const bf16*, const uint32_t*, const int*, const int*, float*,
                                           bf16*, int*, int, int, int, int) {}
template<bool PADDED_DISPATCH = false, int HC = 64, int TOPK = 2048>
__global__ static void stage130_build_inverse(const int*, const int*, int*, int*, int) {}
template<int NT, int KB, int QG = 16, bool PADDED_DISPATCH = false, int HC = 64, int TOPK = 2048,
         bool CacheInverse = false>
__global__ static void sparse_dkv_key_shared(const uint32_t*, const int*, const int*, float*, int) {}
__global__ static void sparse_dkv_cast_no_gridwait_kernel(const float*, bf16*, int, int) {}

template<int ND, int TOPK = 0, bool COMPACT_VALUES = false>
__global__ static void __launch_bounds__(SAF_THREADS, 1)
    sparse_attn_bwd_fused_kernel(const bf16* __restrict__ q, const bf16* __restrict__ kv, const bf16* __restrict__ out,
                                 const bf16* __restrict__ dout, const float* __restrict__ lse,
                                 const float* __restrict__ attn_sink, const int* __restrict__ idxs,
                                 const int* __restrict__ topk_length, float* __restrict__ dkv_float,
                                 float* __restrict__ dsink, bf16* __restrict__ dq, bf16* __restrict__ dkv,
                                 int* __restrict__ done_count, int T, int H, int D_rt, int T_kv, int topk_rt,
                                 float softmax_scale) {}

template<int ND, int NDS, int TOPK = 0, int PHASE = 0, int GDKV = 5, bool SPLIT_ROLES = false, int DQ_WAVES = 4,
         bool DQ_BUFFER = false, bool DQ_KBUFFER = false, int FIXED_H = 0, bool FUSE_DKV = false,
         int DISPATCH_GUARD = 0, bool ORDERED = false, bool FULL_VALUES = false, bool TRIM_MASKED_SUFFIX = false,
         bool NativePd = false, bool UseDirectStats = true, bool PackOrderedOperands = false, bool CoherentK = false,
         bool Csa2NativeStores = false, bool SkipPadded = false, bool DirectGlmStats = false,
         bool BatchGlmDqSignal = false, bool WavePackGlmOperands = false>
__global__ void __launch_bounds__(SAF_THREADS, 1)
    sparse_attn_bwd_fused2_kernel(const bf16* __restrict__ q, const bf16* __restrict__ kv, const bf16* __restrict__ out,
                                  const bf16* __restrict__ dout, const float* __restrict__ lse,
                                  const float* __restrict__ attn_sink, const int* __restrict__ idxs,
                                  const int* __restrict__ topk_length, float* __restrict__ dkv_float,
                                  float* __restrict__ dsink, uint32_t* __restrict__ pdl_ws, bf16* __restrict__ dq,
                                  bf16* __restrict__ dkv, int* __restrict__ done_count, int T, int H, int D_rt,
                                  int T_kv, int topk_rt, float softmax_scale, const int* dispatch_guard = nullptr) {}

template<int ND, int NDS, int TOPK = 0, int PHASE = 0, int GDKV = 5, bool SPLIT_ROLES = false, int DQ_WAVES = 4,
         bool DQ_BUFFER = false, bool DQ_KBUFFER = false, int FIXED_H = 0, bool FUSE_DKV = false,
         int DISPATCH_GUARD = 0, bool ORDERED = false>
__global__ static void __launch_bounds__(SAF_THREADS, 1)
    sparse_attn_bwd_full_regs_kernel(const bf16* __restrict__ q, const bf16* __restrict__ kv,
                                     const bf16* __restrict__ out, const bf16* __restrict__ dout,
                                     const float* __restrict__ lse, const float* __restrict__ attn_sink,
                                     const int* __restrict__ idxs, const int* __restrict__ topk_length,
                                     float* __restrict__ dkv_float, float* __restrict__ dsink,
                                     uint32_t* __restrict__ pdl_ws, bf16* __restrict__ dq, bf16* __restrict__ dkv,
                                     int* __restrict__ done_count, int T, int H, int D_rt, int T_kv, int topk_rt,
                                     float softmax_scale, const int* dispatch_guard = nullptr,
                                     uint4* ordered_operands = nullptr) {}

template<int HC = 128, int NC = 4, int D = 512, bool PREFETCH = true, bool IDX_LDS = true, bool GUARDED = false,
         bool DUP_GUARD = false, int HEAD_MODE = 0, bool PREFETCH_H64 = false, bool StreamCast = false>
__global__ static void sparse_dkv_cached_kernel(const bf16*, const bf16*, const uint32_t*, const int*, const int*,
                                                float*, bf16*, int*, int, int, int, int, const int* = nullptr,
                                                int = D) {}

#endif

// Two actual queries contribute to one dKV accumulator before the atomic.
// The GPU classifier has proved the exact compactify mapping for every row.
// Q, dO, P and dS retain their original BF16 bits; no query or key is dropped.
__global__ __launch_bounds__(256, 1) static void sparse_dkv_grouped2_compact(const bf16* q, const bf16* dout,
                                                                             const uint32_t* pdl, float* dkv_float,
                                                                             bf16* dkv, int* done, const int* guard) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    if (guard[0] != 2 || (int64_t)guard[1] * 4 < (int64_t)4096 * 1152) return;
    constexpr int T = 4096, H = 64, D = 512, K = 1152, S = 5120, PLD = 68, PT = 16 * PLD;
    const int qb = ((int)blockIdx.x / 2) * 2, cb = ((int)blockIdx.x % 2) * 256;
    const int lane = threadIdx.x & 63, r = lane & 15, g = lane >> 4;
    const int warp    = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int maxcomp = (qb + 2) / 4, first = max(0, qb - 127), union_count = maxcomp + (qb + 2 - first);
    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> qcache[2][4][4], dcache[2][4][4];
#    pragma unroll
    for (int qi = 0; qi < 2; qi++) {
#    pragma unroll
        for (int hg = 0; hg < 4; hg++) {
#    pragma unroll
            for (int dc = 0; dc < 4; dc++) {
#    pragma unroll
                for (int e = 0; e < 4; e++) {
                    const size_t off = ((size_t)(qb + qi) * H + hg * 16 + g * 4 + e) * D + cb + warp * 64 + dc * 16 + r;
                    qcache[qi][hg][dc].x[e] = ((const hbf16*)q)[off];
                    dcache[qi][hg][dc].x[e] = ((const hbf16*)dout)[off];
                }
            }
// Issue four Q/dO fragment pairs before constraining their uses.
// Preserve all source values, fragment layout and MMAC order.
#    pragma unroll
            for (int dc = 0; dc < 4; dc++) {
                asm volatile("" ::"v"(*(const uint64_t*)&qcache[qi][hg][dc].x[0]),
                             "v"(*(const uint64_t*)&dcache[qi][hg][dc].x[0])
                             : "memory");
            }
        }
    }
    __shared__ hbf16 pd[4 * PT];
    saf_u4e pref[2];
    auto prefetch_pd = [&](int pos) {
        const int load_slot = pos + (int)threadIdx.x / 16, head = ((int)threadIdx.x % 16) * 4;
        const int load_key = load_slot < maxcomp ? T + load_slot : first + load_slot - maxcomp;
#    pragma unroll
        for (int qi = 0; qi < 2; qi++) {
            const int qt = qb + qi, nc = (qt + 1) / 4, window = min(qt + 1, 128), wf = qt + 1 - window;
            const bool is_comp = load_key >= T;
            const bool valid =
                load_slot < union_count && (is_comp ? load_key < T + nc : load_key >= wf && load_key <= qt);
            int source   = is_comp ? load_key - T : 1024 + load_key - wf;
            const int li = source & 255, seg = source >> 8, full = nc / 256, rem = nc % 256;
            const int physical  = full * li + min(li, rem) + min(li, window) + (seg == 4 ? full + (li < rem) : seg);
            const uint64_t mask = __ballot(valid);
            uint64_t address    = (uint64_t)(pdl + ((size_t)qt * K + (valid ? physical : 0)) * H + head);
            pref[qi]            = (saf_u4e){0, 0, 0, 0};
            uint64_t saved_exec;
            // Same global-load opcode/cache flags as saf_nt_load_u4's verified ISA.
            // Wait explicitly at the LDS commit, keeping this payload live across MMAC.
            asm volatile("s_and_saveexec_b64 %1, %3\n\t"
                         "global_load_dwordx4 %0, %2, off glc slc\n\t"
                         "s_mov_b64 exec, %1"
                : "+v"(pref[qi]),"=&s"(saved_exec)
                : "v"(address),"s"(mask):"exec","memory");
        }
    };
    prefetch_pd(0);
    for (int pos = 0; pos < union_count; pos += 16) {
        DUFragment<accumulator, 16, 16, 16, float> acc[4];
        du_fill_fragment(acc[0], 0.f);
        du_fill_fragment(acc[1], 0.f);
        du_fill_fragment(acc[2], 0.f);
        du_fill_fragment(acc[3], 0.f);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        const int head = ((int)threadIdx.x % 16) * 4;
#    pragma unroll
        for (int qi = 0; qi < 2; qi++) {
            const saf_u4e packed = pref[qi];
            const int row        = (int)threadIdx.x / 16;
            uint32_t* pp         = (uint32_t*)(pd + qi * 2 * PT + row * PLD + head);
            uint32_t* dd         = (uint32_t*)(pd + qi * 2 * PT + PT + row * PLD + head);
            pp[0]                = (packed.x & 65535) | (packed.y << 16);
            pp[1]                = (packed.z & 65535) | (packed.w << 16);
            dd[0]                = (packed.x >> 16) | (packed.y & 0xffff0000);
            dd[1]                = (packed.z >> 16) | (packed.w & 0xffff0000);
        }
        __syncthreads();
        if (pos + 16 < union_count) prefetch_pd(pos + 16);
#    pragma unroll
        for (int qi = 0; qi < 2; qi++) {
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa[4], da[4];
#    pragma unroll
            for (int hg = 0; hg < 4; hg++) {
                du_load_matrix_sync(pa[hg], pd + qi * 2 * PT + hg * 16, PLD);
                du_load_matrix_sync(da[hg], pd + qi * 2 * PT + PT + hg * 16, PLD);
            }
#    pragma unroll
            for (int dc = 0; dc < 4; dc++) {
#    pragma unroll
                for (int hg = 0; hg < 4; hg++) {
                    du_mma_sync(acc[dc], pa[hg], dcache[qi][hg][dc], acc[dc]);
                    du_mma_sync(acc[dc], da[hg], qcache[qi][hg][dc], acc[dc]);
                }
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
        const int slot = pos + r, key = slot < maxcomp ? T + slot : first + slot - maxcomp;
        const uint64_t mask = __ballot(slot < union_count);
        uint64_t address    = (uint64_t)dkv_float + ((uint64_t)key * D + cb + warp * 64 + g * 4) * sizeof(float);
        saf_floatx4 values[4];
#    pragma unroll
        for (int dc = 0; dc < 4; dc++) {
            values[dc] = {acc[dc].x[0], acc[dc].x[1], acc[dc].x[2], acc[dc].x[3]};
            uint64_t saved_exec;
#    if defined(__gfx92a__)
            if ((mask >> (threadIdx.x & 63)) & 1u) {
                auto* dst = reinterpret_cast<float*>(address + (dc * 64));
#        pragma unroll
                for (int element = 0; element < 4; ++element) atomicAdd(dst + element, values[dc][element]);
            }
#    else
            asm volatile("s_and_saveexec_b64 %1, %3\n\t"
                         "global_atomic_add_f32_x4 %2, %0, off offset:%4\n\t"
                         "s_mov_b64 exec, %1"
                : "+v"(values[dc]),"=&s"(saved_exec),"+v"(address)
                : "s"(mask),"n"(dc*64):"exec","memory");
#    endif
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#    pragma unroll
        for (int dc = 0; dc < 4; dc++) asm volatile("" ::"v"(values[dc]), "v"(address) : "memory");
    }
    __threadfence();
    __syncthreads();
    __shared__ int previous;
    if (threadIdx.x == 0) previous = atomicAdd(done, 1);
    __syncthreads();
    saf_multi_cast_swizzled(done, dkv_float, dkv, S, D, 4096, previous);
#endif
}

#if FTRAIN_DSA_SUPPORTED_DEVICE
template<int HC = 128, int NC = 4, int D = 512, bool PREFETCH = true, bool IDX_LDS = true, bool GUARDED = false>
__device__ __forceinline__ static void sparse_dkv_cached_dispatch_body(
    const bf16* q, const bf16* dout, const uint32_t* pdl, const int* idx, const int* lengths, float* dkvf, bf16* dkv,
    int* done, int T, int H, int K, int Tkv, const int* dispatch_guard = nullptr, int value_stride = D) {
    if constexpr (GUARDED) {
        const bool fuse = (dispatch_guard[0] & 1) == 0 && (int64_t)dispatch_guard[1] * 4 >= (int64_t)T * K;
        // The wide D576 variant is selected by the same whole-call locality
        // predicate that makes the guarded narrow variant return.
        if constexpr (HC == 64 && D == 576 && NC == 9) {
            if (!fuse) return;
        } else {
            if (fuse) return;
        }
    }

    constexpr int HG = HC / 16, PLDM = saf_dkv_ldm<HC, D>, TILE = 16 * PLDM;
    // Prefetch the next packed P/dS tile during the current contraction.
    constexpr bool PREFETCH_PD = PREFETCH && ((HC == 128 && D == 512) || (HC == 64 && D == 576));
    const int t = blockIdx.x, ds = blockIdx.y;
    // A compact GLM dO has 512 physical columns. Materialize its zero
    // tail in registers, retaining the original MMAC and atomic order.
    const int dvalue = D == 576 ? value_stride : D;
    const int lane   = threadIdx.x & 63;
    const int wave   = PREFETCH_PD ? __builtin_amdgcn_readfirstlane(threadIdx.x >> 6) : threadIdx.x >> 6;
    const int r = lane & 15, g = lane >> 4;
    const int dc0   = (ds * 4 + wave) * NC;
    const int valid = lengths ? max(0, min(K, lengths[t])) : K;
    extern __shared__ hbf16 sm[];
    // The top-k index row is K int32 per query.  Reading it with one global load
    // per 16-key tile puts a full-latency, L2-thrashing access (T*K*4 bytes)
    // directly on the tile ballot's critical path. Preload the row cooperatively
    // so subsequent ballots consume LDS-resident indices. IDX_LDS is
    // false when the row cannot fit in the 64 KiB LDS budget, in which case the
    // launcher allocates no index region and the per-tile global fetch is kept.
    int* saf_idx_lds = IDX_LDS ? (int*)(sm + 2 * TILE) : nullptr;
    if constexpr (IDX_LDS) {
        for (int u = threadIdx.x; u < valid; u += 256) saf_idx_lds[u] = idx[(size_t)t * K + u];
        __syncthreads();
    }
    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> qq[HG][NC], dd[HG][NC];
#    pragma unroll
    for (int s = 0; s < HG; s++) {
#    pragma unroll
        for (int j = 0; j < NC; j++) {
#    pragma unroll
            for (int e = 0; e < 4; e++) {
                const int h    = s * 16 + g * 4 + e;
                const size_t a = ((size_t)t * H + h) * D + (dc0 + j) * 16 + r;
                qq[s][j].x[e]  = ((HC != 16 || h < H) && (D % (64 * NC) == 0 || (dc0 + j) * 16 + r < D))
                                     ? ((const hbf16*)q)[a]
                                     : hbf16(0);
                if constexpr (D == 576)
                    dd[s][j].x[e] = ((HC != 16 || h < H) && (dc0 + j) * 16 + r < dvalue)
                                        ? ((const hbf16*)dout)[((size_t)t * H + h) * dvalue + (dc0 + j) * 16 + r]
                                        : hbf16(0);
                else
                    dd[s][j].x[e] = ((HC != 16 || h < H) && (D % (64 * NC) == 0 || (dc0 + j) * 16 + r < D))
                                        ? ((const hbf16*)dout)[a]
                                        : hbf16(0);
            }
            if constexpr (PREFETCH_PD) {
                // Finish packing this Q/dO pair before starting the next global loads.
                // Otherwise LLVM overlaps the whole prologue and spills 19 VGPRs in
                // the H128 prefetch path. This compiler dependency emits no instruction;
                // both gfx936/gfx938 retain the same cached fragments and MMAC order.
                asm volatile("" ::"v"(*(const uint64_t*)&qq[s][j].x[0]), "v"(*(const uint64_t*)&dd[s][j].x[0])
                             : "memory");
            }
        }
    }
    // Streaming P/dS fetches: column CTAs reread this large workspace, which
    // would otherwise evict the FP32 dKV atomic accumulator from the 8 MB L2.
    saf_u4e packed[PREFETCH_PD ? (16 * (HC / 4) + 255) / 256 : 1];
    int carried_key = -1;
    if constexpr (PREFETCH_PD) carried_key = r < valid ? (IDX_LDS ? saf_idx_lds[r] : idx[(size_t)t * K + r]) : -1;
    auto prefetch_pd = [&](int next, int next_key) {
        if constexpr (PREFETCH_PD) {
            // P/dS for empty tiles need not be initialized by the stats pass.
            // Match the traversal's CTA-uniform ballot before reading that tile.
            if (!__builtin_amdgcn_readfirstlane(__any(next_key >= 0 && next_key < Tkv))) return;
#    pragma unroll
            for (int z = 0; z < (16 * (HC / 4) + 255) / 256; z++) {
                const int u = threadIdx.x + z * 256, key = u / (HC / 4), h = (u % (HC / 4)) * 4;
                packed[z] = (u < 16 * (HC / 4) && next + key < K)
                                ? saf_nt_load_u4((const void*)(pdl + ((size_t)t * K + next + key) * H + h))
                                : (saf_u4e){0, 0, 0, 0};
            }
        }
    };
    prefetch_pd(0, carried_key);
// Match stats/dQ's logical tile bound. Stats leaves wholly masked suffix
// tiles unwritten; the last partial tile is still fully initialized.
// P/dS loads are naturally contiguous over heads; Q/dO never reload.
#    pragma unroll 1
    for (int kt = 0; kt < valid; kt += 16) {
        const int key = PREFETCH_PD
                            ? carried_key
                            : (kt + r < valid ? (IDX_LDS ? saf_idx_lds[kt + r] : idx[(size_t)t * K + kt + r]) : -1);
        if constexpr (PREFETCH_PD)
            carried_key =
                kt + 16 + r < valid ? (IDX_LDS ? saf_idx_lds[kt + 16 + r] : idx[(size_t)t * K + kt + 16 + r]) : -1;
        // r spans the same 16 selections in every wave.  This branch is CTA-
        // uniform, including empty rows and holes, and precedes all LDS barriers.
        if (!__builtin_amdgcn_readfirstlane(__any(key >= 0 && key < Tkv))) {
            // Empty tiles still advance the prefetch to preserve holes/lengths.
            prefetch_pd(kt + 16, carried_key);
            continue;
        }
        if constexpr (PREFETCH_PD) {
#    pragma unroll
            for (int z = 0; z < (16 * (HC / 4) + 255) / 256; z++) {
                const int u = threadIdx.x + z * 256;
                if (u < 16 * (HC / 4)) {
                    const int key = u / (HC / 4), h = (u % (HC / 4)) * 4;
                    uint32_t* p     = (uint32_t*)(sm + key * PLDM + h);
                    uint32_t* d     = (uint32_t*)(sm + TILE + key * PLDM + h);
                    const saf_u4e x = packed[z];
                    p[0]            = (x.x & 65535) | (x.y << 16);
                    p[1]            = (x.z & 65535) | (x.w << 16);
                    d[0]            = (x.x >> 16) | (x.y & 0xffff0000);
                    d[1]            = (x.z >> 16) | (x.w & 0xffff0000);
                }
            }
        } else {
            for (int u = threadIdx.x; u < 16 * (HC / 4); u += 256) {
                const int key = u / (HC / 4), h = (u % (HC / 4)) * 4;
                uint32_t* p = (uint32_t*)(sm + key * PLDM + h);
                uint32_t* d = (uint32_t*)(sm + TILE + key * PLDM + h);
                if (kt + key < K && (HC != 16 || h + 3 < H)) {
                    const saf_u4e x = saf_nt_load_u4((const void*)(pdl + ((size_t)t * K + kt + key) * H + h));
                    p[0]            = (x.x & 65535) | (x.y << 16);
                    p[1]            = (x.z & 65535) | (x.w << 16);
                    d[0]            = (x.x >> 16) | (x.y & 0xffff0000);
                    d[1]            = (x.z >> 16) | (x.w & 0xffff0000);
                } else {
                    p[0] = p[1] = d[0] = d[1] = 0;
                }
            }
        }
        __syncthreads();
        // Reuse registers while the current tile remains in LDS. The existing
        // end-of-tile barrier protects LDS before the next iteration overwrites it.
        prefetch_pd(kt + 16, carried_key);
        constexpr bool COLUMN_ATOMICS = (HC == 64 && D == 576) || (HC == 128 && D == 512 && PREFETCH && IDX_LDS);
        if constexpr (COLUMN_ATOMICS && ((HC == 128 && D == 512) || (HC == 64 && D == 576 && NC == 9))) {
            saf_floatx4 atomic_values[NC];
            uint64_t atomic_address = (uint64_t)dkvf + ((uint64_t)(uint32_t)key * D + dc0 * 16 + 4 * g) * sizeof(float);
            const uint64_t atomic_mask = __ballot(key >= 0 && key < Tkv);
            // Cache each P/dS fragment once. Scatter each completed column while
            // computing the next, preserving the per-output FP32 accumulation order.
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa[HG], da[HG];
#    pragma unroll
            for (int s = 0; s < HG; s++) {
                du_load_matrix_sync(pa[s], sm + s * 16, PLDM);
                du_load_matrix_sync(da[s], sm + TILE + s * 16, PLDM);
            }
#    pragma unroll
            for (int j = 0; j < NC; j++) {
                DUFragment<accumulator, 16, 16, 16, float> acc;
                du_fill_fragment(acc, 0.f);
#    pragma unroll
                for (int s = 0; s < HG; s++) {
                    du_mma_sync(acc, pa[s], dd[s][j], acc);
                    du_mma_sync(acc, da[s], qq[s][j], acc);
                }
                atomic_values[j] = {acc.x[0], acc.x[1], acc.x[2], acc.x[3]};
                // Integer address arithmetic remains defined for masked invalid keys.
                // All VMEM operands stay live until the completion wait below.
                uint64_t saved_exec;
                // Keep C++ control flow uniform: no asynchronous return-value PHI
                // copies may execute before the final wait. Only the atomic is masked;
                // LDS fragment reads and MMAC execute with the original full-wave EXEC.
#    if defined(__gfx92a__)
                if ((atomic_mask >> (threadIdx.x & 63)) & 1u) {
                    auto* dst = reinterpret_cast<float*>(atomic_address + (j * 64));
#        pragma unroll
                    for (int element = 0; element < 4; ++element)
                        atomic_values[j][element] = atomicAdd(dst + element, atomic_values[j][element]);
                }
#    else
                asm volatile("s_and_saveexec_b64 %1, %3\n\t"
                   "global_atomic_add_f32_x4 %0, %2, %0, off offset:%4 glc\n\t"
                   "s_mov_b64 exec, %1"
       : "+v"(atomic_values[j]), "=&s"(saved_exec), "+v"(atomic_address)
       : "s"(atomic_mask), "n"(j*64) : "exec", "memory");
#    endif
            }
            // All native atomic return registers must be complete before reuse.
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#    pragma unroll
            for (int j = 0; j < NC; j++) asm volatile("" ::"v"(atomic_values[j]), "v"(atomic_address) : "memory");
        } else if constexpr (COLUMN_ATOMICS) {
            saf_floatx4 atomic_returns[NC], atomic_values[NC];
            uint64_t atomic_addresses[NC];
            const uint64_t atomic_mask = __ballot(key >= 0 && key < Tkv);
            // Cache each P/dS fragment once. Scatter each completed column while
            // computing the next, preserving the per-output FP32 accumulation order.
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa[HG], da[HG];
#    pragma unroll
            for (int s = 0; s < HG; s++) {
                du_load_matrix_sync(pa[s], sm + s * 16, PLDM);
                du_load_matrix_sync(da[s], sm + TILE + s * 16, PLDM);
            }
#    pragma unroll
            for (int j = 0; j < NC; j++) {
                DUFragment<accumulator, 16, 16, 16, float> acc;
                du_fill_fragment(acc, 0.f);
#    pragma unroll
                for (int s = 0; s < HG; s++) {
                    du_mma_sync(acc, pa[s], dd[s][j], acc);
                    du_mma_sync(acc, da[s], qq[s][j], acc);
                }
                atomic_values[j] = {acc.x[0], acc.x[1], acc.x[2], acc.x[3]};
                atomic_addresses[j] =
                    (uint64_t)dkvf + ((uint64_t)(uint32_t)key * D + (dc0 + j) * 16 + 4 * g) * sizeof(float);
                // Integer address arithmetic remains defined for masked invalid keys.
                // All VMEM operands stay live until the completion wait below.
                uint64_t saved_exec;
                // Keep C++ control flow uniform: no asynchronous return-value PHI
                // copies may execute before the final wait. Only the atomic is masked;
                // LDS fragment reads and MMAC execute with the original full-wave EXEC.
#    if defined(__gfx92a__)
                if ((atomic_mask >> (threadIdx.x & 63)) & 1u) {
                    auto* dst = reinterpret_cast<float*>(atomic_addresses[j]);
#        pragma unroll
                    for (int element = 0; element < 4; ++element)
                        atomic_returns[j][element] = atomicAdd(dst + element, atomic_values[j][element]);
                }
#    else
                asm volatile("s_and_saveexec_b64 %1, %4\n\t"
                   "global_atomic_add_f32_x4 %0, %2, %3, off glc\n\t"
                   "s_mov_b64 exec, %1"
       : "=&v"(atomic_returns[j]), "=&s"(saved_exec),
         "+v"(atomic_addresses[j]), "+v"(atomic_values[j])
       : "s"(atomic_mask) : "exec", "memory");
#    endif
            }
            // All native atomic return registers must be complete before reuse.
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#    pragma unroll
            for (int j = 0; j < NC; j++)
                asm volatile("" ::"v"(atomic_returns[j]), "v"(atomic_values[j]), "v"(atomic_addresses[j]) : "memory");
        } else {
            DUFragment<accumulator, 16, 16, 16, float> acc[NC];
#    pragma unroll
            for (int j = 0; j < NC; j++) du_fill_fragment(acc[j], 0.f);
#    pragma unroll
            for (int s = 0; s < HG; s++) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa, da;
                du_load_matrix_sync(pa, sm + s * 16, PLDM);
                du_load_matrix_sync(da, sm + TILE + s * 16, PLDM);
#    pragma unroll
                for (int j = 0; j < NC; j++) {
                    du_mma_sync(acc[j], pa, dd[s][j], acc[j]);
                    du_mma_sync(acc[j], da, qq[s][j], acc[j]);
                }
            }

            // Preserve every asynchronous physical return until the full completion wait.
            // Uniform C++ flow avoids compiler-generated return-value PHI copies.
            saf_floatx4 atomic_values[NC];
            uint64_t atomic_address = (uint64_t)dkvf + ((uint64_t)(uint32_t)key * D + dc0 * 16 + 4 * g) * sizeof(float);
#    pragma unroll
            for (int j = 0; j < NC; j++) {
                atomic_values[j]    = {acc[j].x[0], acc[j].x[1], acc[j].x[2], acc[j].x[3]};
                const uint64_t mask = __ballot(key >= 0 && key < Tkv && (D % (64 * NC) == 0 || (dc0 + j) * 16 < D));
                uint64_t saved_exec;
#    if defined(__gfx92a__)
                if ((mask >> (threadIdx.x & 63)) & 1u) {
                    auto* dst = reinterpret_cast<float*>(atomic_address + (j * 64));
#        pragma unroll
                    for (int element = 0; element < 4; ++element)
                        atomic_values[j][element] = atomicAdd(dst + element, atomic_values[j][element]);
                }
#    else
                asm volatile("s_and_saveexec_b64 %1, %3\n\t"
                "global_atomic_add_f32_x4 %0, %2, %0, off offset:%4 glc\n\t"
                "s_mov_b64 exec, %1"
    : "+v"(atomic_values[j]), "=&s"(saved_exec), "+v"(atomic_address)
    : "s"(mask), "n"(j*64) : "exec", "memory");
#    endif
            }
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#    pragma unroll
            for (int j = 0; j < NC; j++) asm volatile("" ::"v"(atomic_values[j]), "v"(atomic_address) : "memory");
        }
        __syncthreads();
    }
    __threadfence();
    __syncthreads();
    __shared__ int prev;
    if (threadIdx.x == 0) prev = atomicAdd(done, 1);
    __syncthreads();
    saf_multi_cast_swizzled(done, dkvf, dkv, Tkv, D, T * gridDim.y, prev);
}

template<bool ASCENDING = false, bool WINDOW_FIRST = false>
__device__ __forceinline__ void sparse_dkv_grouped2_ordered_body(const bf16* q, const bf16* dout, const uint32_t* pdl,
                                                                 float* dkv_float, bf16* dkv, int* done,
                                                                 const int* guard) {
    const bool accepted = WINDOW_FIRST ? !(guard[0] & (1 << 29))
                          : ASCENDING  ? !(guard[0] & (1 << 30))
                                       : (guard[0] & ~((1 << 30) | (1 << 29))) == 2;
    if (!accepted || (int64_t)guard[1] * 4 < (int64_t)4096 * 1152) return;
    constexpr int T = 4096, H = 64, D = 512, K = 1152, S = 5120, PLD = 68, PT = 16 * PLD;
    const int qb = ((int)blockIdx.x / 2) * 2, cb = ((int)blockIdx.x % 2) * 256;
    const int lane = threadIdx.x & 63, r = lane & 15, g = lane >> 4;
    const int warp    = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int maxcomp = (qb + 2) / 4, first = max(0, qb - 127), union_count = maxcomp + (qb + 2 - first);
    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> qcache[2][4][4], dcache[2][4][4];
#    pragma unroll
    for (int qi = 0; qi < 2; qi++) {
#    pragma unroll
        for (int hg = 0; hg < 4; hg++) {
#    pragma unroll
            for (int dc = 0; dc < 4; dc++) {
#    pragma unroll
                for (int e = 0; e < 4; e++) {
                    const size_t off = ((size_t)(qb + qi) * H + hg * 16 + g * 4 + e) * D + cb + warp * 64 + dc * 16 + r;
                    qcache[qi][hg][dc].x[e] = ((const hbf16*)q)[off];
                    dcache[qi][hg][dc].x[e] = ((const hbf16*)dout)[off];
                }
            }
// Issue four Q/dO fragment pairs before constraining their uses.
// Preserve all source values, fragment layout and MMAC order.
#    pragma unroll
            for (int dc = 0; dc < 4; dc++) {
                asm volatile("" ::"v"(*(const uint64_t*)&qcache[qi][hg][dc].x[0]),
                             "v"(*(const uint64_t*)&dcache[qi][hg][dc].x[0])
                             : "memory");
            }
        }
    }
    extern __shared__ hbf16 pd[];
    saf_u4e pref[2];
    auto prefetch_pd = [&](int pos) {
        const int load_slot = pos + (int)threadIdx.x / 16, head = ((int)threadIdx.x % 16) * 4;
        const int load_key = load_slot < maxcomp ? T + load_slot : first + load_slot - maxcomp;
#    pragma unroll
        for (int qi = 0; qi < 2; qi++) {
            const int qt = qb + qi, nc = (qt + 1) / 4, window = min(qt + 1, 128), wf = qt + 1 - window;
            const bool is_comp = load_key >= T;
            const bool valid =
                load_slot < union_count && (is_comp ? load_key < T + nc : load_key >= wf && load_key <= qt);
            int source   = is_comp ? load_key - T : 1024 + load_key - wf;
            const int li = source & 255, seg = source >> 8, full = nc / 256, rem = nc % 256;
            const int physical =
                WINDOW_FIRST ? (is_comp ? window + load_key - T : load_key - wf)
                : ASCENDING  ? (is_comp ? load_key - T : nc + load_key - wf)
                             : full * li + min(li, rem) + min(li, window) + (seg == 4 ? full + (li < rem) : seg);
            const uint64_t mask = __ballot(valid);
            uint64_t address    = (uint64_t)(pdl + ((size_t)qt * K + (valid ? physical : 0)) * H + head);
            pref[qi]            = (saf_u4e){0, 0, 0, 0};
            uint64_t saved_exec;
            // Same global-load opcode/cache flags as saf_nt_load_u4's verified ISA.
            // Wait explicitly at the LDS commit, keeping this payload live across MMAC.
            asm volatile("s_and_saveexec_b64 %1, %3\n\t"
                         "global_load_dwordx4 %0, %2, off glc slc\n\t"
                         "s_mov_b64 exec, %1"
                : "+v"(pref[qi]),"=&s"(saved_exec)
                : "v"(address),"s"(mask):"exec","memory");
        }
    };
    prefetch_pd(0);
    for (int pos = 0; pos < union_count; pos += 16) {
        DUFragment<accumulator, 16, 16, 16, float> acc[4];
        du_fill_fragment(acc[0], 0.f);
        du_fill_fragment(acc[1], 0.f);
        du_fill_fragment(acc[2], 0.f);
        du_fill_fragment(acc[3], 0.f);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        const int head = ((int)threadIdx.x % 16) * 4;
#    pragma unroll
        for (int qi = 0; qi < 2; qi++) {
            const saf_u4e packed = pref[qi];
            const int row        = (int)threadIdx.x / 16;
            uint32_t* pp         = (uint32_t*)(pd + qi * 2 * PT + row * PLD + head);
            uint32_t* dd         = (uint32_t*)(pd + qi * 2 * PT + PT + row * PLD + head);
            pp[0]                = (packed.x & 65535) | (packed.y << 16);
            pp[1]                = (packed.z & 65535) | (packed.w << 16);
            dd[0]                = (packed.x >> 16) | (packed.y & 0xffff0000);
            dd[1]                = (packed.z >> 16) | (packed.w & 0xffff0000);
        }
        __syncthreads();
        if (pos + 16 < union_count) prefetch_pd(pos + 16);
#    if defined(__gfx938__)
        // Both queries own every key in common interior tiles. Check membership
        // on the boundary tiles where applying an absent 0 * NaN would be wrong.
        const auto accumulate = [&](auto check_membership) {
#        pragma unroll
            for (int qi = 0; qi < 2; qi++) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa[4], da[4];
#        pragma unroll
                for (int hg = 0; hg < 4; hg++) {
                    du_load_matrix_sync(pa[hg], pd + qi * 2 * PT + hg * 16, PLD);
                    du_load_matrix_sync(da[hg], pd + qi * 2 * PT + PT + hg * 16, PLD);
                }
                const int slot = pos + r, key = slot < maxcomp ? T + slot : first + slot - maxcomp;
                const int qt = qb + qi, nc = (qt + 1) / 4, wf = max(0, qt - 127);
                const bool member = slot < union_count && (key >= T ? key < T + nc : key >= wf && key <= qt);
#        pragma unroll
                for (int dc = 0; dc < 4; dc++) {
                    auto value = acc[dc];
#        pragma unroll
                    for (int hg = 0; hg < 4; hg++) {
                        du_mma_sync(value, pa[hg], dcache[qi][hg][dc], value);
                        du_mma_sync(value, da[hg], qcache[qi][hg][dc], value);
                    }
                    // An absent query/key edge must not evaluate 0 * NaN into
                    // another query's contribution to the shared union row.
                    if (!decltype(check_membership)::value || member) acc[dc] = value;
                }
            }
        };
        const bool common_tile = pos + 16 <= (qb + 1) / 4 || (pos > maxcomp && pos + 16 < union_count);
        if (common_tile)
            accumulate(std::false_type{});
        else
            accumulate(std::true_type{});
#    else
#        pragma unroll
        for (int qi = 0; qi < 2; qi++) {
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa[4], da[4];
#        pragma unroll
            for (int hg = 0; hg < 4; hg++) {
                du_load_matrix_sync(pa[hg], pd + qi * 2 * PT + hg * 16, PLD);
                du_load_matrix_sync(da[hg], pd + qi * 2 * PT + PT + hg * 16, PLD);
            }
            const int slot = pos + r, key = slot < maxcomp ? T + slot : first + slot - maxcomp;
            const int qt = qb + qi, nc = (qt + 1) / 4, wf = max(0, qt - 127);
            const bool member = slot < union_count && (key >= T ? key < T + nc : key >= wf && key <= qt);
#        pragma unroll
            for (int dc = 0; dc < 4; dc++) {
                auto value = acc[dc];
#        pragma unroll
                for (int hg = 0; hg < 4; hg++) {
                    du_mma_sync(value, pa[hg], dcache[qi][hg][dc], value);
                    du_mma_sync(value, da[hg], qcache[qi][hg][dc], value);
                }
                // An absent query/key edge must not evaluate 0 * NaN into
                // another query's contribution to the shared union row.
                if (member) acc[dc] = value;
            }
        }
#    endif
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
        const int slot = pos + r, key = slot < maxcomp ? T + slot : first + slot - maxcomp;
        const uint64_t mask = __ballot(slot < union_count);
        uint64_t address    = (uint64_t)dkv_float + ((uint64_t)key * D + cb + warp * 64 + g * 4) * sizeof(float);
        saf_floatx4 values[4];
#    pragma unroll
        for (int dc = 0; dc < 4; dc++) {
            values[dc] = {acc[dc].x[0], acc[dc].x[1], acc[dc].x[2], acc[dc].x[3]};
            uint64_t saved_exec;
#    if defined(__gfx92a__)
            if ((mask >> (threadIdx.x & 63)) & 1u) {
                auto* dst = reinterpret_cast<float*>(address + (dc * 64));
#        pragma unroll
                for (int element = 0; element < 4; ++element) atomicAdd(dst + element, values[dc][element]);
            }
#    else
            asm volatile("s_and_saveexec_b64 %1, %3\n\t"
                         "global_atomic_add_f32_x4 %2, %0, off offset:%4\n\t"
                         "s_mov_b64 exec, %1"
                : "+v"(values[dc]),"=&s"(saved_exec),"+v"(address)
                : "s"(mask),"n"(dc*64):"exec","memory");
#    endif
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#    pragma unroll
        for (int dc = 0; dc < 4; dc++) asm volatile("" ::"v"(values[dc]), "v"(address) : "memory");
    }
    __threadfence();
    __syncthreads();
    __shared__ int previous;
    if (threadIdx.x == 0) previous = atomicAdd(done, 1);
    __syncthreads();
    saf_multi_cast_swizzled(done, dkv_float, dkv, S, D, 4096, previous);
}
#endif

// Mutually exclusive dKV paths share dynamic LDS and one physical launch.
// Canonical grouped2 uses only y=0; fallback uses the original (T,2) grid.
// All completion counts and original atomic waits remain inside their bodies.
__global__ __launch_bounds__(256, 1) void sparse_dkv_dispatch_compact64(const bf16* q, const bf16* dout,
                                                                        const uint32_t* pdl, const int* idx,
                                                                        const int* lengths, float* dkvf, bf16* dkv,
                                                                        int* done, const int* guard) {
// These helpers are device-only; the HIP host pass also parses this kernel.
#if FTRAIN_DSA_SUPPORTED_DEVICE
    const bool work         = (int64_t)guard[1] * 4 >= (int64_t)4096 * 1152;
    const bool ascending    = !(guard[0] & (1 << 30)) && work;
    const bool window_first = !(guard[0] & (1 << 29)) && work;
    const bool compact      = (guard[0] & ~((1 << 30) | (1 << 29))) == 2 && work;
    if (ascending || window_first || compact) {
        if (blockIdx.y == 0) {
            if (ascending)
                sparse_dkv_grouped2_ordered_body<true>(q, dout, pdl, dkvf, dkv, done, guard);
            else if (window_first)
                sparse_dkv_grouped2_ordered_body<false, true>(q, dout, pdl, dkvf, dkv, done, guard);
            else
                sparse_dkv_grouped2_ordered_body<false>(q, dout, pdl, dkvf, dkv, done, guard);
        }
    } else
        sparse_dkv_cached_dispatch_body<64, 4, 512, true, true, false>(
            q, dout, pdl, idx, lengths, dkvf, dkv, done, 4096, 64, 1152, 5120, guard, 512);
#endif
}

// Classify memory locality without changing any query's indices or values.
// At most two contiguous runs, stable addresses between adjacent rows, and
// sufficient total work. This check never merges queries, keys or gradients.
template<bool CLASSIFY_KEY_PACK = false>
__global__ void saf_classify_compact_only(const int* idx, const int* lens, int* guard, int T, int S, int K,
                                          float* dkv_zero, long long dkv_n) {
    // Zero the fp32 dKV accumulator as part of this launch.  Every backward path
    // already runs this kernel (or, for the non-fused paths, runs it harmlessly
    // with an unused guard), and the stores overlap the index reads below.  A
    // standalone torch fill of the same buffer measured ~70 us per call under the
    // 8-GPU training load because it is launch/latency bound.
    if (dkv_zero != nullptr) {
        const long long n4     = dkv_n >> 2;
        const long long stride = (long long)(gridDim.x * blockDim.x);
        float4* v4             = (float4*)dkv_zero;
        for (long long i = (long long)(blockIdx.x * blockDim.x + threadIdx.x); i < n4; i += stride)
            v4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        const long long base = n4 << 2;
        for (long long i = (long long)(blockIdx.x * blockDim.x + threadIdx.x); i < dkv_n - base; i += stride)
            dkv_zero[base + i] = 0.f;
    }
    // This helper is used only for explicit lengths, T4096/S5120/K1152.
    // For this exact shape, the original classifier rejects the whole call
    // when any row is not canonical. If all rows are canonical, row4095 has
    // more than two runs, so guard bit1 is necessarily set. Thus contiguous
    // and adjacent-row tests cannot change the selected dKV path here.
    const int lane       = (int)threadIdx.x & 63;
    const int wave       = __builtin_amdgcn_readfirstlane((int)threadIdx.x >> 6);
    const int t          = 4 * (int)blockIdx.x + wave;
    const int n          = max(0, min(K, lens[t]));
    const int compressed = min((t + 1) / 4, 1024), window = min(t + 1, 128), first = t + 1 - window;
    const int full = compressed / 256, rem = compressed % 256;
    int bad = n != compressed + window;
#if FTRAIN_DSA_SUPPORTED_DEVICE
    int ascending_bad = bad, window_bad = bad;
#endif
    // One wave validates one row. A 16-byte aligned vector covers four
    // consecutive physical indices; every logical tail element is still
    // masked. K1152 and the row stride are divisible by four.
    for (int pos = 0; pos < n; pos += 256) {
        const int k = pos + lane * 4;
        if (k < n) {
            const int4 packed   = *(const int4*)(idx + (size_t)t * K + k);
            const int values[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
            for (int j = 0; j < 4; j++)
                if (k + j < n) {
                    const int x = values[j];
                    int source;
#if FTRAIN_DSA_SUPPORTED_DEVICE
                    const int expected_ascending  = k + j < compressed ? T + k + j : first + k + j - compressed;
                    ascending_bad                |= x != expected_ascending;
                    const int expected_window     = k + j < window ? first + k + j : T + k + j - window;
                    window_bad                   |= x != expected_window;
#endif
                    if (x >= T && x < T + compressed)
                        source = x - T;
                    else if (x >= first && x <= t)
                        source = 1024 + x - first;
                    else {
                        source = 0;
                        bad    = 1;
                    }
                    const int ilane = source & 255, segment = source >> 8;
                    const int expected = full * ilane + min(ilane, rem) + min(ilane, window) +
                                         (segment == 4 ? full + (ilane < rem) : segment);
                    bad |= expected != k + j;
                }
        }
    }
    bad = __any(bad);
#if FTRAIN_DSA_SUPPORTED_DEVICE
    ascending_bad = __any(ascending_bad);
    window_bad    = __any(window_bad);
#endif
    // Every row still participates; no CTA-wide shared reduction or barrier.
    if (lane == 0) {
        const int flags = (bad ? 1 : 0) | (t == T - 1 ? 2 : 0)
#if FTRAIN_DSA_SUPPORTED_DEVICE
                          | (ascending_bad ? (1 << 30) : 0) | (window_bad ? (1 << 29) : 0)
#endif
            ;
        if (flags) atomicOr(guard, flags);
        if (t == 0) guard[1] = 4 * (1023 * 1024 / 2) + 1024 + 128 * 129 / 2 + (4096 - 128) * 128;
    }
}

template<bool CLASSIFY_KEY_PACK = false>
__global__ static void saf_classify_local_runs(const int* idx, const int* lens, int* guard, int T, int S, int K,
                                               float* dkv_zero, long long dkv_n) {
    // Zero the fp32 dKV accumulator as part of this launch.  Every backward path
    // already runs this kernel (or, for the non-fused paths, runs it harmlessly
    // with an unused guard), and the stores overlap the index reads below.  A
    // standalone torch fill of the same buffer measured ~70 us per call under the
    // 8-GPU training load because it is launch/latency bound.
    if (dkv_zero != nullptr) {
        const long long n4     = dkv_n >> 2;
        const long long stride = (long long)(gridDim.x * blockDim.x);
        float4* v4             = (float4*)dkv_zero;
        for (long long i = (long long)(blockIdx.x * blockDim.x + threadIdx.x); i < n4; i += stride)
            v4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        const long long base = n4 << 2;
        for (long long i = (long long)(blockIdx.x * blockDim.x + threadIdx.x); i < dkv_n - base; i += stride)
            dkv_zero[base + i] = 0.f;
    }
    int t = blockIdx.x, n = lens ? max(0, min(K, lens[t])) : K;
    int runs = 0, valid = 0, unstable = 0;
    // Recognize the exact existing 256-thread compactify order. This only
    // selects a kernel; indices, order, values and gradient ownership stay intact.
    const int compressed = min((t + 1) / 4, 1024), window = min(t + 1, 128), first = t + 1 - window;
    const bool compact_shape = lens && K == 1152 && T % 4 == 0 && T <= 4096 && S - T == T / 4;
    int compact_bad          = !(compact_shape && n == compressed + window);
    const int full = compressed / 256, rem = compressed % 256;
    for (int k = threadIdx.x; k < n; k += blockDim.x) {
        int x = idx[(size_t)t * K + k];
        if (compact_shape) {
            int source;
            if (x >= T && x < T + compressed)
                source = x - T;
            else if (x >= first && x <= t)
                source = 1024 + x - first;
            else {
                source      = 0;
                compact_bad = 1;
            }
            const int lane = source & 255, segment = source >> 8;
            const int expected =
                full * lane + min(lane, rem) + min(lane, window) + (segment == 4 ? full + (lane < rem) : segment);
            compact_bad |= expected != k;
        }
        if (x >= 0 && x < S) {
            valid++;
            if (t > 0) {
                int pn = lens ? max(0, min(K, lens[t - 1])) : K;
                int px = idx[(size_t)(t - 1) * K + k];
                if (k < pn && px >= 0 && px < S) unstable |= (x - px > 1 || px - x > 1);
            }
            int prev  = k ? idx[(size_t)t * K + k - 1] : -1;
            runs     += k == 0 || prev < 0 || prev >= S || x != prev + 1;
        }
    }
    for (int off = 32; off; off /= 2) {
        runs        += __shfl_down(runs, off);
        valid       += __shfl_down(valid, off);
        unstable    |= __shfl_down(unstable, off);
        compact_bad |= __shfl_down(compact_bad, off);
    }
    __shared__ int rr[4], vv[4], uu[4], bb[4];
    if ((threadIdx.x & 63) == 0) {
        rr[threadIdx.x >> 6] = runs;
        vv[threadIdx.x >> 6] = valid;
        uu[threadIdx.x >> 6] = unstable;
        bb[threadIdx.x >> 6] = compact_bad;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        runs                  = rr[0] + rr[1] + rr[2] + rr[3];
        valid                 = vv[0] + vv[1] + vv[2] + vv[3];
        const bool contiguous = runs <= 2 && !(uu[0] || uu[1] || uu[2] || uu[3]);
        const bool compact    = !(bb[0] || bb[1] || bb[2] || bb[3]);
        int flags             = !contiguous && !compact ? 1 : 0;
        // Exact-shape grouped2 ignores explicit indices after classification.
        // Every row must satisfy the compact mapping, including rows that also
        // look contiguous: OR-ing flags cannot distinguish a mixed whole call.
        // Reject the whole fused call if any such row violates that mapping.
        if (T == 4096 && compact_shape && !compact) flags |= 1;
        // Bit 0 rejects fusion; bit 1 retains the legacy accumulator layout.
        // Compactify order is valid for fusion but lacks adjacent-key coalescing.
        if constexpr (CLASSIFY_KEY_PACK) {
            if (!contiguous) flags |= 2;
        }
        if (flags) atomicOr(guard, flags);
        atomicAdd(guard + 1, valid);
    }
}

// Zeroing helper for the cold (non-fused2) backward launchers: they keep a
// separate launch because they have no classifier to fuse with.
__global__ static void saf_zero_f32(float* p, long long n) {
    const long long stride = (long long)(gridDim.x * blockDim.x);
    for (long long i = (long long)(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride) p[i] = 0.f;
}

// Small-D and mixed-dtype backward launchers.

// ---------------------------------------------------------------------------
// Single-kernel sparse_attn_bwd launcher: one grid-(T, nslab) kernel runs
// the dkv / dq pass AND the f32->bf16 dkv cast (last-block pattern), so the
// whole backward is exactly one kernel launch.
// dkv_float (T_kv x D f32), dsink and done_count must be zeroed by the
// caller on the stream.
// ---------------------------------------------------------------------------
// File-local launch check: observe each stage before a later HIP call can clear its error.
#define SPARSE_ATTN_BWD_CHECKED_LAUNCH(kernel, ...)                   \
    do {                                                              \
        hipLaunchKernelGGL(kernel, __VA_ARGS__);                      \
        const hipError_t launch_status = hipGetLastError();           \
        if (launch_status != hipSuccess) {                            \
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,                \
                         "bf16_sparse_attn_bwd %s launch failed: %s", \
                         #kernel,                                     \
                         hipGetErrorString(launch_status));           \
        }                                                             \
    } while (0)

template<int ND, int TOPK, bool COMPACT>
static bool launch_sparse_attn_bwd_fused(hipStream_t stream, const void* q, const void* kv, const void* out,
                                         const void* dout, const float* lse, const float* attn_sink,
                                         const int* topk_idxs, const int* topk_length, void* dq, float* dkv_float,
                                         float* dsink, void* dkv, int* done_count, int T, int H, int D, int D_v,
                                         int T_kv, int topk, float softmax_scale) {
    // H may be any value >= 1: partial 64-head slabs are masked per-lane.

    const int KLD = D + 8;
    // 16 staged keys x KLD bf16 + P^T / dl^T tiles (2 x 4 warps x 256 bf16)
    // + this row's topk indices.
    size_t shm = (size_t)16 * KLD * 2 + 2 * (size_t)4 * 256 * 2 + (size_t)topk * 4;
    SPARSE_ATTN_BWD_CHECKED_LAUNCH((saf_zero_f32), dim3(256), 256, 0, stream, dkv_float, (long long)T_kv * D);

    // One block per (query row, 64-head slab): H > 64 slabs run in parallel.
    dim3 grid(T, (H + SAF_HBLK - 1) / SAF_HBLK);
#define SAB_FUSED(NDV)                                                     \
    SPARSE_ATTN_BWD_CHECKED_LAUNCH((sparse_attn_bwd_fused_kernel<NDV, 0>), \
                                   grid,                                   \
                                   SAF_THREADS,                            \
                                   shm,                                    \
                                   stream,                                 \
                                   (const bf16*)q,                         \
                                   (const bf16*)kv,                        \
                                   (const bf16*)out,                       \
                                   (const bf16*)dout,                      \
                                   lse,                                    \
                                   attn_sink,                              \
                                   topk_idxs,                              \
                                   topk_length,                            \
                                   dkv_float,                              \
                                   dsink,                                  \
                                   (bf16*)dq,                              \
                                   (bf16*)dkv,                             \
                                   done_count,                             \
                                   T,                                      \
                                   H,                                      \
                                   D,                                      \
                                   T_kv,                                   \
                                   topk,                                   \
                                   softmax_scale)
#define SAB_FUSED_T(NDV, TOPK)                                                \
    SPARSE_ATTN_BWD_CHECKED_LAUNCH((sparse_attn_bwd_fused_kernel<NDV, TOPK>), \
                                   grid,                                      \
                                   SAF_THREADS,                               \
                                   shm,                                       \
                                   stream,                                    \
                                   (const bf16*)q,                            \
                                   (const bf16*)kv,                           \
                                   (const bf16*)out,                          \
                                   (const bf16*)dout,                         \
                                   lse,                                       \
                                   attn_sink,                                 \
                                   topk_idxs,                                 \
                                   topk_length,                               \
                                   dkv_float,                                 \
                                   dsink,                                     \
                                   (bf16*)dq,                                 \
                                   (bf16*)dkv,                                \
                                   done_count,                                \
                                   T,                                         \
                                   H,                                         \
                                   D,                                         \
                                   T_kv,                                      \
                                   topk,                                      \
                                   softmax_scale)
    if constexpr (COMPACT) {
        SPARSE_ATTN_BWD_CHECKED_LAUNCH((sparse_attn_bwd_fused_kernel<36, 0, true>),
                                       grid,
                                       SAF_THREADS,
                                       shm,
                                       stream,
                                       (const bf16*)q,
                                       (const bf16*)kv,
                                       (const bf16*)out,
                                       (const bf16*)dout,
                                       lse,
                                       attn_sink,
                                       topk_idxs,
                                       topk_length,
                                       dkv_float,
                                       dsink,
                                       (bf16*)dq,
                                       (bf16*)dkv,
                                       done_count,
                                       T,
                                       H,
                                       D,
                                       T_kv,
                                       topk,
                                       softmax_scale);
    } else {
        constexpr int K =
            TOPK == 64 || TOPK == 128 || TOPK == 256 || TOPK == 512 || TOPK == 1024 || TOPK == 2048 ? TOPK : 0;
        SAB_FUSED_T(ND, K);
    }
#undef SAB_FUSED
#undef SAB_FUSED_T

    return true;
}

static bool sparseAttnBwdOnGfx938() {
    // The calling thread's device, as the SDK reports it: read once a device.
    return ftrain::currentDevice().arch == "gfx938";
}

// Large-D backward workspace, stats, dQ and cached dKV launchers.

// ---------------------------------------------------------------------------
// Large-D sparse_attn_bwd launcher (fused2).  Hot D=512 shapes launch the
// stats and gradient phases separately; other shapes retain one grid-(T,
// nslab) launch. The caller allocates packed P/dl workspace (T, topk, H).
// ---------------------------------------------------------------------------
// Stream-ordered initializer for the register-fused path. The following
// compute launch observes all zeros; no grid-wide in-kernel barrier is needed.
__global__ static void saf_zero_register_fused(float* dkv, long long n, float* dsink, int H, int* counters) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    for (long long i = tid; i < n / 4; i += (long long)gridDim.x * blockDim.x)
        ((float4*)dkv)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (blockIdx.x == 0) {
        if (threadIdx.x < H) dsink[threadIdx.x] = 0.f;
        if (threadIdx.x < 4) counters[threadIdx.x] = 0;
    }
}

// Exact GPU-side padding contract. A single nonzero/NaN tail operand,
// nonzero LSE, non--inf sink, nonfinite KV or scale selects full H64 work.
// Nothing is inferred from TP, a sampled row, or a previous Graph replay.
__global__ static void saf_pack_padded_qd(const bf16* q, const bf16* dout, uint4* dst, const int* flag, int T) {
    if (flag[0]) return;
    const int t = blockIdx.x, lane = threadIdx.x & 63, hg = (threadIdx.x >> 6) & 1;
    const int h = hg * 16 + (lane >> 4) * 4;
    for (int coltile = (threadIdx.x >> 7); coltile < 36; coltile += 2) {
        const int col = coltile * 16 + (lane & 15);
        uint32_t qb[4], db[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
            qb[e] = q[((size_t)t * 64 + h + e) * 576 + col];
            db[e] = col < 512 ? dout[((size_t)t * 64 + h + e) * 512 + col] : 0;
        }
        dst[(((size_t)t * 36 + coltile) * 4 + hg) * 64 + lane] = {
            qb[0] | (qb[1] << 16), qb[2] | (qb[3] << 16), db[0] | (db[1] << 16), db[2] | (db[3] << 16)};
    }
}
// Cheap rejection for ordinary dense H64; acceptance still requires the
// complete per-call scan below, including every query and every Graph replay.
template<int Width>
__global__ static void saf_reject_dense_h64(const bf16* q, const float* sink, int* flag,
                                            const int* duplicate_only = nullptr, const int* nonfinite = nullptr) {
    if ((duplicate_only && !(*duplicate_only & 1)) || (nonfinite && (*nonfinite & 2))) {
        if (threadIdx.x == 0) *flag = 1;
        return;
    }
    unsigned bad = 0;
    if (threadIdx.x < 32) bad |= __float_as_uint(sink[32 + threadIdx.x]) != 0xff800000u;
    bad |= (q[32 * Width + threadIdx.x] & 0x7fff) != 0;
    if (__any(bad) && (threadIdx.x & 63) == 0) atomicOr(flag, 1);
}
template<int Width>
__global__ static void saf_check_padded_h32(const bf16* q, const bf16* out, const bf16* dout, const float* lse,
                                            const float* sink, int* flag, int T) {
    // Other CTAs can set the rejection flag with atomicOr during this scan.
    if (__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) return;
    const int t  = blockIdx.x;
    unsigned bad = 0;
    for (int i = threadIdx.x; i < 32 * Width / 8; i += blockDim.x) {
        const uint4 x  = ((const uint4*)q)[((size_t)t * 64 + 32) * Width / 8 + i];
        bad           |= (x.x | x.y | x.z | x.w) & 0x7fff7fff;
    }
    for (int i = threadIdx.x; i < 32 * 512 / 8; i += blockDim.x) {
        const uint4 x  = ((const uint4*)out)[((size_t)t * 64 + 32) * 512 / 8 + i];
        const uint4 y  = ((const uint4*)dout)[((size_t)t * 64 + 32) * 512 / 8 + i];
        bad           |= (x.x | x.y | x.z | x.w | y.x | y.y | y.z | y.w) & 0x7fff7fff;
    }
    if (threadIdx.x < 32) {
        bad |= (__float_as_uint(lse[(size_t)t * 64 + 32 + threadIdx.x]) & 0x7fffffff);
        bad |= __float_as_uint(sink[32 + threadIdx.x]) != 0xff800000u;
    }
    if (__any(bad) && (threadIdx.x & 63) == 0) atomicOr(flag, 1);
}
__global__ static void saf_check_finite_kv(const bf16* kv, int* flag, int n, float scale) {
    // Other CTAs can set the rejection flag with atomicOr during this scan.
    if (__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) return;
    unsigned bad = !isfinite(scale);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        bad |= (kv[i] & 0x7f80) == 0x7f80;
    if (__any(bad) && (threadIdx.x & 63) == 0) atomicOr(flag, 1);
}
// Only the duplicate-key fallback consumes flat H32 Q/dO operands.
__global__ static void saf_pack_padded_duplicates(const bf16* q, const bf16* dout, bf16* compact_q, bf16* compact_dout,
                                                  const int* padding, const int* duplicates) {
    if (*padding || (*duplicates & (1 << 28)) == 0) return;
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < 32 * 576 / 8; i += blockDim.x) {
        reinterpret_cast<uint4*>(compact_q)[size_t(t) * 32 * 576 / 8 + i] =
            reinterpret_cast<const uint4*>(q)[size_t(t) * 64 * 576 / 8 + i];
    }
    for (int i = threadIdx.x; i < 32 * 512 / 8; i += blockDim.x) {
        reinterpret_cast<uint4*>(compact_dout)[size_t(t) * 32 * 512 / 8 + i] =
            reinterpret_cast<const uint4*>(dout)[size_t(t) * 64 * 512 / 8 + i];
    }
}

__global__ static void saf_zero_padded_dq(bf16* dq, const int* padding) {
    if (*padding) return;
    for (int i = threadIdx.x; i < 32 * 576 / 8; i += blockDim.x) {
        reinterpret_cast<uint4*>(dq)[(size_t(blockIdx.x) * 64 + 32) * 576 / 8 + i] = make_uint4(0, 0, 0, 0);
    }
}

template<class Implementation, int ND, int HEADS, int TOPK, bool RAW, bool RAW_K>
static bool launch_sparse_attn_bwd_fused2(hipStream_t stream, const void* q, const void* kv, const void* out,
                                          const void* dout, const float* lse, const float* attn_sink,
                                          const int* topk_idxs, const int* topk_length, void* dq, float* dkv_float,
                                          float* dsink, void* dkv, int* done_count, void* pdl_ws, int T, int H, int D,
                                          int D_v, int T_kv, int topk, float softmax_scale) {
    // The workspace is zeroed here rather than by a separate fill kernel: every
    // path below accumulates into dkv_float, so this classifier launch is
    // unconditional (its guard is simply unused by the non-fused paths).
    {
        const long long dkv_n = (long long)T_kv * D;
        int* guard            = done_count + 1;
        if constexpr (Implementation::kGrouped || Implementation::kCompact) {
            // Initialize the two small buffers before the classifier atomics.
            SPARSE_ATTN_BWD_CHECKED_LAUNCH(
                saf_zero_register_fused, dim3(1), 256, 0, stream, dkv_float, 0LL, dsink, H, done_count);
        }
        if constexpr (Implementation::kRegisterFused) {
            const auto padded_dkv = ftrain::dsa::bf16SparseAttnBwdRegisterKvCapacity(T_kv) * D;
            SPARSE_ATTN_BWD_CHECKED_LAUNCH(
                saf_zero_register_fused, dim3(256), 256, 0, stream, dkv_float, padded_dkv, dsink, H, done_count);
        } else if constexpr (Implementation::kCompact) {
            SPARSE_ATTN_BWD_CHECKED_LAUNCH((saf_classify_compact_only<true>),
                                           dim3(T / 4),
                                           SAF_THREADS,
                                           0,
                                           stream,
                                           topk_idxs,
                                           topk_length,
                                           guard,
                                           T,
                                           T_kv,
                                           topk,
                                           dkv_float,
                                           dkv_n);
        } else if constexpr (ND == 36) {
            SPARSE_ATTN_BWD_CHECKED_LAUNCH((saf_classify_local_runs<false>),
                                           dim3(T),
                                           SAF_THREADS,
                                           0,
                                           stream,
                                           topk_idxs,
                                           topk_length,
                                           guard,
                                           T,
                                           T_kv,
                                           topk,
                                           dkv_float,
                                           dkv_n);
        } else {
            SPARSE_ATTN_BWD_CHECKED_LAUNCH((saf_classify_local_runs<true>),
                                           dim3(T),
                                           SAF_THREADS,
                                           0,
                                           stream,
                                           topk_idxs,
                                           topk_length,
                                           guard,
                                           T,
                                           T_kv,
                                           topk,
                                           dkv_float,
                                           dkv_n);
        }
    }
    // The preceding launch initializes the shared FP32 accumulator.
    // Short rows keep P/dS in registers across all gradient contractions.
    if constexpr (Implementation::kRegisterFused) {
#define FULL_REGS_LAUNCH(K, HEADS)                                                                   \
    SPARSE_ATTN_BWD_CHECKED_LAUNCH(                                                                  \
        (sparse_attn_bwd_full_regs_kernel<32, 16, K, 1, 5, false, 4, false, false, HEADS, true, 0>), \
        dim3(T, HEADS / 64),                                                                         \
        SAF_THREADS,                                                                                 \
        20480,                                                                                       \
        stream,                                                                                      \
        (const bf16*)q,                                                                              \
        (const bf16*)kv,                                                                             \
        (const bf16*)out,                                                                            \
        (const bf16*)dout,                                                                           \
        lse,                                                                                         \
        attn_sink,                                                                                   \
        topk_idxs,                                                                                   \
        topk_length,                                                                                 \
        dkv_float,                                                                                   \
        dsink,                                                                                       \
        (uint32_t*)pdl_ws,                                                                           \
        (bf16*)dq,                                                                                   \
        (bf16*)dkv,                                                                                  \
        done_count,                                                                                  \
        T,                                                                                           \
        H,                                                                                           \
        D,                                                                                           \
        T_kv,                                                                                        \
        topk,                                                                                        \
        softmax_scale,                                                                               \
        nullptr)
        if constexpr (HEADS == 64) {
            if constexpr (TOPK == 128) {
                FULL_REGS_LAUNCH(128, 64);
            } else {
                FULL_REGS_LAUNCH(160, 64);
            }
        } else {
            if constexpr (TOPK == 128) {
                FULL_REGS_LAUNCH(128, 128);
            } else {
                FULL_REGS_LAUNCH(160, 128);
            }
        }
#undef FULL_REGS_LAUNCH

        return true;
    }
    // topk*4 bytes of the 64 KiB LDS budget hold the preloaded index row.
    // 8192 keys leave the P/dS tiles and the attribute limit comfortable;
    // larger rows (only synthetic single-query workspaces) keep the per-tile
    // global fetch.
    // Reserve the original K-row capacity so the stats index cache keeps
    // its existing offset. Phase 1 now packs K rows with stride D+4;
    // the legacy combined phases still use D+24.
    const int KLD1 = D + 24;
    // One region is shared by the pass-1 K rows / aliased P/dl tiles and
    // the pass-2 dl/K regions (see the kernel prologue).  A full 16-row
    // tile uses 17152 bytes for D=512 and avoids partial MMAC tiles.
    const int ch_ = 16;
    size_t shm    = (size_t)ch_ * KLD1 * 2;
    // The dkv phase aliases five P/dl chunk pairs over the pass-1 K region.
    // 21120 B still permits three resident blocks in a 64 KiB LDS/CU.
    const size_t dkv_shm = (size_t)5 * 2 * 16 * 66 * 2;
    if (shm < dkv_shm) shm = dkv_shm;
    // Keep the common allocation at the phase-2 requirement.  Phase 1 has a
    // smaller K-only footprint, so it uses stats_shm directly.
    // Match CACHE_STATS_INDEX in the constant-TOPK phase-1 specializations.
    // Runtime K, long training rows and D576 keep the existing LDS budget.
    constexpr bool csa2_cached_shape = ND == 32 && HEADS == 64 && Implementation::kCached &&
                                       !Implementation::kGlobalIndices && !Implementation::kLocalFusion;
    const bool csa2_cached_gfx938 = csa2_cached_shape && topk == 640 && sparseAttnBwdOnGfx938();
    // The gfx936 source path uses VGPR staging before LDS for overlapping H64/K640 stats.
    const bool csa2_cached_gfx936 = csa2_cached_shape && topk == 640 && !csa2_cached_gfx938 &&
                                    ftrain::dsa::sparseAttnBwdCsaLowMemoryShape(T, H, D, D_v, T_kv, topk) &&
                                    (ftrain::currentDevice().arch == "gfx936");
    const bool csa2_cached = csa2_cached_gfx938 || csa2_cached_gfx936;
    const bool cache_stats_index =
        ND == 32 && (TOPK == 128 || TOPK == 160 || TOPK == 512 || TOPK == 1024 || csa2_cached);
    const size_t stats_shm = (size_t)ch_ * KLD1 * 2 + (cache_stats_index ? (size_t)topk * sizeof(int) : 0);

    dim3 grid(T, (H + SAF_HBLK - 1) / SAF_HBLK);
    // Split phase 2 uses one dKV role and one role per dQ slice.
    dim3 grid_split16(T, (H + SAF_HBLK - 1) / SAF_HBLK, 3);
#define SAB2_LAUNCH(NDV, NDSV)                                                    \
    SPARSE_ATTN_BWD_CHECKED_LAUNCH((sparse_attn_bwd_fused2_kernel<NDV, NDSV, 0>), \
                                   grid,                                          \
                                   SAF_THREADS,                                   \
                                   shm,                                           \
                                   stream,                                        \
                                   (const bf16*)q,                                \
                                   (const bf16*)kv,                               \
                                   (const bf16*)out,                              \
                                   (const bf16*)dout,                             \
                                   lse,                                           \
                                   attn_sink,                                     \
                                   topk_idxs,                                     \
                                   topk_length,                                   \
                                   dkv_float,                                     \
                                   dsink,                                         \
                                   (uint32_t*)pdl_ws,                             \
                                   (bf16*)dq,                                     \
                                   (bf16*)dkv,                                    \
                                   done_count,                                    \
                                   T,                                             \
                                   H,                                             \
                                   D,                                             \
                                   T_kv,                                          \
                                   topk,                                          \
                                   softmax_scale)
#define SAB2_LAUNCH_T(NDV, NDSV, TOPK)                                               \
    SPARSE_ATTN_BWD_CHECKED_LAUNCH((sparse_attn_bwd_fused2_kernel<NDV, NDSV, TOPK>), \
                                   grid,                                             \
                                   SAF_THREADS,                                      \
                                   shm,                                              \
                                   stream,                                           \
                                   (const bf16*)q,                                   \
                                   (const bf16*)kv,                                  \
                                   (const bf16*)out,                                 \
                                   (const bf16*)dout,                                \
                                   lse,                                              \
                                   attn_sink,                                        \
                                   topk_idxs,                                        \
                                   topk_length,                                      \
                                   dkv_float,                                        \
                                   dsink,                                            \
                                   (uint32_t*)pdl_ws,                                \
                                   (bf16*)dq,                                        \
                                   (bf16*)dkv,                                       \
                                   done_count,                                       \
                                   T,                                                \
                                   H,                                                \
                                   D,                                                \
                                   T_kv,                                             \
                                   topk,                                             \
                                   softmax_scale)
#define SAB2_LAUNCH_PHASE_H(NDV, NDSV, TOPKV, PHASEV, HV)                                                            \
    do {                                                                                                             \
        {                                                                                                            \
            const hipError_t status = hipFuncSetAttribute(                                                           \
                (const void*)sparse_attn_bwd_fused2_kernel<NDV, NDSV, TOPKV, PHASEV, 5, false, 4, false, false, HV>, \
                hipFuncAttributeMaxDynamicSharedMemorySize,                                                          \
                (int)stats_shm);                                                                                     \
            if (status != hipSuccess) {                                                                              \
                FTRAIN_THROW(                                                                                        \
                    FTRAIN_STATUS_INTERNAL_ERROR, "hipFuncSetAttribute failed: %s", hipGetErrorString(status));      \
            }                                                                                                        \
        }                                                                                                            \
        SPARSE_ATTN_BWD_CHECKED_LAUNCH(                                                                              \
            (sparse_attn_bwd_fused2_kernel<NDV, NDSV, TOPKV, PHASEV, 5, false, 4, false, false, HV>),                \
            grid,                                                                                                    \
            SAF_THREADS,                                                                                             \
            stats_shm,                                                                                               \
            stream,                                                                                                  \
            (const bf16*)q,                                                                                          \
            (const bf16*)kv,                                                                                         \
            (const bf16*)out,                                                                                        \
            (const bf16*)dout,                                                                                       \
            lse,                                                                                                     \
            attn_sink,                                                                                               \
            topk_idxs,                                                                                               \
            topk_length,                                                                                             \
            dkv_float,                                                                                               \
            dsink,                                                                                                   \
            (uint32_t*)pdl_ws,                                                                                       \
            (bf16*)dq,                                                                                               \
            (bf16*)dkv,                                                                                              \
            done_count,                                                                                              \
            T,                                                                                                       \
            H,                                                                                                       \
            (NDV == 36 && PHASEV == 1 ? D_v : D),                                                                    \
            T_kv,                                                                                                    \
            topk,                                                                                                    \
            softmax_scale);                                                                                          \
    } while (0)
#define SAB2_LAUNCH_PHASE(NDV, NDSV, TOPKV, PHASEV)             \
    do {                                                        \
        if constexpr ((PHASEV) == 1 && HEADS == 64) {           \
            SAB2_LAUNCH_PHASE_H(NDV, NDSV, TOPKV, PHASEV, 64);  \
        } else if constexpr ((PHASEV) == 1 && HEADS == 128) {   \
            SAB2_LAUNCH_PHASE_H(NDV, NDSV, TOPKV, PHASEV, 128); \
        } else {                                                \
            SAB2_LAUNCH_PHASE_H(NDV, NDSV, TOPKV, PHASEV, 0);   \
        }                                                       \
    } while (0)
    // GLM latent attention keeps 576 Q/K channels and 512 value channels.
    // Full-width values use the general contraction below; these kernels
    // omit the nonexistent value columns while retaining all Q/K gradients.
    if constexpr (Implementation::kCompactValues) {
        if constexpr (Implementation::kCached || Implementation::kCachedLowMemory) {
            if constexpr (Implementation::kPadded) {
                {
                    const hipError_t status = hipMemsetAsync(done_count + 3, 0, sizeof(int), stream);
                    if (status != hipSuccess) {
                        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                                     "bf16_sparse_attn_bwd HIP call failed: %s",
                                     hipGetErrorString(status));
                    }
                }
                SPARSE_ATTN_BWD_CHECKED_LAUNCH(
                    (saf_reject_dense_h64<576>), dim3(1), 256, 0, stream, (const bf16*)q, attn_sink, done_count + 3);
                SPARSE_ATTN_BWD_CHECKED_LAUNCH((saf_check_padded_h32<576>),
                                               dim3(T),
                                               256,
                                               0,
                                               stream,
                                               (const bf16*)q,
                                               (const bf16*)out,
                                               (const bf16*)dout,
                                               lse,
                                               attn_sink,
                                               done_count + 3,
                                               T);
                SPARSE_ATTN_BWD_CHECKED_LAUNCH(saf_check_finite_kv,
                                               dim3(128),
                                               256,
                                               0,
                                               stream,
                                               (const bf16*)kv,
                                               done_count + 3,
                                               T_kv * D,
                                               softmax_scale);
                // Keep all heads and keys, but reuse the workspace across two
                // query batches. dKV/dsink accumulate across both batches;
                // dQ writes disjoint output rows. Stream order protects reuse.
                // Split at 2048 so 32-query consumer groups retain their layout.
                constexpr int batch_count = Implementation::kCachedLowMemory ? 2 : 1;
                for (int batch = 0; batch < batch_count; ++batch) {
                    const int begin    = batch * 2048;
                    const int rows     = Implementation::kCachedLowMemory ? (batch == 0 ? 2048 : T - begin) : T;
                    const bf16* qb     = (const bf16*)q + (size_t)begin * H * D;
                    const bf16* ob     = (const bf16*)out + (size_t)begin * H * D_v;
                    const bf16* db     = (const bf16*)dout + (size_t)begin * H * D_v;
                    bf16* dqb          = (bf16*)dq + (size_t)begin * H * D;
                    const float* lb    = lse + (size_t)begin * H;
                    const int* ib      = topk_idxs + (size_t)begin * topk;
                    const int* lengths = topk_length ? topk_length + begin : nullptr;
                    // The guarded H32 kernels read the original stride-64
                    // tensors. Only the duplicate fallback needs compact copies.
                    bf16* cq = reinterpret_cast<bf16*>((uint32_t*)pdl_ws + (size_t)rows * topk * 32);
                    bf16* cd = cq + (size_t)rows * 32 * D;
                    SPARSE_ATTN_BWD_CHECKED_LAUNCH(
                        (sparse_attn_bwd_fused2_kernel<36, 9, TOPK, 1, 5, false, 4, false, false, 32, false, 16>),
                        dim3(rows, 1),
                        SAF_THREADS,
                        stats_shm,
                        stream,
                        qb,
                        (const bf16*)kv,
                        ob,
                        db,
                        lb,
                        attn_sink,
                        ib,
                        lengths,
                        dkv_float,
                        dsink,
                        (uint32_t*)pdl_ws,
                        dqb,
                        (bf16*)dkv,
                        done_count,
                        rows,
                        32,
                        D_v,
                        T_kv,
                        topk,
                        softmax_scale,
                        done_count + 3);
                    int* inv32 = (int*)((uint32_t*)pdl_ws + (size_t)rows * topk * 64);
                    ftrain::dsa::bf16SparseAttnBwdZeroWorkspace(stream, inv32, size_t(rows) * T_kv * sizeof(int));
                    {
                        const hipError_t status = hipMemsetAsync(done_count + 1, 0, sizeof(int), stream);
                        if (status != hipSuccess) {
                            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                                         "bf16_sparse_attn_bwd HIP call failed: %s",
                                         hipGetErrorString(status));
                        }
                    }
                    SPARSE_ATTN_BWD_CHECKED_LAUNCH((stage130_build_inverse<true, 32, TOPK>),
                                                   dim3(rows),
                                                   256,
                                                   0,
                                                   stream,
                                                   ib,
                                                   lengths,
                                                   inv32,
                                                   done_count + 1,
                                                   rows);
                    SPARSE_ATTN_BWD_CHECKED_LAUNCH(saf_pack_padded_qd,
                                                   dim3(rows),
                                                   256,
                                                   0,
                                                   stream,
                                                   qb,
                                                   db,
                                                   (uint4*)(inv32 + (size_t)rows * 4096),
                                                   done_count + 3,
                                                   rows);
                    SPARSE_ATTN_BWD_CHECKED_LAUNCH((sparse_dkv_key_shared<768, 6, 32, true, 32, TOPK>),
                                                   dim3(43, (rows + 31) / 32),
                                                   768,
                                                   13824,
                                                   stream,
                                                   (const uint32_t*)pdl_ws,
                                                   inv32,
                                                   done_count + 1,
                                                   dkv_float,
                                                   rows);
                    SPARSE_ATTN_BWD_CHECKED_LAUNCH(saf_pack_padded_duplicates,
                                                   dim3(rows),
                                                   256,
                                                   0,
                                                   stream,
                                                   qb,
                                                   db,
                                                   cq,
                                                   cd,
                                                   done_count + 3,
                                                   done_count + 1);
                    SPARSE_ATTN_BWD_CHECKED_LAUNCH((sparse_dkv_cached_kernel<32, 9, 576, true, true, false, true, 32>),
                                                   dim3(rows, 1),
                                                   SAF_THREADS,
                                                   (size_t)(2 * 16 * saf_dkv_ldm<32, 576> * 2) + (size_t)topk * 4,
                                                   stream,
                                                   cq,
                                                   cd,
                                                   (const uint32_t*)pdl_ws,
                                                   ib,
                                                   lengths,
                                                   dkv_float,
                                                   (bf16*)dkv,
                                                   done_count,
                                                   rows,
                                                   32,
                                                   topk,
                                                   T_kv,
                                                   done_count + 1,
                                                   D_v);
                    SPARSE_ATTN_BWD_CHECKED_LAUNCH(
                        (sparse_attn_bwd_fused2_kernel<36, 16, TOPK, 4, 5, true, 4, true, true, 32, false, 16>),
                        dim3(rows, 1, 3),
                        256,
                        8448,
                        stream,
                        cq,
                        (const bf16*)kv,
                        ob,
                        db,
                        lb,
                        attn_sink,
                        ib,
                        lengths,
                        dkv_float,
                        dsink,
                        (uint32_t*)pdl_ws,
                        dqb,
                        (bf16*)dkv,
                        done_count,
                        rows,
                        32,
                        D,
                        T_kv,
                        topk,
                        softmax_scale,
                        done_count + 3);
                    SPARSE_ATTN_BWD_CHECKED_LAUNCH(saf_zero_padded_dq, dim3(rows), 256, 0, stream, dqb, done_count + 3);
                    int* inverse                 = (int*)((uint32_t*)pdl_ws + (size_t)rows * topk * H);
                    const auto build_h64_inverse = [&] {
                        SPARSE_ATTN_BWD_CHECKED_LAUNCH((stage130_build_inverse<true, 64, TOPK>),
                                                       dim3(rows),
                                                       256,
                                                       0,
                                                       stream,
                                                       ib,
                                                       lengths,
                                                       inverse,
                                                       done_count + 1,
                                                       rows);
                    };
                    const auto launch_h64_stats = [&](auto direct_stats, auto wave_pack, const bf16* stats_kv) {
                        constexpr bool DirectGlmStats      = decltype(direct_stats)::value;
                        constexpr bool WavePackGlmOperands = decltype(wave_pack)::value;
                        SPARSE_ATTN_BWD_CHECKED_LAUNCH((sparse_attn_bwd_fused2_kernel<36,
                                                                                      9,
                                                                                      TOPK,
                                                                                      1,
                                                                                      11,
                                                                                      false,
                                                                                      4,
                                                                                      false,
                                                                                      false,
                                                                                      64,
                                                                                      true,
                                                                                      5,
                                                                                      false,
                                                                                      false,
                                                                                      false,
                                                                                      false,
                                                                                      true,
                                                                                      false,
                                                                                      false,
                                                                                      false,
                                                                                      false,
                                                                                      DirectGlmStats,
                                                                                      false,
                                                                                      WavePackGlmOperands>),
                                                       dim3(rows, 1),
                                                       SAF_THREADS,
                                                       stats_shm,
                                                       stream,
                                                       qb,
                                                       stats_kv,
                                                       ob,
                                                       db,
                                                       lb,
                                                       attn_sink,
                                                       ib,
                                                       lengths,
                                                       dkv_float,
                                                       dsink,
                                                       (uint32_t*)pdl_ws,
                                                       dqb,
                                                       (bf16*)dkv,
                                                       done_count,
                                                       rows,
                                                       H,
                                                       D_v,
                                                       T_kv,
                                                       topk,
                                                       softmax_scale,
                                                       done_count + 3);
                    };
                    bool snapshot_stats = false;
                    if constexpr (!Implementation::kCachedLowMemory && TOPK == 2048) {
                        snapshot_stats = rows == 4096 && T_kv == 4096 && lengths && sparseAttnBwdOnGfx938();
                        if (snapshot_stats) {
                            // The H32 branch has finished using the inverse on this stream.
                            // H64 stats writes P/dS and packed Q/dO outside the inverse.
                            constexpr size_t kv_bytes = size_t(4096) * 576 * sizeof(bf16);
                            static_assert(kv_bytes <= size_t(4096) * 4096 * sizeof(int));
                            const hipError_t status =
                                hipMemcpyAsync(inverse, kv, kv_bytes, hipMemcpyDeviceToDevice, stream);
                            if (status != hipSuccess)
                                FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                                             "GLM H64 stats KV snapshot: %s",
                                             hipGetErrorString(status));
                            launch_h64_stats(
                                std::true_type{}, std::false_type{}, reinterpret_cast<const bf16*>(inverse));
                            ftrain::dsa::bf16SparseAttnBwdZeroWorkspace(stream, inverse, kv_bytes);
                            build_h64_inverse();
                        }
                    }
                    if (!snapshot_stats) {
                        build_h64_inverse();
                        if constexpr (__clang_major__ < 22 && !Implementation::kCachedLowMemory && TOPK == 2048) {
                            if (rows == 4096 && T_kv == 4096 && lengths && (ftrain::currentDevice().arch == "gfx936")) {
                                launch_h64_stats(std::false_type{}, std::true_type{}, (const bf16*)kv);
                            } else {
                                launch_h64_stats(std::false_type{}, std::false_type{}, (const bf16*)kv);
                            }
                        } else {
                            launch_h64_stats(std::false_type{}, std::false_type{}, (const bf16*)kv);
                        }
                    }
                    const auto launch_h64_dkv = [&](auto cache_inverse) {
                        constexpr bool CacheInverse = decltype(cache_inverse)::value;
                        constexpr int workspace     = 26112 + (CacheInverse ? 32 * 96 * sizeof(uint16_t) : 0);
                        SPARSE_ATTN_BWD_CHECKED_LAUNCH(
                            (sparse_dkv_key_shared<768, 6, 32, true, 64, TOPK, CacheInverse>),
                            dim3(43, (rows + 31) / 32),
                            768,
                            workspace,
                            stream,
                            (const uint32_t*)pdl_ws,
                            inverse,
                            done_count + 1,
                            dkv_float,
                            rows);
                    };
                    if constexpr (__clang_major__ < 22 && !Implementation::kCachedLowMemory && TOPK == 2048) {
                        if (rows == 4096 && T_kv == 4096 && lengths && (ftrain::currentDevice().arch == "gfx936")) {
                            launch_h64_dkv(std::true_type{});
                        } else {
                            launch_h64_dkv(std::false_type{});
                        }
                    } else {
                        launch_h64_dkv(std::false_type{});
                    }
                    // Duplicate indices are checked separately in each batch;
                    // the cached fallback accumulates into the same FP32 dKV.
                    SPARSE_ATTN_BWD_CHECKED_LAUNCH((sparse_dkv_cached_kernel<64, 9, 576, true, true, false, true, 64>),
                                                   dim3(rows, 1),
                                                   SAF_THREADS,
                                                   (size_t)(2 * 16 * saf_dkv_ldm<64, 576> * 2) + (size_t)topk * 4,
                                                   stream,
                                                   qb,
                                                   db,
                                                   (const uint32_t*)pdl_ws,
                                                   ib,
                                                   lengths,
                                                   dkv_float,
                                                   (bf16*)dkv,
                                                   done_count,
                                                   rows,
                                                   H,
                                                   topk,
                                                   T_kv,
                                                   done_count + 1,
                                                   D_v);
                    const bool separate_rope = sparseAttnBwdOnGfx938();
                    const auto launch_h64_dq = [&](auto batch_signal) {
                        constexpr bool BatchGlmDqSignal = decltype(batch_signal)::value;
                        SPARSE_ATTN_BWD_CHECKED_LAUNCH((sparse_attn_bwd_fused2_kernel<36,
                                                                                      8,
                                                                                      TOPK,
                                                                                      4,
                                                                                      7,
                                                                                      true,
                                                                                      4,
                                                                                      true,
                                                                                      true,
                                                                                      64,
                                                                                      false,
                                                                                      5,
                                                                                      false,
                                                                                      false,
                                                                                      false,
                                                                                      false,
                                                                                      true,
                                                                                      false,
                                                                                      false,
                                                                                      false,
                                                                                      false,
                                                                                      false,
                                                                                      BatchGlmDqSignal>),
                                                       dim3(rows, 1, separate_rope ? 3 : 4),
                                                       256,
                                                       separate_rope ? 8448 : 4352,
                                                       stream,
                                                       qb,
                                                       (const bf16*)kv,
                                                       ob,
                                                       db,
                                                       lb,
                                                       attn_sink,
                                                       ib,
                                                       lengths,
                                                       dkv_float,
                                                       dsink,
                                                       (uint32_t*)pdl_ws,
                                                       dqb,
                                                       (bf16*)dkv,
                                                       done_count,
                                                       rows,
                                                       H,
                                                       D,
                                                       T_kv,
                                                       topk,
                                                       softmax_scale,
                                                       done_count + 3);
                    };
                    if constexpr (__clang_major__ >= 22 && !Implementation::kCachedLowMemory && TOPK == 2048) {
                        if (rows == 4096 && T_kv == 4096 && D_v == 512 && lengths && !separate_rope &&
                            (ftrain::currentDevice().arch == "gfx936")) {
                            launch_h64_dq(std::true_type{});
                        } else {
                            launch_h64_dq(std::false_type{});
                        }
                    } else {
                        launch_h64_dq(std::false_type{});
                    }
                }
                SPARSE_ATTN_BWD_CHECKED_LAUNCH(
                    sparse_dkv_cast_no_gridwait_kernel, dim3(128), 256, 0, stream, dkv_float, (bf16*)dkv, T_kv, D);

                return true;
            }
            if constexpr (Implementation::kGlmPair) {
                SAB2_LAUNCH_PHASE_H(36, 9, 2048, 1, 32);
            } else {
                SAB2_LAUNCH_PHASE(36, 9, 0, 1);
            }

#define GLM_DKV(HC)                                                                                        \
    do {                                                                                                   \
        if constexpr (!Implementation::kGlobalIndices) {                                                   \
            SPARSE_ATTN_BWD_CHECKED_LAUNCH((sparse_dkv_cached_kernel<HC, 3, 576, true, true>),             \
                                           dim3(T, 3),                                                     \
                                           SAF_THREADS,                                                    \
                                           (size_t)(2 * 16 * saf_dkv_ldm<HC, 576> * 2) + (size_t)topk * 4, \
                                           stream,                                                         \
                                           (const bf16*)q,                                                 \
                                           (const bf16*)dout,                                              \
                                           (const uint32_t*)pdl_ws,                                        \
                                           topk_idxs,                                                      \
                                           topk_length,                                                    \
                                           dkv_float,                                                      \
                                           (bf16*)dkv,                                                     \
                                           done_count,                                                     \
                                           T,                                                              \
                                           H,                                                              \
                                           topk,                                                           \
                                           T_kv,                                                           \
                                           nullptr,                                                        \
                                           D_v);                                                           \
        } else {                                                                                           \
            SPARSE_ATTN_BWD_CHECKED_LAUNCH((sparse_dkv_cached_kernel<HC, 3, 576, true, false>),            \
                                           dim3(T, 3),                                                     \
                                           SAF_THREADS,                                                    \
                                           (size_t)(2 * 16 * saf_dkv_ldm<HC, 576> * 2),                    \
                                           stream,                                                         \
                                           (const bf16*)q,                                                 \
                                           (const bf16*)dout,                                              \
                                           (const uint32_t*)pdl_ws,                                        \
                                           topk_idxs,                                                      \
                                           topk_length,                                                    \
                                           dkv_float,                                                      \
                                           (bf16*)dkv,                                                     \
                                           done_count,                                                     \
                                           T,                                                              \
                                           H,                                                              \
                                           topk,                                                           \
                                           T_kv,                                                           \
                                           nullptr,                                                        \
                                           D_v);                                                           \
        }                                                                                                  \
    } while (0)
            // This GLM branch is guarded by H in {8, 16, 32, 64, 128}.
            if constexpr (HEADS == 8 || HEADS == 16) {
                GLM_DKV(16);
            } else if constexpr (HEADS == 32) {
                if constexpr (Implementation::kGlmPair) {
                    SPARSE_ATTN_BWD_CHECKED_LAUNCH(sparse_dkv_glm_pair,
                                                   dim3((T + 1) / 2),
                                                   SAF_THREADS,
                                                   0,
                                                   stream,
                                                   (const bf16*)q,
                                                   (const bf16*)dout,
                                                   (const uint32_t*)pdl_ws,
                                                   topk_idxs,
                                                   topk_length,
                                                   dkv_float,
                                                   (bf16*)dkv,
                                                   done_count,
                                                   T,
                                                   topk,
                                                   T_kv,
                                                   D_v);
                } else {
                    GLM_DKV(32);
                }
            } else if constexpr (HEADS == 64) {
                // Retain all 576 Q/dO columns in one CTA only when the
                // current indices have verified locality. The classifier
                // reruns inside Graph replay; dense random input keeps NC=3.
                if constexpr (Implementation::kGlmLocal) {
                    int* guard           = done_count + 1;  // launched at the top of this launcher
                    const size_t dkv_shm = 2 * 16 * saf_dkv_ldm<64, 576> * 2 + (size_t)topk * 4;
                    SPARSE_ATTN_BWD_CHECKED_LAUNCH((sparse_dkv_cached_kernel<64, 9, 576, true, true, true>),
                                                   dim3(T, 1),
                                                   SAF_THREADS,
                                                   dkv_shm,
                                                   stream,
                                                   (const bf16*)q,
                                                   (const bf16*)dout,
                                                   (const uint32_t*)pdl_ws,
                                                   topk_idxs,
                                                   topk_length,
                                                   dkv_float,
                                                   (bf16*)dkv,
                                                   done_count,
                                                   T,
                                                   H,
                                                   topk,
                                                   T_kv,
                                                   guard,
                                                   D_v);
                    SPARSE_ATTN_BWD_CHECKED_LAUNCH((sparse_dkv_cached_kernel<64, 3, 576, true, true, true>),
                                                   dim3(T, 3),
                                                   SAF_THREADS,
                                                   dkv_shm,
                                                   stream,
                                                   (const bf16*)q,
                                                   (const bf16*)dout,
                                                   (const uint32_t*)pdl_ws,
                                                   topk_idxs,
                                                   topk_length,
                                                   dkv_float,
                                                   (bf16*)dkv,
                                                   done_count,
                                                   T,
                                                   H,
                                                   topk,
                                                   T_kv,
                                                   guard,
                                                   D_v);
                } else {
                    GLM_DKV(64);
                }
            } else {
                GLM_DKV(128);
            }
#undef GLM_DKV

#define GLM_DQ_IMPL(WAVES, RAW, RAWK)                                                                        \
    SPARSE_ATTN_BWD_CHECKED_LAUNCH((sparse_attn_bwd_fused2_kernel<36, 16, 0, 4, 5, true, WAVES, RAW, RAWK>), \
                                   dim3(T, 1, 3),                                                            \
                                   (WAVES) * 64,                                                             \
                                   8448,                                                                     \
                                   stream,                                                                   \
                                   (const bf16*)q,                                                           \
                                   (const bf16*)kv,                                                          \
                                   (const bf16*)out,                                                         \
                                   (const bf16*)dout,                                                        \
                                   lse,                                                                      \
                                   attn_sink,                                                                \
                                   topk_idxs,                                                                \
                                   topk_length,                                                              \
                                   dkv_float,                                                                \
                                   dsink,                                                                    \
                                   (uint32_t*)pdl_ws,                                                        \
                                   (bf16*)dq,                                                                \
                                   (bf16*)dkv,                                                               \
                                   done_count,                                                               \
                                   T,                                                                        \
                                   H,                                                                        \
                                   D,                                                                        \
                                   T_kv,                                                                     \
                                   topk,                                                                     \
                                   softmax_scale)
#define GLM_DQ_PICK_K(WAVES, RAW)              \
    do {                                       \
        if constexpr ((WAVES) == 4 && RAW_K) { \
            GLM_DQ_IMPL(WAVES, RAW, true);     \
        } else {                               \
            GLM_DQ_IMPL(WAVES, RAW, false);    \
        }                                      \
    } while (0)
#define GLM_DQ(WAVES)                    \
    do {                                 \
        if constexpr (RAW) {             \
            GLM_DQ_PICK_K(WAVES, true);  \
        } else {                         \
            GLM_DQ_PICK_K(WAVES, false); \
        }                                \
    } while (0)
            if constexpr (Implementation::kGlmPair) {
                SPARSE_ATTN_BWD_CHECKED_LAUNCH((sparse_attn_bwd_fused2_kernel<36, 16, 2048, 4, 5, true, 4, true, true>),
                                               dim3(T, 1, 3),
                                               256,
                                               8448,
                                               stream,
                                               (const bf16*)q,
                                               (const bf16*)kv,
                                               (const bf16*)out,
                                               (const bf16*)dout,
                                               lse,
                                               attn_sink,
                                               topk_idxs,
                                               topk_length,
                                               dkv_float,
                                               dsink,
                                               (uint32_t*)pdl_ws,
                                               (bf16*)dq,
                                               (bf16*)dkv,
                                               done_count,
                                               T,
                                               H,
                                               D,
                                               T_kv,
                                               topk,
                                               softmax_scale);
            } else if constexpr (HEADS == 128) {
                GLM_DQ(8);
            } else {
                GLM_DQ(4);
            }
#undef GLM_DQ
#undef GLM_DQ_PICK_K
#undef GLM_DQ_IMPL

            return true;
        }
    }
    // Keep D=512 on split stats/gradients across top-K boundaries.
    // TOPK=0 handles tails and arbitrary runtime K (including 640); it
    // uses the same cached gradient kernels as the named specializations.
    // The ratio-128 training path has 32 compressed keys plus a 128-key
    // window. For sufficiently many queries, cached dQ/dKV also beat the
    // combined kernel below K=256; all three phases support runtime tails.
    if constexpr (Implementation::kSplit || Implementation::kCached || Implementation::kCachedLowMemory) {
        constexpr bool sab2_cached = Implementation::kCached || Implementation::kCachedLowMemory;
#define SAB2_P2_LAUNCH(NDSV, TOPKV, SHMV, GV, GRIDV)                                                            \
    do {                                                                                                        \
        {                                                                                                       \
            const hipError_t status =                                                                           \
                hipFuncSetAttribute((const void*)sparse_attn_bwd_fused2_kernel<32, NDSV, TOPKV, 2, GV, true>,   \
                                    hipFuncAttributeMaxDynamicSharedMemorySize,                                 \
                                    (int)(SHMV));                                                               \
            if (status != hipSuccess) {                                                                         \
                FTRAIN_THROW(                                                                                   \
                    FTRAIN_STATUS_INTERNAL_ERROR, "hipFuncSetAttribute failed: %s", hipGetErrorString(status)); \
            }                                                                                                   \
        }                                                                                                       \
        SPARSE_ATTN_BWD_CHECKED_LAUNCH((sparse_attn_bwd_fused2_kernel<32, NDSV, TOPKV, 2, GV, true>),           \
                                       GRIDV,                                                                   \
                                       SAF_THREADS,                                                             \
                                       (size_t)(SHMV),                                                          \
                                       stream,                                                                  \
                                       (const bf16*)q,                                                          \
                                       (const bf16*)kv,                                                         \
                                       (const bf16*)out,                                                        \
                                       (const bf16*)dout,                                                       \
                                       lse,                                                                     \
                                       attn_sink,                                                               \
                                       topk_idxs,                                                               \
                                       topk_length,                                                             \
                                       dkv_float,                                                               \
                                       dsink,                                                                   \
                                       (uint32_t*)pdl_ws,                                                       \
                                       (bf16*)dq,                                                               \
                                       (bf16*)dkv,                                                              \
                                       done_count,                                                              \
                                       T,                                                                       \
                                       H,                                                                       \
                                       D,                                                                       \
                                       T_kv,                                                                    \
                                       topk,                                                                    \
                                       softmax_scale);                                                          \
    } while (0)
#define SAB2_P2_RUN(TOPKV) SAB2_P2_LAUNCH(16, TOPKV, shm, 5, grid_split16)
// Cached dKV and dQ use separate kernels so their register and LDS
// budgets are independent. NDS16 dQ needs only its 8,448-byte K slab.
#define SAB2_CACHED_DKV(HC, PREFETCH, IDXLDS, PREFETCH_H64)                                                         \
    do {                                                                                                            \
        /* P/dS tiles + the preloaded top-k index row (topk int32). */                                              \
        const int cached_shm = 2 * 16 * saf_dkv_ldm<HC, 512> * 2 + ((IDXLDS) ? topk * 4 : 0);                       \
        {                                                                                                           \
            const hipError_t status = hipFuncSetAttribute(                                                          \
                (const void*)sparse_dkv_cached_kernel<HC, 4, 512, PREFETCH, IDXLDS, false, false, 0, PREFETCH_H64>, \
                hipFuncAttributeMaxDynamicSharedMemorySize,                                                         \
                cached_shm);                                                                                        \
            if (status != hipSuccess) {                                                                             \
                FTRAIN_THROW(                                                                                       \
                    FTRAIN_STATUS_INTERNAL_ERROR, "hipFuncSetAttribute failed: %s", hipGetErrorString(status));     \
            }                                                                                                       \
        }                                                                                                           \
        SPARSE_ATTN_BWD_CHECKED_LAUNCH(                                                                             \
            (sparse_dkv_cached_kernel<HC, 4, 512, PREFETCH, IDXLDS, false, false, 0, PREFETCH_H64>),                \
            dim3(T, 2),                                                                                             \
            SAF_THREADS,                                                                                            \
            cached_shm,                                                                                             \
            stream,                                                                                                 \
            (const bf16*)q,                                                                                         \
            (const bf16*)dout,                                                                                      \
            (const uint32_t*)pdl_ws,                                                                                \
            topk_idxs,                                                                                              \
            topk_length,                                                                                            \
            dkv_float,                                                                                              \
            (bf16*)dkv,                                                                                             \
            done_count,                                                                                             \
            T,                                                                                                      \
            H,                                                                                                      \
            topk,                                                                                                   \
            T_kv);                                                                                                  \
    } while (0)
#define SAB2_CACHED_DKV_PICK(HC, PREFETCH)               \
    do {                                                 \
        if constexpr (!Implementation::kGlobalIndices) { \
            SAB2_CACHED_DKV(HC, PREFETCH, true, false);  \
        } else {                                         \
            SAB2_CACHED_DKV(HC, PREFETCH, false, false); \
        }                                                \
    } while (0)
#define SAB2_CACHED_DQ_IMPL(TOPKV, WAVES, RAW, RAWK)                                                                 \
    do {                                                                                                             \
        const size_t dq_shm = 8448 + (((WAVES) == 8 && topk <= SAF_DQ_INDEX_MAX_TOPK) ? (size_t)topk * 4 : 0);       \
        {                                                                                                            \
            const hipError_t status = hipFuncSetAttribute(                                                           \
                (const void*)sparse_attn_bwd_fused2_kernel<32, 16, TOPKV, 4, 5, true, WAVES, RAW, RAWK>,             \
                hipFuncAttributeMaxDynamicSharedMemorySize,                                                          \
                (int)dq_shm);                                                                                        \
            if (status != hipSuccess) {                                                                              \
                FTRAIN_THROW(                                                                                        \
                    FTRAIN_STATUS_INTERNAL_ERROR, "hipFuncSetAttribute failed: %s", hipGetErrorString(status));      \
            }                                                                                                        \
        }                                                                                                            \
        SPARSE_ATTN_BWD_CHECKED_LAUNCH((sparse_attn_bwd_fused2_kernel<32, 16, TOPKV, 4, 5, true, WAVES, RAW, RAWK>), \
                                       dim3(T, (H + (WAVES) * 16 - 1) / ((WAVES) * 16), 2),                          \
                                       (WAVES) * 64,                                                                 \
                                       dq_shm,                                                                       \
                                       stream,                                                                       \
                                       (const bf16*)q,                                                               \
                                       (const bf16*)kv,                                                              \
                                       (const bf16*)out,                                                             \
                                       (const bf16*)dout,                                                            \
                                       lse,                                                                          \
                                       attn_sink,                                                                    \
                                       topk_idxs,                                                                    \
                                       topk_length,                                                                  \
                                       dkv_float,                                                                    \
                                       dsink,                                                                        \
                                       (uint32_t*)pdl_ws,                                                            \
                                       (bf16*)dq,                                                                    \
                                       (bf16*)dkv,                                                                   \
                                       done_count,                                                                   \
                                       T,                                                                            \
                                       H,                                                                            \
                                       D,                                                                            \
                                       T_kv,                                                                         \
                                       topk,                                                                         \
                                       softmax_scale);                                                               \
    } while (0)
#define SAB2_CACHED_DQ_PICK_K(TOPKV, WAVES, RAW)           \
    do {                                                   \
        if constexpr ((WAVES) == 4 && RAW_K) {             \
            SAB2_CACHED_DQ_IMPL(TOPKV, WAVES, RAW, true);  \
        } else {                                           \
            SAB2_CACHED_DQ_IMPL(TOPKV, WAVES, RAW, false); \
        }                                                  \
    } while (0)
#define SAB2_CACHED_DQ(TOPKV, WAVES)                    \
    do {                                                \
        if constexpr (TOPKV > 0) {                      \
            SAB2_CACHED_DQ_PICK_K(TOPKV, WAVES, true);  \
        } else if constexpr (RAW) {                     \
            SAB2_CACHED_DQ_PICK_K(TOPKV, WAVES, true);  \
        } else {                                        \
            SAB2_CACHED_DQ_PICK_K(TOPKV, WAVES, false); \
        }                                               \
    } while (0)
#define SAB2_P2_CACHED(TOPKV)                                                  \
    do {                                                                       \
        if constexpr (HEADS == 128) {                                          \
            /* Short traversals cannot amortize prefetch register pressure. */ \
            if constexpr (!Implementation::kNoPrefetch) {                      \
                SAB2_CACHED_DKV_PICK(128, true);                               \
            } else {                                                           \
                SAB2_CACHED_DKV_PICK(128, false);                              \
            }                                                                  \
        } else {                                                               \
            SAB2_CACHED_DKV_PICK(64, true);                                    \
        }                                                                      \
                                                                               \
        if constexpr (HEADS == 128) {                                          \
            SAB2_CACHED_DQ(TOPKV, 8);                                          \
        } else {                                                               \
            SAB2_CACHED_DQ(TOPKV, 4);                                          \
        }                                                                      \
    } while (0)
#define SAB2_P2_DISPATCH(TOPKV)    \
    do {                           \
        if constexpr (sab2_cached) \
            SAB2_P2_CACHED(TOPKV); \
        else                       \
            SAB2_P2_RUN(TOPKV);    \
    } while (0)
        // Fusion reuses Q/dO within each query. The GPU verifies index locality
        // on every invocation, including graph replay. It
        // chooses one whole-call path; it never combines different queries.
#define SAB2_LOCAL_FUSION(TOPKV)                                                                           \
    do {                                                                                                   \
        int* guard = done_count + 1; /* launched at the top of this launcher */                            \
        if constexpr (Implementation::kGrouped) {                                                          \
            SPARSE_ATTN_BWD_CHECKED_LAUNCH(                                                                \
                (sparse_attn_bwd_fused2_kernel<32, 8, TOPKV, 1, 5, false, 4, false, false, 64, false, 3>), \
                dim3(T, 1),                                                                                \
                SAF_THREADS,                                                                               \
                64 * 68 * 4 + ((TOPKV) > 0 && (TOPKV) <= 1024 ? topk * 4 : 0),                             \
                stream,                                                                                    \
                (const bf16*)q,                                                                            \
                (const bf16*)kv,                                                                           \
                (const bf16*)out,                                                                          \
                (const bf16*)dout,                                                                         \
                lse,                                                                                       \
                attn_sink,                                                                                 \
                topk_idxs,                                                                                 \
                topk_length,                                                                               \
                dkv_float,                                                                                 \
                dsink,                                                                                     \
                (uint32_t*)pdl_ws,                                                                         \
                nullptr,                                                                                   \
                (bf16*)dkv,                                                                                \
                done_count,                                                                                \
                T,                                                                                         \
                H,                                                                                         \
                D,                                                                                         \
                T_kv,                                                                                      \
                topk,                                                                                      \
                softmax_scale,                                                                             \
                guard);                                                                                    \
            SPARSE_ATTN_BWD_CHECKED_LAUNCH(sparse_dkv_grouped2_compact,                                    \
                                           dim3(T),                                                        \
                                           256,                                                            \
                                           0,                                                              \
                                           stream,                                                         \
                                           (const bf16*)q,                                                 \
                                           (const bf16*)dout,                                              \
                                           (const uint32_t*)pdl_ws,                                        \
                                           dkv_float,                                                      \
                                           (bf16*)dkv,                                                     \
                                           done_count,                                                     \
                                           guard);                                                         \
        } else {                                                                                           \
            SPARSE_ATTN_BWD_CHECKED_LAUNCH(                                                                \
                (sparse_attn_bwd_fused2_kernel<32, 8, TOPKV, 1, 5, false, 4, false, false, 64, true, 1>),  \
                dim3(T, 1),                                                                                \
                SAF_THREADS,                                                                               \
                64 * 68 * 4 + ((TOPKV) > 0 && (TOPKV) <= 1024 ? topk * 4 : 0),                             \
                stream,                                                                                    \
                (const bf16*)q,                                                                            \
                (const bf16*)kv,                                                                           \
                (const bf16*)out,                                                                          \
                (const bf16*)dout,                                                                         \
                lse,                                                                                       \
                attn_sink,                                                                                 \
                topk_idxs,                                                                                 \
                topk_length,                                                                               \
                dkv_float,                                                                                 \
                dsink,                                                                                     \
                (uint32_t*)pdl_ws,                                                                         \
                nullptr,                                                                                   \
                (bf16*)dkv,                                                                                \
                done_count,                                                                                \
                T,                                                                                         \
                H,                                                                                         \
                D,                                                                                         \
                T_kv,                                                                                      \
                topk,                                                                                      \
                softmax_scale,                                                                             \
                guard);                                                                                    \
        }                                                                                                  \
        if constexpr (Implementation::kKeyPacked) {                                                        \
            SPARSE_ATTN_BWD_CHECKED_LAUNCH(                                                                \
                (sparse_attn_bwd_fused2_kernel<32, 8, TOPKV, 1, 5, false, 4, false, false, 64, true, 2>),  \
                dim3(T, 1),                                                                                \
                SAF_THREADS,                                                                               \
                64 * 68 * 4 + ((TOPKV) > 0 && (TOPKV) <= 1024 ? topk * 4 : 0),                             \
                stream,                                                                                    \
                (const bf16*)q,                                                                            \
                (const bf16*)kv,                                                                           \
                (const bf16*)out,                                                                          \
                (const bf16*)dout,                                                                         \
                lse,                                                                                       \
                attn_sink,                                                                                 \
                topk_idxs,                                                                                 \
                topk_length,                                                                               \
                dkv_float,                                                                                 \
                dsink,                                                                                     \
                (uint32_t*)pdl_ws,                                                                         \
                nullptr,                                                                                   \
                (bf16*)dkv,                                                                                \
                done_count,                                                                                \
                T,                                                                                         \
                H,                                                                                         \
                D,                                                                                         \
                T_kv,                                                                                      \
                topk,                                                                                      \
                softmax_scale,                                                                             \
                guard);                                                                                    \
        }                                                                                                  \
        SPARSE_ATTN_BWD_CHECKED_LAUNCH(                                                                    \
            (sparse_attn_bwd_fused2_kernel<32, 8, TOPKV, 1, 5, false, 4, false, false, 64, false, -1>),    \
            dim3(T, 1),                                                                                    \
            SAF_THREADS,                                                                                   \
            16 * (D + 24) * 2 + ((TOPKV) > 0 && (TOPKV) <= 1024 ? topk * 4 : 0),                           \
            stream,                                                                                        \
            (const bf16*)q,                                                                                \
            (const bf16*)kv,                                                                               \
            (const bf16*)out,                                                                              \
            (const bf16*)dout,                                                                             \
            lse,                                                                                           \
            attn_sink,                                                                                     \
            topk_idxs,                                                                                     \
            topk_length,                                                                                   \
            nullptr,                                                                                       \
            dsink,                                                                                         \
            (uint32_t*)pdl_ws,                                                                             \
            nullptr,                                                                                       \
            nullptr,                                                                                       \
            nullptr,                                                                                       \
            T,                                                                                             \
            H,                                                                                             \
            D,                                                                                             \
            T_kv,                                                                                          \
            topk,                                                                                          \
            softmax_scale,                                                                                 \
            guard);                                                                                        \
        SPARSE_ATTN_BWD_CHECKED_LAUNCH(                                                                    \
            (sparse_dkv_cached_kernel<64, 4, 512, true, true, true, false, 0, (TOPKV) == 1024>),           \
            dim3(T, 2),                                                                                    \
            SAF_THREADS,                                                                                   \
            2 * 16 * 66 * 2 + topk * 4,                                                                    \
            stream,                                                                                        \
            (const bf16*)q,                                                                                \
            (const bf16*)dout,                                                                             \
            (const uint32_t*)pdl_ws,                                                                       \
            topk_idxs,                                                                                     \
            topk_length,                                                                                   \
            dkv_float,                                                                                     \
            (bf16*)dkv,                                                                                    \
            done_count,                                                                                    \
            T,                                                                                             \
            H,                                                                                             \
            topk,                                                                                          \
            T_kv,                                                                                          \
            guard);                                                                                        \
                                                                                                           \
        SAB2_CACHED_DQ(TOPKV, 4);                                                                          \
    } while (0)
        // With explicit lengths in the exact grouped2 shape, the strict
        // classifier accepts fusion only if every row has canonical compact
        // order. Canonical row4095 necessarily sets bit1 (not contiguous), so
        // the key-packed guard2 path is impossible. Run one common stats pass
        // for both accepted compact input and arbitrary fallback input.
        // Grouped2 and guarded cached-dKV still select the correct whole-call
        // path on device, including after dynamic Graph input changes.
        if constexpr (Implementation::kCompact) {
            int* guard = done_count + 1;
            SPARSE_ATTN_BWD_CHECKED_LAUNCH(
                (sparse_attn_bwd_fused2_kernel<32, 8, 1152, 1, 5, false, 4, false, false, 64, false, 4>),
                dim3(T, 1),
                SAF_THREADS,
                64 * 68 * 4,
                stream,
                (const bf16*)q,
                (const bf16*)kv,
                (const bf16*)out,
                (const bf16*)dout,
                lse,
                attn_sink,
                topk_idxs,
                topk_length,
                dkv_float,
                dsink,
                (uint32_t*)pdl_ws,
                nullptr,
                (bf16*)dkv,
                done_count,
                T,
                H,
                D,
                T_kv,
                topk,
                softmax_scale,
                guard);
            SPARSE_ATTN_BWD_CHECKED_LAUNCH(sparse_dkv_dispatch_compact64,
                                           dim3(T, 2),
                                           256,
                                           2 * 16 * 66 * 2 + topk * 4,
                                           stream,
                                           (const bf16*)q,
                                           (const bf16*)dout,
                                           (const uint32_t*)pdl_ws,
                                           topk_idxs,
                                           topk_length,
                                           dkv_float,
                                           (bf16*)dkv,
                                           done_count,
                                           guard);
            SAB2_CACHED_DQ(1152, 4);

            return true;
        }
        // TOPK specializes the physical index/workspace stride. Logical row
        // lengths remain runtime-clamped inside each phase, including empty
        // rows and partial tiles, so compact rows can use the same kernels.
        constexpr int K = TOPK == 128 || TOPK == 160 || TOPK == 512 || TOPK == 1024 || TOPK == 1152 ? TOPK : 0;
        if constexpr (Implementation::kLocalFusion) {
            SAB2_LOCAL_FUSION(K);
        } else {
            if constexpr (csa2_cached_shape) {
                if (csa2_cached) {
                    SAB2_LAUNCH_PHASE_H(32, 8, 640, 1, 64);
                    if (T >= 4096 && csa2_cached_gfx938) {
                        SAB2_CACHED_DKV(64, true, true, true);
                    } else {
                        SAB2_CACHED_DKV_PICK(64, true);
                    }
                    SAB2_CACHED_DQ(640, 4);
                    return true;
                }
            }
            SAB2_LAUNCH_PHASE(32, 8, K, 1);
            if (topk == 640) {
                SAB2_P2_DISPATCH(640);
            } else {
                SAB2_P2_DISPATCH(K);
            }
        }

        return true;
    }
#undef SAB2_LOCAL_FUSION
#undef SAB2_P2_RUN
#undef SAB2_CACHED_DKV
#undef SAB2_CACHED_DKV_PICK
#undef SAB2_CACHED_DQ
#undef SAB2_CACHED_DQ_PICK_K
#undef SAB2_CACHED_DQ_IMPL
#undef SAB2_P2_CACHED
#undef SAB2_P2_DISPATCH
#undef SAB2_P2_LAUNCH
#undef SAB2_LAUNCH_PHASE_H
#undef SAB2_LAUNCH_PHASE
    constexpr int K =
        TOPK == 64 || TOPK == 128 || TOPK == 256 || TOPK == 512 || TOPK == 1024 || TOPK == 2048 ? TOPK : 0;
    SAB2_LAUNCH_T(ND, ND / 4, K);
#undef SAB2_LAUNCH
#undef SAB2_LAUNCH_T

    return true;
}
#undef SPARSE_ATTN_BWD_CHECKED_LAUNCH

// Each block owns one query. Unique keys initialize slots in parallel.
// A repeated key triggers a complete fixed-order list build for that row.
template<bool CheckCausal, bool Restore = false, bool ProveC4 = false, bool TaggedLinks = false>
__device__ __forceinline__ void build_ordered_inverse_body(const int* indices, const int* lengths, int* inverse,
                                                           int* next, int S, int K, int* guard, int t) {
    const int limit  = lengths ? max(0, min(lengths[t], K)) : K;
    const size_t row = size_t(t) * K;
    int* heads       = inverse + size_t(t) * S;
    if constexpr (Restore) {
        for (int key = threadIdx.x; key < S; key += blockDim.x) heads[key] = 0;
        __syncthreads();
    }
    bool repeated = false, future_key = false, invalid_key = false;
    const bool check_prefix = CheckCausal && t < K;
    bool prefix_bad         = limit != t + 1;
    const int compressed = (t + 1) / 4, window = min(t + 1, 128);
    bool c4_bad = limit != compressed + window;
    for (int j = threadIdx.x; j < limit; j += blockDim.x) {
        const int key = indices[row + j];
        if (check_prefix) prefix_bad |= key != j || key >= S;
        if constexpr (ProveC4) {
            const int expected  = j < compressed ? 4096 + j : t + 1 - window + j - compressed;
            c4_bad             |= key != expected;
        }
        if (key < 0 || key >= S) {
            invalid_key = true;
            continue;
        }
        if constexpr (!TaggedLinks) next[row + j] = 0;
        repeated |= atomicCAS(heads + key, 0, j + 1) != 0;
        if constexpr (CheckCausal) future_key |= key > t;
    }
    if constexpr (CheckCausal) {
        unsigned invalid = __any(future_key) ? 1u : 0u;
        if (__any(invalid_key)) invalid |= 1u << 30;
        if (check_prefix && __any(prefix_bad)) invalid |= 2u << (t / 96);
        if (invalid && (threadIdx.x & 63) == 0) atomicOr(guard + 1, invalid);
    }
    if constexpr (ProveC4) {
        if (__any(c4_bad) && (threadIdx.x & 63) == 0) atomicOr(guard + 1, 1);
    }
    if (!__syncthreads_or(repeated)) return;
    for (int key = threadIdx.x; key < S; key += blockDim.x) heads[key] = 0;
    __syncthreads();
    if (threadIdx.x != 0) return;
    if (guard) atomicOr(guard, 1);
    for (int j = limit; j-- > 0;) {
        const int key = indices[row + j];
        if (key < 0 || key >= S) continue;
        const int link = heads[key];
        next[row + j]  = link;
        // A negative slot has another occurrence of the same key.
        heads[key] = TaggedLinks && link != 0 ? -(j + 1) : j + 1;
    }
}
__global__ void build_ordered_inverse(const int* indices, const int* lengths, int* inverse, int* next, int S, int K,
                                      int* guard) {
    build_ordered_inverse_body<false>(indices, lengths, inverse, next, S, K, guard, blockIdx.x);
}

__global__ void build_ordered_inverse_tagged(const int* indices, const int* lengths, int* inverse, int* next, int S,
                                             int K) {
    build_ordered_inverse_body<false, false, false, true>(indices, lengths, inverse, next, S, K, nullptr, blockIdx.x);
}

__global__ void build_ordered_inverse_c4(const int* indices, const int* lengths, int* inverse, int* next, int* guard) {
    build_ordered_inverse_body<false, false, true>(indices, lengths, inverse, next, 5120, 1152, guard, blockIdx.x);
}

__global__ void build_ordered_inverse_causal(const int* indices, const int* lengths, int* inverse, int* next, int S,
                                             int K, int* guard) {
    build_ordered_inverse_body<true>(indices, lengths, inverse, next, S, K, guard, blockIdx.x);
}

__global__ __launch_bounds__(256) void saf_restore_ordered_inverse(const int* indices, const int* lengths, int* inverse,
                                                                   int* next, int T, int S, int* guard) {
    if (*guard == 0) return;
    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        build_ordered_inverse_body<false, true>(indices, lengths, inverse, next, S, 2051, guard, t);
        __syncthreads();
    }
}

// The host selects this representation only when every tile row starts on
// a 32-bit boundary. Values are one-based positions in a <= 2051-slot row.
template<bool Tiled>
__device__ __forceinline__ size_t saf_compact_offset(int query, int key, int T, int S) {
    if constexpr (!Tiled) return size_t(query) * S + key;
    constexpr int Tile = 96;
    const int first    = key / Tile * Tile;
    const int width    = (min(Tile, S - first) + 3) & ~3;
    return size_t(first) * T + size_t(query) * width + (key - first);
}

__device__ __forceinline__ bool saf_try_insert_short(uint16_t* base, size_t offset, unsigned value) {
    auto* word           = reinterpret_cast<unsigned*>(base + (offset & ~size_t(1)));
    const unsigned shift = (offset & 1) * 16;
    const unsigned mask  = 0xffffu << shift;
    unsigned old         = atomicCAS(word, 0u, 0u);
    while (!(old & mask)) {
        const unsigned seen = atomicCAS(word, old, old | (value << shift));
        if (seen == old) return true;
        old = seen;
    }
    return false;
}

template<bool Tiled, bool PairQueries = false>
__global__ __launch_bounds__(PairQueries ? 512 : 256) void saf_build_compact_inverse(const int* indices,
                                                                                     const int* lengths,
                                                                                     uint16_t* inverse, int* guard,
                                                                                     int T, int S) {
#if defined(__gfx938__)
    constexpr int K = 2051, Threads = 256, Steps = (K + Threads - 1) / Threads;
    const int half  = PairQueries ? threadIdx.x / Threads : 0;
    const int query = PairQueries ? int(blockIdx.x) * 2 + half : int(blockIdx.x);
    const int limit = query < T ? max(0, min(lengths[query], K)) : 0;
    const int* row  = indices + size_t(min(query, T - 1)) * K;
    const int tid   = threadIdx.x % Threads;
    int keys[Steps];
    bool unordered = false, future = false;
    bool prefix_bad = limit != query + 1;
#    pragma unroll
    for (int step = 0; step < Steps; ++step) {
        const int slot = step * Threads + tid;
        const int key  = slot < limit ? row[slot] : -1;
        keys[step]     = key;
        int prior      = __shfl_up(key, 1, 64);
        if ((tid & 63) == 0 && slot > 0 && slot < limit) prior = row[slot - 1];
        if (slot < limit) unordered |= key < 0 || key >= S || (slot > 0 && prior >= key);
        future |= key >= 0 && key < S && key > query;
        if (query < K && slot < limit) prefix_bad |= key != slot || key >= S;
    }
    unsigned invalid = __any(future) ? 1u : 0u;
    if (query < K && __any(prefix_bad)) invalid |= 2u << (query / 96);
    if (invalid && (tid & 63) == 0) atomicOr(guard + 1, invalid);
    // The two halves can share a dword. If either row requires an
    // atomic write, both rows use atomics to that word.
    const bool check_duplicates = __syncthreads_or(unordered);
    if (check_duplicates && threadIdx.x == 0) atomicOr(guard + 1, 1u << 30);
    bool repeated = false;
#    pragma unroll
    for (int step = 0; step < Steps; ++step) {
        const int slot = step * Threads + tid;
        const int key  = keys[step];
        if (key < 0 || key >= S) continue;
        size_t offset;
        if constexpr (PairQueries) {
            const int first             = (key / 96) * 96;
            const int width             = (min(96, S - first) + 3) & ~3;
            const size_t padded_queries = size_t(T) + (T & 1);
            offset = size_t(first) * padded_queries + size_t(query & ~1) * width + 2 * (key - first) + half;
        } else {
            offset = saf_compact_offset<Tiled>(query, key, T, S);
        }
        if (check_duplicates)
            repeated |= !saf_try_insert_short(inverse, offset, slot + 1);
        else
            inverse[offset] = slot + 1;
    }
    if (check_duplicates && __any(repeated) && (tid & 63) == 0) atomicOr(guard, 1);
#endif
}

template<bool CheckFinite = false>
__global__ void saf_pack_qd_mls(const bf16* q, const bf16* dout, uint4* dst, int* guard) {
#if defined(__gfx938__)
    constexpr int steps = 16;
    using Resource      = unsigned __attribute__((ext_vector_type(4)));
    alignas(16) __shared__ bf16 tiles[4][2][2][16 * 32];
    const int lane      = threadIdx.x & 63;
    const int wave      = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const int query     = blockIdx.x;
    const int dim_begin = 0;
    auto issue          = [&](const bf16* input, int dim, unsigned lds) {
        const uint64_t address = reinterpret_cast<uint64_t>(input + (size_t(query) * 64 + wave * 16) * 512 + dim * 32);
        const Resource desc    = {(unsigned)address, (unsigned)(address >> 32) & 65535u, 512u, 0u};
        const unsigned target  = lds | 0x80000000u;
        asm volatile("s_nop 0\n\tmatrix_load_32x16_b16 %0, %1 moffset:0 lds" ::"s"(desc), "s"(target) : "memory");
    };
    auto load = [&](int slot, int dim) {
        const unsigned lds = __builtin_amdgcn_readfirstlane((uintptr_t)tiles[wave][slot][0]);
        issue(q, dim, lds);
        issue(dout, dim, lds + sizeof(tiles[wave][slot][0]));
    };
    auto read = [](unsigned lds) {
        Resource value;
        asm volatile(
            "s_mov_b32 m0, %1\n\ts_nop 0\n\tds_read_matrix_format %0, m0 offset:0 element:0x2 row:0x2 col:0x1 alt:0x0"
            : "=v"(value)
            : "s"(lds)
            : "m0", "memory");
        return value;
    };
    bool nonfinite = false;
    load(0, dim_begin);
#    pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        const int slot     = step & 1;
        const unsigned lds = __builtin_amdgcn_readfirstlane((uintptr_t)tiles[wave][slot][0]);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        Resource qv = read(lds), dv = read(lds + sizeof(tiles[wave][slot][0]));
        if (step + 1 < steps) load(slot ^ 1, dim_begin + step + 1);
        asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(qv), "+v"(dv)::"memory");
        if constexpr (CheckFinite) {
#    pragma unroll
            for (int i = 0; i < 4; ++i) {
                const unsigned x = qv[i], y = dv[i];
                nonfinite |= (x & 0x00007f80u) == 0x00007f80u || (x & 0x7f800000u) == 0x7f800000u ||
                             (y & 0x00007f80u) == 0x00007f80u || (y & 0x7f800000u) == 0x7f800000u;
            }
        }
        const bool select  = lane & 8;
        const unsigned qlo = __shfl_xor(select ? qv[1] : qv[3], 8);
        const unsigned qhi = __shfl_xor(select ? qv[3] : qv[1], 8);
        const unsigned dlo = __shfl_xor(select ? dv[1] : dv[3], 8);
        const unsigned dhi = __shfl_xor(select ? dv[3] : dv[1], 8);
        const bool reverse = lane & 16;
        const size_t index = ((size_t(query) * 32 + (dim_begin + step) * 2) * 4 + wave) * 64 + lane;
        dst[index]         = reverse ? make_uint4(qv[2], qhi, dv[2], dhi) : make_uint4(qv[0], qlo, dv[0], dlo);
        dst[index + 256]   = reverse ? make_uint4(qv[0], qlo, dv[0], dlo) : make_uint4(qv[2], qhi, dv[2], dhi);
    }
    if constexpr (CheckFinite)
        if (__any(nonfinite) && lane == 0) atomicOr(guard, 1);
#endif
}

#if FTRAIN_DSA_SUPPORTED_DEVICE
// Each CTA exclusively owns [query group, 16 keys, 64 columns]. Traverse
// queries, duplicate positions and head tiles in ascending order. No FP atomic
// operation participates in either this contraction or the final reduction.
template<int D>
__global__ __launch_bounds__(256, 1) void saf_deterministic_dkv(const bf16* q, const bf16* dout, const uint32_t* pd,
                                                                const int* inverse, const int* next, float* partial,
                                                                int T, int H, int K, int S, int group_rows) {
    const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    const int r = lane & 15, g = lane >> 4;
    const int keybase = blockIdx.x * 16, colbase = blockIdx.y * 64;
    const int begin = blockIdx.z * group_rows, end = min(T, begin + group_rows);
    const int col = colbase + wave * 16 + r;
    // P and dS are staged independently in the MMAC row-major A layout.
    __shared__ hbf16 pl[16 * 20], dl[16 * 20];
    __shared__ int positions[16], active;
    DUFragment<accumulator, 16, 16, 16, float> acc;
    du_fill_fragment(acc, 0.f);
    for (int t = begin; t < end; ++t) {
        if (threadIdx.x < 16) {
            const int key          = keybase + threadIdx.x;
            positions[threadIdx.x] = key < S ? inverse[(size_t)t * S + key] : 0;
        }
        __syncthreads();
        while (true) {
            if (threadIdx.x == 0) active = 0;
            __syncthreads();
            if (threadIdx.x < 16 && positions[threadIdx.x]) atomicOr(&active, 1);
            __syncthreads();
            if (!active) break;
            DUFragment<accumulator, 16, 16, 16, float> contribution;
            du_fill_fragment(contribution, 0.f);
            for (int hb = 0; hb < H; hb += 16) {
                // One thread per (key,head); missing rows and partial heads
                // are explicit zeros. Invalid sparse entries never read pd.
                const int kr = threadIdx.x / 16, head = hb + threadIdx.x % 16;
                const int pos                  = positions[kr];
                const uint32_t v               = pos && head < H ? pd[((size_t)t * K + pos - 1) * H + head] : 0;
                pl[kr * 20 + threadIdx.x % 16] = (hbf16)__ushort_as_bfloat16((uint16_t)v);
                dl[kr * 20 + threadIdx.x % 16] = (hbf16)__ushort_as_bfloat16((uint16_t)(v >> 16));
                __syncthreads();
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa, da;
                DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> qb, db;
                du_load_matrix_sync(pa, pl, 20);
                du_load_matrix_sync(da, dl, 20);
#    pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int h   = hb + g * 4 + e;
                    const bf16 qv = h < H && col < D ? q[((size_t)t * H + h) * D + col] : 0;
                    const bf16 dv = h < H && col < 512 ? dout[((size_t)t * H + h) * 512 + col] : 0;
                    qb.x[e]       = __ushort_as_bfloat16(qv);
                    db.x[e]       = __ushort_as_bfloat16(dv);
                }
                du_mma_sync(contribution, pa, db, contribution);
                du_mma_sync(contribution, da, qb, contribution);
                __syncthreads();
            }
            // A missing key must not accumulate 0*NaN from another key's
            // query. Select by integer validity after the MMAC as well.
            if (positions[r]) {
#    pragma unroll
                for (int e = 0; e < 4; ++e) acc.x[e] += contribution.x[e];
            }
            __syncthreads();
            if (threadIdx.x < 16) {
                const int pos = positions[threadIdx.x];
                if (pos) positions[threadIdx.x] = next[(size_t)t * K + pos - 1];
            }
            __syncthreads();
        }
    }
    // du_mma_sync's C layout gives lane group g columns {g,g+4,g+8,g+12}.
    const int key = keybase + r;
#    pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int c = colbase + wave * 16 + g + e * 4;
        if (key < S && c < D) partial[((size_t)blockIdx.z * S + key) * D + c] = acc.x[e];
    }
}
#else
template<int D>
__global__ void saf_deterministic_dkv(const bf16*, const bf16*, const uint32_t*, const int*, const int*, float*, int,
                                      int, int, int, int) {}
#endif

template<bool CheckFinite = false, int FiniteFlag = 1>
__global__ void saf_deterministic_pack_qd(const bf16* q, const bf16* dout, uint4* dst, int H, int D, int V, int PH,
                                          int* guard) {
    const int t = blockIdx.x, HG = PH / 16, ND = D / 16;
    bool nonfinite = false;
    for (int i = threadIdx.x; i < ND * HG * 64; i += blockDim.x) {
        const int col = (i / (HG * 64)) * 16 + (i & 15), hg = (i / 64) % HG, g = (i & 63) / 16;
        unsigned qb[4], db[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int h = hg * 16 + g * 4 + e;
            qb[e]       = h < H ? q[((size_t)t * H + h) * D + col] : 0;
            db[e]       = h < H && col < V ? dout[((size_t)t * H + h) * V + col] : 0;
            if constexpr (CheckFinite) nonfinite |= (qb[e] & 0x7f80) == 0x7f80 || (db[e] & 0x7f80) == 0x7f80;
        }
        dst[(size_t)t * ND * HG * 64 + i] =
            make_uint4(qb[0] | (qb[1] << 16), qb[2] | (qb[3] << 16), db[0] | (db[1] << 16), db[2] | (db[3] << 16));
    }
    if constexpr (CheckFinite)
        if (__any(nonfinite) && (threadIdx.x & 63) == 0) atomicOr(guard, FiniteFlag);
}

#if FTRAIN_DSA_SUPPORTED_DEVICE
using ftrain::dsa::Csa2HashWords;
__device__ __forceinline__ unsigned csa2_inverse_bucket(unsigned key) { return (key * 0x9e3779b1u) >> 21; }

__device__ __forceinline__ void csa2_insert_inverse(int* inverse, unsigned key, unsigned slot) {
    auto* row            = reinterpret_cast<unsigned*>(inverse);
    const unsigned value = ((key + 1) << 10) | slot;
    unsigned bucket      = csa2_inverse_bucket(key);
    while (atomicCAS(row + bucket, 0u, value) != 0) bucket = (bucket + 1) & (Csa2HashWords - 1);
}

template<bool Update>
__device__ __forceinline__ bool csa2_insert_unique_inverse(int* inverse, unsigned key, unsigned slot) {
    auto* row            = reinterpret_cast<unsigned*>(inverse);
    const unsigned tag   = (key + 1) << 10;
    const unsigned entry = tag | slot;
    unsigned bucket      = csa2_inverse_bucket(key);
    for (;;) {
        const unsigned old = atomicCAS(row + bucket, 0u, entry);
        if (!old) return false;
        if ((old & ~1023u) == tag) {
            if constexpr (Update) atomicExch(row + bucket, entry);
            return true;
        }
        bucket = (bucket + 1) & (Csa2HashWords - 1);
    }
}

template<int Width = 640>
__device__ __forceinline__ int csa2_find_inverse(const int* inverse, int query, unsigned key) {
    constexpr int Words         = Width == 640 ? Csa2HashWords : ftrain::dsa::SparseAttnBwdLongHashWords;
    constexpr int SlotBits      = Width == 640 ? 10 : 12;
    constexpr unsigned SlotMask = (1u << SlotBits) - 1;
    const auto* row             = reinterpret_cast<const unsigned*>(inverse) + size_t(query) * Words;
    const unsigned tag          = (key + 1) << SlotBits;
    unsigned bucket             = (key * 0x9e3779b1u) >> (Width == 640 ? 21 : 19);
    while (true) {
        const unsigned value = row[bucket];
        if (value == 0 || (value & ~SlotMask) == tag) return int(value & SlotMask);
        bucket = (bucket + 1) & (Words - 1);
    }
}
#endif

// Use the slot gradient path only when the average sampled row
// touches more than 64 of the original 96-key tiles.
constexpr int Csa2SampleRows = 32;
static __device__ __forceinline__ bool csa2_use_slot_gradients(const int* selection) {
    return selection && *selection > Csa2SampleRows * 64;
}

// Put the fixed C4 window/compressed boundary on the 96-key owner grid.
constexpr int C4KeyTileOrigin = 4096 % 96;
#if FTRAIN_DSA_SUPPORTED_DEVICE
// Each CTA covers 96 keys and all columns for a consecutive query group.
// Inactive key tiles publish absence. Duplicate or nonfinite inputs use the ordered chain.
template<int K, int D, int HC = 64, int KB = K == 1024 ? 4 : 6, bool UseFragmentMask = false, bool NativePd = false,
         int InvLayout = 0, int InputHeads = HC, bool Atomic = false, bool QueryBitmap = K == 640, int C4Mode = 0>
__global__
#    if defined(__gfx938__)
__launch_bounds__(KB * 128, (K == 640 && HC == 64 && D == 512 && QueryBitmap && KB == 6 && InvLayout == 5) ? 4 : 1)
#    else
__launch_bounds__(KB * 128, 1)
#    endif
    void saf_ordered_dkv_wide(const uint32_t* pd, const int* inv, const uint4* packed_qd, const int* guard,
                              float* partials, int* activity, int T, int S, int rows, const int* padding = nullptr,
                              const unsigned* bitmap = nullptr, const int* selection = nullptr,
                              const int* ordinal_fallback = nullptr) {
    if (csa2_use_slot_gradients(selection)) return;
    if (*guard || (padding && ((*padding == 0) != (HC == 32)))) return;
    if constexpr (K == 640 && QueryBitmap && KB == 6 && (InvLayout == 4 || InvLayout == 5)) {
        if (ordinal_fallback && ((InvLayout == 5) != (*ordinal_fallback == 0))) return;
    }
    if constexpr (C4Mode != 0) {
        if ((guard[1] == 0) != (C4Mode == 1)) return;
    }
    constexpr int NT = KB * 128;
    const int lane = threadIdx.x & 63, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), r = lane & 15,
              g      = lane >> 4;
    constexpr int NW = NT / 64, BASE = (D / 16) / NW, EXTRA = (D / 16) % NW, MAXNC = BASE + (EXTRA > 0), KR = KB * 16,
                  PLD = HC + 4, PS = KR * PLD;
    const int nc      = wave < EXTRA ? BASE + 1 : BASE,
              column  = wave < EXTRA ? wave * (BASE + 1) : EXTRA * (BASE + 1) + (wave - EXTRA) * BASE;
    unsigned key_tile = blockIdx.x, query_group = blockIdx.y;
#    if defined(__gfx938__)
    if constexpr (K == 2051 && D == 512 && HC == 64 && KB == 6 && !QueryBitmap) {
        const unsigned n = gridDim.x;
        if (n == gridDim.y && n <= 2048 && rows == KR) {
            // A bijection on the existing rectangle. Upper-triangle tiles
            // still run the inverse scan and support non-causal inputs.
            const unsigned rank   = query_group * n + key_tile;
            const auto triangular = [](unsigned row) { return (row * (row + 1)) / 2; };
            const unsigned split  = triangular(n);
            const bool upper      = rank >= split;
            const unsigned i      = upper ? rank - split : rank;
            unsigned row          = unsigned((sqrtf(float(8 * i + 1)) - 1.f) * 0.5f);
            if (triangular(row) > i) --row;
            if (triangular(row + 1) <= i) ++row;
            const unsigned col = i - triangular(row);
            query_group        = upper ? col : row;
            key_tile           = upper ? row + 1 : col;
        }
    }
#    endif
    const int keybase           = C4Mode != 0 && key_tile > 0 ? C4KeyTileOrigin + (key_tile - 1) * KR : key_tile * KR;
    const int key_end           = C4Mode != 0 && key_tile == 0 ? C4KeyTileOrigin : S;
    const int qbegin            = query_group * rows;
    constexpr bool c4_ascending = C4Mode == 1;
    int begin = qbegin, end = min(T, qbegin + rows);
    if constexpr (c4_ascending) {
        static_assert(K == 1152 && D == 512 && HC == 64 && InvLayout == 0 && !QueryBitmap);
        if (c4_ascending) {
            const int key_stop = min(keybase + KR, key_end);
            if (key_stop <= T) {
                begin = max(begin, keybase);
                end   = min(end, key_stop + 127);
            } else if (keybase >= T) {
                begin = max(begin, 4 * (keybase - T) + 3);
            }
        }
    }
#    if defined(__gfx938__)
    constexpr bool MaskMmac = UseFragmentMask && K == 2051 && HC == 64 && D == 512 && KB == 6 && !QueryBitmap;
#    else
    constexpr bool MaskMmac = false;
#    endif
    constexpr int MaskRows      = 128;
    constexpr bool BatchedMasks = MaskMmac && NativePd && InvLayout == 3;
    alignas(BatchedMasks ? 4 : 1) __shared__ unsigned char live_fragments[MaskMmac ? MaskRows : 1];
    constexpr bool ReorderPools = MaskMmac && NativePd;
    __shared__ uint32_t pool_activity[ReorderPools ? MaskRows : 1];
    __shared__ uint32_t pool_signatures[ReorderPools ? 4 : 1][ReorderPools ? 24 : 1];
    __shared__ uint8_t pool_order[ReorderPools ? 24 : 1];
    __shared__ uint32_t fragment_pools[ReorderPools ? 6 : 1];
    const bool have_masks = MaskMmac && rows <= MaskRows;
    if constexpr (MaskMmac && NativePd) {
        if (keybase >= min(T, qbegin + rows) && (guard[1] & 1) == 0) {
            if (threadIdx.x == 0) activity[query_group * gridDim.x + key_tile] = 0;
            return;
        }
    }
    const int compact_width = (min(KR, S - keybase) + 3) & ~3;
    auto compact_row        = [&](int t) {
        const auto* base = reinterpret_cast<const uint16_t*>(inv);
        if constexpr (InvLayout == 3)
            return base + size_t(keybase) * (size_t(T) + (T & 1)) + size_t(t & ~1) * compact_width;
        else if constexpr (InvLayout == 2)
            return base + size_t(keybase) * T + size_t(t) * compact_width;
        else
            return base + size_t(t) * S + keybase;
    };
    auto position_at = [&](int t, int local_key) {
        if constexpr (c4_ascending) {
            if (c4_ascending) {
                const int key        = keybase + local_key;
                const int compressed = (t + 1) / 4;
                if (key >= T) return key - T < compressed ? key - T + 1 : 0;
                const int window_start = max(0, t + 1 - 128);
                return key >= window_start && key <= t ? compressed + key - window_start + 1 : 0;
            }
        }
        if constexpr (InvLayout == 4)
            return csa2_find_inverse<K>(inv, t, keybase + local_key);
        else if constexpr (InvLayout == 3) {
            const unsigned word = reinterpret_cast<const unsigned*>(compact_row(t))[local_key];
            return (word >> (16 * (t & 1))) & 65535u;
        } else if constexpr (InvLayout != 0)
            return int(compact_row(t)[local_key]);
        else
            return inv[size_t(t) * S + keybase + local_key];
    };
    // The inverse builder certifies identity indices for each 96-query group.
    bool dense_owner = false;
    if constexpr (ReorderPools) {
        const int end = min(T, qbegin + rows);
        dense_owner   = rows == KR && keybase + KR <= min(S, qbegin) && qbegin < end && end <= K &&
                      (guard[1] & (2u << query_group)) == 0;
    }
    const bool use_pool_plan = have_masks && !dense_owner;
    __shared__ int group_active;
    const int bitmap_words = (T + 31) / 32;
    const int bitmap_limit = (min(T, qbegin + rows) + 31) / 32;
    int bitmap_word        = qbegin / 32 - 1;
    unsigned query_mask    = 0;
    if constexpr (QueryBitmap) {
        unsigned found = 0;
        for (int word = bitmap_word + 1; word < bitmap_limit; ++word)
            found |= bitmap[size_t(key_tile) * bitmap_words + word];
        if (threadIdx.x == 0) activity[query_group * gridDim.x + key_tile] = found != 0;
        if (!found) return;
    } else if (!dense_owner && !c4_ascending) {
        // Runtime inverse only: if every query/key in this CTA is absent, dKV is exactly zero.
        // This uniform early return precedes all accumulator initialization and loop PHIs.
        if (threadIdx.x == 0) group_active = 0;
        __syncthreads();
        unsigned found = 0;
        if constexpr (InvLayout == 3) {
            const int count    = min(rows, T - qbegin);
            const int pool_key = keybase + lane * 4;
            // One 128-bit read per four keys covers both rows of this pair.
            for (int i = 2 * wave; i < count; i += 2 * NW) {
                unsigned keys = 0;
                if (lane < KR / 4 && pool_key < S) {
                    const auto pool = *reinterpret_cast<const saf_intx4*>(compact_row(qbegin + i) + 8 * lane);
                    keys            = unsigned(pool[0] | pool[1] | pool[2] | pool[3]);
                }
                const unsigned even = unsigned(__ballot(keys & 65535u));
                const unsigned odd  = unsigned(__ballot(keys >> 16));
                if (lane == 0) {
                    pool_activity[i] = even;
                    if (i + 1 < count) pool_activity[i + 1] = odd;
                    found |= even | odd;
                }
            }
        } else if (ReorderPools && have_masks && (InvLayout == 2 || (S & 3) == 0) &&
                   (reinterpret_cast<uintptr_t>(inv) & 15u) == 0) {
            const int count    = min(rows, T - qbegin);
            const int pool_key = keybase + lane * 4;
            for (int i = wave; i < count; i += NW) {
                unsigned any_key = 0;
                if (lane < KR / 4 && (InvLayout == 2 ? pool_key < S : pool_key + 3 < S)) {
                    if constexpr (InvLayout != 0) {
                        using Short4    = uint16_t __attribute__((ext_vector_type(4)));
                        const auto pool = *reinterpret_cast<const Short4*>(compact_row(qbegin + i) + lane * 4);
                        any_key         = pool[0] | pool[1] | pool[2] | pool[3];
                    } else {
                        const int* row  = inv + size_t(qbegin + i) * S + pool_key;
                        const auto pool = *reinterpret_cast<const saf_intx4*>(row);
                        any_key         = pool[0] | pool[1] | pool[2] | pool[3];
                    }
                }
                const unsigned active_pools = unsigned(__ballot(any_key != 0));
                if (lane == 0) {
                    pool_activity[i]  = active_pools;
                    found            |= active_pools;
                }
            }
        } else if (have_masks) {
            // Reuse the CTA's inverse scan. Each logical query has one writer.
            const int count = min(rows, T - qbegin);
            for (int i = wave; i < count; i += NW) {
                const uint64_t lo = __ballot(keybase + lane < S && position_at(qbegin + i, lane) != 0);
                const uint32_t hi =
                    uint32_t(__ballot(lane < 32 && keybase + lane + 64 < S && position_at(qbegin + i, lane + 64) != 0));
                if constexpr (ReorderPools) {
                    // One ballot bit per four-key pool, including a zero-padded owner tail.
                    const unsigned source    = lane < 8 ? unsigned(lo) : lane < 16 ? unsigned(lo >> 32) : hi;
                    const unsigned four_keys = (source >> (4 * (lane & 7))) & 15u;
                    const unsigned pools     = unsigned(__ballot(lane < 24 && four_keys != 0));
                    if (lane == 0) pool_activity[i] = pools;
                }
                if (lane == 0) {
                    const unsigned mask = unsigned((lo & 0xffffull) != 0) | (unsigned((lo & 0xffff0000ull) != 0) << 1) |
                                          (unsigned((lo & 0xffff00000000ull) != 0) << 2) |
                                          (unsigned((lo >> 48) != 0) << 3) | (unsigned((hi & 65535u) != 0) << 4) |
                                          (unsigned((hi >> 16) != 0) << 5);
                    live_fragments[i]  = mask;
                    found             |= mask;
                }
            }
        } else {
            for (int i = threadIdx.x; i < min(rows, T - qbegin) * KR; i += NT)
                found |= (keybase + i % KR < key_end && position_at(qbegin + i / KR, i % KR) != 0);
        }
        const bool wave_active = __any(found);
        if (lane == 0 && wave_active) atomicOr(&group_active, 1);
        __syncthreads();
    }
    if constexpr (K == 1024) {
        if (!group_active) end = qbegin;
    } else if constexpr (!QueryBitmap && K != 640) {
        // The bitmap branch already published activity and never initialized the LDS flag.
        const int has_work = c4_ascending ? begin < end : dense_owner ? 1 : group_active;
        if constexpr (!Atomic)
            if (threadIdx.x == 0) activity[query_group * gridDim.x + key_tile] = has_work;
        if (!has_work) return;
    }

    if constexpr (ReorderPools) {
        static_assert(NW == 12 && KR == 96 && KB == 6);
        if (use_pool_plan) {
            const int query_count     = min(rows, T - qbegin);
            const unsigned first_pool = 2 * wave;
#    pragma unroll
            for (int word = 0; word < 4; ++word) {
                const int query             = word * 32 + lane;
                const unsigned active_pools = lane < 32 && query < query_count ? pool_activity[query] : 0;
                const unsigned even         = unsigned(__ballot((active_pools >> first_pool) & 1u));
                const unsigned odd          = unsigned(__ballot((active_pools >> (first_pool + 1)) & 1u));
                if (lane == 0) {
                    pool_signatures[word][first_pool]     = even;
                    pool_signatures[word][first_pool + 1] = odd;
                }
            }
            __syncthreads();

            if (wave == 0) {
                unsigned signature[4];
#    pragma unroll
                for (int word = 0; word < 4; ++word) signature[word] = lane < 24 ? pool_signatures[word][lane] : 0u;
                bool available = lane < 24;
                // Greedily form six groups of four co-occurring pools. A
                // single plan covers the whole ordered query reduction.
                for (int fragment = 0; fragment < 6; ++fragment) {
                    unsigned united[4] = {0, 0, 0, 0};
                    unsigned pools     = 0;
#    pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        unsigned extra_queries = 0;
#    pragma unroll
                        for (int word = 0; word < 4; ++word) extra_queries += __popc(signature[word] & ~united[word]);
                        unsigned choice = available ? (extra_queries << 5) | lane : 0xffffu;
                        // Each row of sixteen lanes reduces circularly.
                        // Read the two rows containing candidates into SGPRs.
                        choice = min(choice, unsigned(__builtin_amdgcn_mov_dpp(choice, 0x121, 15, 15, false)));
                        choice = min(choice, unsigned(__builtin_amdgcn_mov_dpp(choice, 0x122, 15, 15, false)));
                        choice = min(choice, unsigned(__builtin_amdgcn_mov_dpp(choice, 0x124, 15, 15, false)));
                        choice = min(choice, unsigned(__builtin_amdgcn_mov_dpp(choice, 0x128, 15, 15, false)));
                        const unsigned lower  = __builtin_amdgcn_readlane(choice, 0);
                        const unsigned upper  = __builtin_amdgcn_readlane(choice, 16);
                        const unsigned chosen = min(lower, upper) & 31u;
#    pragma unroll
                        for (int word = 0; word < 4; ++word)
                            united[word] |= __builtin_amdgcn_readlane(signature[word], chosen);
                        available &= lane != int(chosen);
                        pools     |= 1u << chosen;
                        if (lane == 0) pool_order[fragment * 4 + i] = uint8_t(chosen);
                    }
                    if (lane == 0) fragment_pools[fragment] = pools;
                }
            }
            __syncthreads();

            for (int i = wave; i < query_count; i += NW) {
                const unsigned active_pools = __builtin_amdgcn_readfirstlane(pool_activity[i]);
                unsigned mask               = 0;
#    pragma unroll
                for (int fragment = 0; fragment < 6; ++fragment)
                    mask |= unsigned((active_pools & fragment_pools[fragment]) != 0) << fragment;
                if (lane == 0) live_fragments[i] = uint8_t(mask);
            }
            if constexpr (BatchedMasks) {
                // Fill the unused bytes in the last LDS word before any read.
                const unsigned count   = unsigned(query_count);
                const unsigned padding = (4 - (count & 3u)) & 3u;
                if (threadIdx.x < padding) live_fragments[count + threadIdx.x] = 0;
            }
            __syncthreads();
        }
    }

    extern __shared__ char raw[];
    hbf16* pl = (hbf16*)raw;
    hbf16* dl = pl + PS;
#    if defined(__gfx938__)
    constexpr bool WideLds = MaskMmac || C4Mode == 1;
#    else
    constexpr bool WideLds = false;
#    endif
    auto* joint = reinterpret_cast<saf_u4e*>(raw);
    DUFragment<accumulator, 16, 16, 16, float> acc[KB][MAXNC];
#    pragma unroll
    for (int k = 0; k < KB; k++) {
#    pragma unroll
        for (int j = 0; j < MAXNC; j++) du_fill_fragment(acc[k][j], 0.f);
    }
#    if defined(__gfx938__)
    constexpr bool prefetch_inverse = D == 512 && HC == 64 && (K == 2048 || K == 2051) && !QueryBitmap;
#    elif defined(__gfx936__) && __clang_major__ >= 22
    constexpr bool prefetch_inverse =
        K == 2051 && D == 512 && HC == 64 && KB == 6 && UseFragmentMask && InvLayout == 0 && !NativePd && !QueryBitmap;
#    else
    constexpr bool prefetch_inverse = false;
#    endif
    constexpr int PD_LOADS = (KR * (HC / 4) + NT - 1) / NT;
    int positions[PD_LOADS];
    unsigned owner_pool[PD_LOADS];
    if constexpr (ReorderPools) {
#    pragma unroll
        for (int j = 0; j < PD_LOADS; ++j) {
            const unsigned physical = wave + j * NW;
            const unsigned logical =
                use_pool_plan ? __builtin_amdgcn_readfirstlane(unsigned(pool_order[physical])) : physical;
            owner_pool[j] = logical * 4;
        }
    }
    saf_intx4 inverse_window{};
    int inverse_stride = 0;
    int inverse_offsets[PD_LOADS];
    if constexpr ((InvLayout == 2 || InvLayout == 3) && ReorderPools) {
        const int width    = min(KR, S - keybase);
        inverse_stride     = 2 * compact_width;
        const int count    = end - qbegin;
        const int size     = inverse_stride * (count + (InvLayout == 3 ? (count & 1) : 0));
        const auto address = reinterpret_cast<uint64_t>(compact_row(qbegin));
        inverse_window     = {(int)uint32_t(address), (int)(address >> 32), size, 0x00020000};
#    pragma unroll
        for (int j = 0; j < PD_LOADS; ++j) {
            const int key      = owner_pool[j] + g;
            inverse_offsets[j] = key < width ? (InvLayout == 3 ? 4 : 2) * key : size;
        }
    }
    auto fetch_positions = [&](int t) {
        if constexpr (InvLayout == 5) {
            const uint4 record     = reinterpret_cast<const uint4*>(inv)[size_t(t) * gridDim.x + key_tile];
            const unsigned before1 = __popc(record.x);
            const unsigned before2 = before1 + __popc(record.y);
#    pragma unroll
            for (int j = 0; j < PD_LOADS; ++j) {
                const int local       = (threadIdx.x + j * NT) / (HC / 4);
                const unsigned word   = local < 32 ? record.x : local < 64 ? record.y : record.z;
                const unsigned before = local < 32 ? 0 : local < 64 ? before1 : before2;
                const unsigned bit    = 1u << (local & 31);
                positions[j]          = (word & bit) ? record.w + before + __popc(word & (bit - 1)) + 1 : 0;
            }
            return;
        }
        if constexpr (InvLayout == 3 && ReorderPools) {
            const int offset = ((t - qbegin) & ~1) * inverse_stride;
#    pragma unroll
            for (int j = 0; j < PD_LOADS; ++j)
                positions[j] = saf_raw_buffer_load_i32(inverse_window, inverse_offsets[j], offset, 0);
            return;
        } else if constexpr (InvLayout == 2 && ReorderPools) {
            const int soffset = (t - qbegin) * inverse_stride;
#    pragma unroll
            for (int j = 0; j < PD_LOADS; ++j)
                positions[j] = saf_raw_buffer_load_u16(inverse_window, inverse_offsets[j], soffset, 0);
            return;
        }
#    pragma unroll
        for (int j = 0; j < PD_LOADS; ++j) {
            const int i = threadIdx.x + j * NT, row = i / (HC / 4);
            const int logical_row = ReorderPools ? owner_pool[j] + g : row;
            positions[j] = (i < KR * (HC / 4) && keybase + logical_row < key_end) ? position_at(t, logical_row) : 0;
        }
    };
    if constexpr (prefetch_inverse) {
        if (qbegin < end) {
            if (dense_owner) {
#    pragma unroll
                for (int j = 0; j < PD_LOADS; ++j)
                    positions[j] = (keybase + owner_pool[j] + g + 1) * (InvLayout == 3 ? 65537u : 1u);
            } else {
                fetch_positions(qbegin);
            }
        }
    }
    constexpr unsigned qd_query_bytes = (D / 16) * (HC / 16) * 64 * sizeof(saf_u4e);
    saf_intx4 qd_group_resource{};
    if constexpr (MaskMmac) {
        const uint64_t address = (uint64_t)packed_qd + uint64_t(qbegin) * qd_query_bytes;
        qd_group_resource      = {(int)(uint32_t)address,
                                  (int)(address >> 32),
                                  int(qd_query_bytes * (MaskMmac && InvLayout == 3 ? end - qbegin : 1)),
                                  0x00020000};
    }
    // The next P/dS publication fence also retires these Q/dO loads.
    register unsigned carry12 asm("v12") = 0;
    register unsigned carry13 asm("v13") = 0;
    register unsigned carry14 asm("v14") = 0;
    register unsigned carry15 asm("v15") = 0;
    register unsigned carry16 asm("v16") = 0;
    register unsigned carry17 asm("v17") = 0;
    register unsigned carry18 asm("v18") = 0;
    register unsigned carry19 asm("v19") = 0;
    register unsigned carry20 asm("v20") = 0;
    register unsigned carry21 asm("v21") = 0;
    register unsigned carry22 asm("v22") = 0;
    register unsigned carry23 asm("v23") = 0;
    unsigned packed_masks                = 0;
#    pragma unroll 1
    for (int t = begin; t < end; t++) {
        if constexpr (QueryBitmap) {
            // Consume only queries touching this key tile, in ascending order.
            while (!query_mask && bitmap_word + 1 < bitmap_limit)
                query_mask = bitmap[size_t(key_tile) * bitmap_words + ++bitmap_word];
            if (!query_mask) break;
            t           = bitmap_word * 32 + __ffs(query_mask) - 1;
            query_mask &= query_mask - 1;
            if (t >= end) break;
        }
        // Each quarter-wave owns one key row. Direct inverse reads trade
        // repeated cache-line accesses for the per-query inverse LDS barrier.
        unsigned fragment_mask = 63u;
        if (use_pool_plan) {
            const unsigned row = t - qbegin;
            if constexpr (BatchedMasks) {
                if ((row & 3u) == 0) {
                    const auto* mask_bytes =
                        static_cast<const unsigned char*>(__builtin_assume_aligned(live_fragments, 4));
                    unsigned word;
                    __builtin_memcpy(&word, mask_bytes + (row & ~3u), sizeof(word));
                    packed_masks = __builtin_amdgcn_readfirstlane(word);
                }
                fragment_mask   = packed_masks & 63u;
                packed_masks  >>= 8;
            } else {
                fragment_mask = __builtin_amdgcn_readfirstlane(live_fragments[row]);
            }
        }
        if constexpr (!prefetch_inverse) fetch_positions(t);
        __builtin_amdgcn_sched_barrier(0);
        constexpr bool buffer_pd = D == 512 && HC == 64 &&
#    if defined(__gfx938__)
                                   (K == 2048 || K == 2051 || C4Mode == 1) && !QueryBitmap;
#    else
                                   K == 2051;
#    endif
        constexpr unsigned pd_row_bytes = K * HC * sizeof(uint32_t);
        saf_intx4 pd_resource{};
        if constexpr (buffer_pd) {
            const uint64_t address = reinterpret_cast<uint64_t>(pd + (size_t)t * K * HC);
            pd_resource            = {(int)(uint32_t)address, (int)(address >> 32), (int)pd_row_bytes, 0x00020000};
        }
        if constexpr (MaskMmac && NativePd) {
            static_assert(NT == 768 && PD_LOADS == 2 && HC == 64);
#    pragma unroll
            for (int j = 0; j < PD_LOADS; ++j) {
                const unsigned position =
                    InvLayout == 3 ? (unsigned(positions[j]) >> (16 * (t & 1))) & 65535u : unsigned(positions[j]);
                const int store_index = threadIdx.x + j * NT;
                const int key         = store_index / (HC / 4);
                const int head        = ((store_index % (HC / 4)) ^ (key & 7)) * 4;
                const unsigned offset = ((unsigned(position) - 1) * HC + head) * sizeof(uint32_t);
                auto* dest            = joint + (wave * 64 + j * NT);
                __builtin_amdgcn_raw_buffer_load_lds(
                    pd_resource, (__attribute__((address_space(3))) int*)dest, 16, offset, 0, 0, 3);
            }
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        } else {
            saf_u4e staged_pd[PD_LOADS];
#    pragma unroll
            for (int j = 0; j < PD_LOADS; j++) {
                const int i = threadIdx.x + j * NT, row = i / (HC / 4), head = (i % (HC / 4)) * 4;
                staged_pd[j] = {0, 0, 0, 0};
                if (i < KR * (HC / 4)) {
                    const int pos = positions[j];
                    if constexpr (buffer_pd) {
                        const unsigned offset = ((unsigned(pos) - 1) * HC + head) * sizeof(uint32_t);
#    if defined(__gfx938__)
                        constexpr int pd_cache = (prefetch_inverse && K == 2051) ? 3 : 0;
#    else
                        constexpr int pd_cache = 0;
#    endif
                        const saf_intx4 value = saf_raw_buffer_load_i32x4(pd_resource, offset, 0, pd_cache);
                        staged_pd[j] = {(unsigned)value[0], (unsigned)value[1], (unsigned)value[2], (unsigned)value[3]};
                    } else if (pos && head < InputHeads) {
                        staged_pd[j] = *(const saf_u4e*)(pd + ((size_t)t * K + pos - 1) * InputHeads + head);
                    }
                }
            }
            __builtin_amdgcn_sched_barrier(0);
#    pragma unroll
            for (int j = 0; j < PD_LOADS; j++) {
                const int i = threadIdx.x + j * NT, row = i / (HC / 4), head = (i % (HC / 4)) * 4;
                if (i < KR * (HC / 4)) {
                    saf_u4e v    = staged_pd[j];
                    uint32_t* pp = (uint32_t*)(pl + row * PLD + head);
                    uint32_t* dd = (uint32_t*)(dl + row * PLD + head);
#    if defined(__gfx938__)
                    if constexpr (WideLds) {
                        // Each lane writes both eight-byte fragments in one vector.
                        const saf_u4e fragments = {__builtin_amdgcn_perm(v.y, v.x, 0x05040100u),
                                                   __builtin_amdgcn_perm(v.w, v.z, 0x05040100u),
                                                   __builtin_amdgcn_perm(v.y, v.x, 0x07060302u),
                                                   __builtin_amdgcn_perm(v.w, v.z, 0x07060302u)};
                        joint[row * (HC / 4) + ((head / 4) ^ (row & 7))] = fragments;
                    } else if constexpr (D == 512 && HC == 64 && K == 2051 && KB == 6) {
                        pp[0] = __builtin_amdgcn_perm(v.y, v.x, 0x05040100u);
                        pp[1] = __builtin_amdgcn_perm(v.w, v.z, 0x05040100u);
                        dd[0] = __builtin_amdgcn_perm(v.y, v.x, 0x07060302u);
                        dd[1] = __builtin_amdgcn_perm(v.w, v.z, 0x07060302u);
                    } else
#    endif
                    {
                        pp[0] = (v.x & 65535) | (v.y << 16);
                        pp[1] = (v.z & 65535) | (v.w << 16);
                        dd[0] = (v.x >> 16) | (v.y & 0xffff0000);
                        dd[1] = (v.z >> 16) | (v.w & 0xffff0000);
                    }
                }
            }
        }
        __syncthreads();
        if constexpr (prefetch_inverse) {
            // Lookup next query's independent integer positions during this query's MMACs.
            if (!dense_owner && (InvLayout != 3 || (t & 1)) && t + 1 < end) fetch_positions(t + 1);
        }

        constexpr bool buffer_qd = D == 512 && HC == 64 &&
#    if defined(__gfx938__)
                                   (K == 1024 || K == 2048 || K == 2051 || C4Mode == 1);
#    else
                                   K == 2051;
#    endif
        saf_intx4 qd_resource{};
        if constexpr (buffer_qd && !MaskMmac) {
            const uint64_t address = (uint64_t)packed_qd + uint64_t(t) * qd_query_bytes;
            qd_resource            = {(int)(uint32_t)address, (int)(address >> 32), (int)qd_query_bytes, 0x00020000};
        }
#    pragma unroll 1
        for (int hg = 0; hg < (MaskMmac ? 1 : HC / 16); ++hg) {
            DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa[KB], da[KB];
            if constexpr (!MaskMmac) {
#    pragma unroll
                for (int k = 0; k < KB; k++) {
                    if constexpr (WideLds) {
                        const saf_u4e fragments = joint[(k * 16 + r) * (HC / 4) + ((hg * 4 + g) ^ (r & 7))];
                        reinterpret_cast<uint32_t*>(pa[k].x)[0] = fragments[0];
                        reinterpret_cast<uint32_t*>(pa[k].x)[1] = fragments[1];
                        reinterpret_cast<uint32_t*>(da[k].x)[0] = fragments[2];
                        reinterpret_cast<uint32_t*>(da[k].x)[1] = fragments[3];
                    } else {
                        du_load_matrix_sync(pa[k], pl + k * 16 * PLD + hg * 16, PLD);
                        du_load_matrix_sync(da[k], dl + k * 16 * PLD + hg * 16, PLD);
                    }
                }
            }
            saf_u4e operands[MAXNC];
            if constexpr (!MaskMmac) {
#    pragma unroll
                for (int j = 0; j < MAXNC; j++) {
                    operands[j] = {0, 0, 0, 0};
                    if (j < nc) {
                        const unsigned offset = (((column + j) * (HC / 16) + hg) * 64 + lane);
                        if constexpr (buffer_qd) {
                            const saf_intx4 data =
                                MaskMmac ? saf_raw_buffer_load_i32x4(qd_group_resource, offset * sizeof(saf_u4e), 0, 0)
                                         : saf_raw_buffer_load_i32x4(qd_resource, offset * sizeof(saf_u4e), 0, 0);
                            operands[j] = {(unsigned)data[0], (unsigned)data[1], (unsigned)data[2], (unsigned)data[3]};
                        } else {
                            operands[j] = reinterpret_cast<const saf_u4e*>(
                                packed_qd)[(size_t)t * (D / 16) * (HC / 16) * 64 + offset];
                        }
                    }
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            if constexpr (MaskMmac) {
                static_assert(MAXNC == 3);
                using Float4             = float __attribute__((ext_vector_type(4)));
                using Bits2              = unsigned __attribute__((ext_vector_type(2)));
                const auto q_half        = [](saf_u4e v) -> Bits2 { return {v[0], v[1]}; };
                const auto dout_half     = [](saf_u4e v) -> Bits2 { return {v[2], v[3]}; };
                const unsigned pd_lane   = (r * (HC / 4) + (g ^ (r & 7))) * sizeof(saf_u4e);
                const unsigned lds_base  = __builtin_amdgcn_readfirstlane((uintptr_t)joint);
                const unsigned qd_offset = ((column * 4) * 64 + lane) * sizeof(saf_u4e);
                // Keep the LDS operands and the head-group prefetch in separate registers.
#    define SAF_DKV_CARRY_INPUTS [qd_row] "s"(row_offset), [qd_next_row] "s"(next_row)
#    define SAF_DKV_LEGACY_INPUTS [qd_row] "I"(0), [qd_next_row] "I"(0)
#    define SAF_DKV_CARRY_OUTPUTS                                                                         \
        , "+&v"(carry12), "+&v"(carry13), "+&v"(carry14), "+&v"(carry15), "+&v"(carry16), "+&v"(carry17), \
            "+&v"(carry18), "+&v"(carry19), "+&v"(carry20), "+&v"(carry21), "+&v"(carry22), "+&v"(carry23)
#    define SAF_DKV_CARRY_CLOBBERS , "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23"
#    define SAF_DKV_QD_MMAC(Carry, QdInputs, CarryOutputs, CarryClobbers) \
        asm volatile( \
                "v_add_u32 v25, 4096, %[qd_base]\n\t" \
                "v_add_u32 v26, 8192, %[qd_base]\n\t" \
                "s_cmp_eq_u32 %[columns], 3\n\t" \
                "s_cbranch_scc0 .Ltwo_columns_%=\n\t" \
                "v_xor_b32 v24, 0, %[pd_lane]\n\t" \
                "v_add_u32 v24, %[lds_base], v24\n\t" \
                ".if %[carry_qd]\n\t" \
                "ds_read_b128 v[0:3], v24 offset:0\n\t" \
                "ds_read_b128 v[4:7], v24 offset:4096\n\t" \
                "s_cmp_lg_u32 %[qd_row], 0\n\t" \
                "s_cbranch_scc1 .Lreuse_qd_3_%=\n\t" \
                ".endif\n\t" \
                "buffer_load_dwordx4 v[12:15], %[qd_base], %[qd], %[qd_row] offen offset:0\n\t" \
                ".if !%[carry_qd]\n\t" \
                "ds_read_b128 v[0:3], v24 offset:0\n\t" \
                ".endif\n\t" \
                "buffer_load_dwordx4 v[16:19], v25, %[qd], %[qd_row] offen offset:0\n\t" \
                ".if !%[carry_qd]\n\t" \
                "ds_read_b128 v[4:7], v24 offset:4096\n\t" \
                ".endif\n\t" \
                "buffer_load_dwordx4 v[20:23], v26, %[qd], %[qd_row] offen offset:0\n\t" \
                "s_waitcnt vmcnt(0) lgkmcnt(1)\n\t" \
                ".if %[carry_qd]\n\t" \
                "s_branch .Lfirst_qd_ready_3_%=\n\t" \
                ".Lreuse_qd_3_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                ".Lfirst_qd_ready_3_%=:\n\t" \
                ".endif\n\t" \
                "ds_read_b128 v[8:11], v24 offset:8192\n\t" \
                "buffer_load_dwordx4 v[28:31], %[qd_base], %[qd], %[qd_row] offen offset:1024\n\t" \
                "buffer_load_dwordx4 v[32:35], v25, %[qd], %[qd_row] offen offset:1024\n\t" \
                "buffer_load_dwordx4 v[36:39], v26, %[qd], %[qd_row] offen offset:1024\n\t" \
                "s_bitcmp1_b32 %[mask], 0\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_0_fragment_0_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c00], v[0:1], v[14:15], %[c00]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c01], v[0:1], v[18:19], %[c01]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c02], v[0:1], v[22:23], %[c02]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c00], v[2:3], v[12:13], %[c00]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c01], v[2:3], v[16:17], %[c01]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c02], v[2:3], v[20:21], %[c02]\n\t" \
                ".Lskip_columns_3_group_0_fragment_0_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[0:3], v24 offset:12288\n\t" \
                "s_bitcmp1_b32 %[mask], 1\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_0_fragment_1_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c10], v[4:5], v[14:15], %[c10]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c11], v[4:5], v[18:19], %[c11]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c12], v[4:5], v[22:23], %[c12]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c10], v[6:7], v[12:13], %[c10]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c11], v[6:7], v[16:17], %[c11]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c12], v[6:7], v[20:21], %[c12]\n\t" \
                ".Lskip_columns_3_group_0_fragment_1_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[4:7], v24 offset:16384\n\t" \
                "s_bitcmp1_b32 %[mask], 2\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_0_fragment_2_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c20], v[8:9], v[14:15], %[c20]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c21], v[8:9], v[18:19], %[c21]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c22], v[8:9], v[22:23], %[c22]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c20], v[10:11], v[12:13], %[c20]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c21], v[10:11], v[16:17], %[c21]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c22], v[10:11], v[20:21], %[c22]\n\t" \
                ".Lskip_columns_3_group_0_fragment_2_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[8:11], v24 offset:20480\n\t" \
                "s_bitcmp1_b32 %[mask], 3\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_0_fragment_3_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c30], v[0:1], v[14:15], %[c30]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c31], v[0:1], v[18:19], %[c31]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c32], v[0:1], v[22:23], %[c32]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c30], v[2:3], v[12:13], %[c30]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c31], v[2:3], v[16:17], %[c31]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c32], v[2:3], v[20:21], %[c32]\n\t" \
                ".Lskip_columns_3_group_0_fragment_3_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "s_bitcmp1_b32 %[mask], 4\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_0_fragment_4_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c40], v[4:5], v[14:15], %[c40]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c41], v[4:5], v[18:19], %[c41]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c42], v[4:5], v[22:23], %[c42]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c40], v[6:7], v[12:13], %[c40]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c41], v[6:7], v[16:17], %[c41]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c42], v[6:7], v[20:21], %[c42]\n\t" \
                ".Lskip_columns_3_group_0_fragment_4_%=:\n\t" \
                "s_waitcnt lgkmcnt(0)\n\t" \
                "s_bitcmp1_b32 %[mask], 5\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_0_fragment_5_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c50], v[8:9], v[14:15], %[c50]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c51], v[8:9], v[18:19], %[c51]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c52], v[8:9], v[22:23], %[c52]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c50], v[10:11], v[12:13], %[c50]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c51], v[10:11], v[16:17], %[c51]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c52], v[10:11], v[20:21], %[c52]\n\t" \
                ".Lskip_columns_3_group_0_fragment_5_%=:\n\t" \
                "v_xor_b32 v24, 64, %[pd_lane]\n\t" \
                "v_add_u32 v24, %[lds_base], v24\n\t" \
                "ds_read_b128 v[0:3], v24 offset:0\n\t" \
                "ds_read_b128 v[4:7], v24 offset:4096\n\t" \
                "s_waitcnt vmcnt(0) lgkmcnt(1)\n\t" \
                "ds_read_b128 v[8:11], v24 offset:8192\n\t" \
                "buffer_load_dwordx4 v[12:15], %[qd_base], %[qd], %[qd_row] offen offset:2048\n\t" \
                "buffer_load_dwordx4 v[16:19], v25, %[qd], %[qd_row] offen offset:2048\n\t" \
                "buffer_load_dwordx4 v[20:23], v26, %[qd], %[qd_row] offen offset:2048\n\t" \
                "s_bitcmp1_b32 %[mask], 0\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_1_fragment_0_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c00], v[0:1], v[30:31], %[c00]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c01], v[0:1], v[34:35], %[c01]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c02], v[0:1], v[38:39], %[c02]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c00], v[2:3], v[28:29], %[c00]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c01], v[2:3], v[32:33], %[c01]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c02], v[2:3], v[36:37], %[c02]\n\t" \
                ".Lskip_columns_3_group_1_fragment_0_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[0:3], v24 offset:12288\n\t" \
                "s_bitcmp1_b32 %[mask], 1\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_1_fragment_1_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c10], v[4:5], v[30:31], %[c10]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c11], v[4:5], v[34:35], %[c11]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c12], v[4:5], v[38:39], %[c12]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c10], v[6:7], v[28:29], %[c10]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c11], v[6:7], v[32:33], %[c11]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c12], v[6:7], v[36:37], %[c12]\n\t" \
                ".Lskip_columns_3_group_1_fragment_1_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[4:7], v24 offset:16384\n\t" \
                "s_bitcmp1_b32 %[mask], 2\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_1_fragment_2_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c20], v[8:9], v[30:31], %[c20]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c21], v[8:9], v[34:35], %[c21]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c22], v[8:9], v[38:39], %[c22]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c20], v[10:11], v[28:29], %[c20]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c21], v[10:11], v[32:33], %[c21]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c22], v[10:11], v[36:37], %[c22]\n\t" \
                ".Lskip_columns_3_group_1_fragment_2_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[8:11], v24 offset:20480\n\t" \
                "s_bitcmp1_b32 %[mask], 3\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_1_fragment_3_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c30], v[0:1], v[30:31], %[c30]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c31], v[0:1], v[34:35], %[c31]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c32], v[0:1], v[38:39], %[c32]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c30], v[2:3], v[28:29], %[c30]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c31], v[2:3], v[32:33], %[c31]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c32], v[2:3], v[36:37], %[c32]\n\t" \
                ".Lskip_columns_3_group_1_fragment_3_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "s_bitcmp1_b32 %[mask], 4\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_1_fragment_4_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c40], v[4:5], v[30:31], %[c40]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c41], v[4:5], v[34:35], %[c41]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c42], v[4:5], v[38:39], %[c42]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c40], v[6:7], v[28:29], %[c40]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c41], v[6:7], v[32:33], %[c41]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c42], v[6:7], v[36:37], %[c42]\n\t" \
                ".Lskip_columns_3_group_1_fragment_4_%=:\n\t" \
                "s_waitcnt lgkmcnt(0)\n\t" \
                "s_bitcmp1_b32 %[mask], 5\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_1_fragment_5_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c50], v[8:9], v[30:31], %[c50]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c51], v[8:9], v[34:35], %[c51]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c52], v[8:9], v[38:39], %[c52]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c50], v[10:11], v[28:29], %[c50]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c51], v[10:11], v[32:33], %[c51]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c52], v[10:11], v[36:37], %[c52]\n\t" \
                ".Lskip_columns_3_group_1_fragment_5_%=:\n\t" \
                "v_xor_b32 v24, 128, %[pd_lane]\n\t" \
                "v_add_u32 v24, %[lds_base], v24\n\t" \
                "ds_read_b128 v[0:3], v24 offset:0\n\t" \
                "ds_read_b128 v[4:7], v24 offset:4096\n\t" \
                "s_waitcnt vmcnt(0) lgkmcnt(1)\n\t" \
                "ds_read_b128 v[8:11], v24 offset:8192\n\t" \
                "buffer_load_dwordx4 v[28:31], %[qd_base], %[qd], %[qd_row] offen offset:3072\n\t" \
                "buffer_load_dwordx4 v[32:35], v25, %[qd], %[qd_row] offen offset:3072\n\t" \
                "buffer_load_dwordx4 v[36:39], v26, %[qd], %[qd_row] offen offset:3072\n\t" \
                "s_bitcmp1_b32 %[mask], 0\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_2_fragment_0_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c00], v[0:1], v[14:15], %[c00]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c01], v[0:1], v[18:19], %[c01]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c02], v[0:1], v[22:23], %[c02]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c00], v[2:3], v[12:13], %[c00]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c01], v[2:3], v[16:17], %[c01]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c02], v[2:3], v[20:21], %[c02]\n\t" \
                ".Lskip_columns_3_group_2_fragment_0_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[0:3], v24 offset:12288\n\t" \
                "s_bitcmp1_b32 %[mask], 1\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_2_fragment_1_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c10], v[4:5], v[14:15], %[c10]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c11], v[4:5], v[18:19], %[c11]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c12], v[4:5], v[22:23], %[c12]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c10], v[6:7], v[12:13], %[c10]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c11], v[6:7], v[16:17], %[c11]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c12], v[6:7], v[20:21], %[c12]\n\t" \
                ".Lskip_columns_3_group_2_fragment_1_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[4:7], v24 offset:16384\n\t" \
                "s_bitcmp1_b32 %[mask], 2\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_2_fragment_2_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c20], v[8:9], v[14:15], %[c20]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c21], v[8:9], v[18:19], %[c21]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c22], v[8:9], v[22:23], %[c22]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c20], v[10:11], v[12:13], %[c20]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c21], v[10:11], v[16:17], %[c21]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c22], v[10:11], v[20:21], %[c22]\n\t" \
                ".Lskip_columns_3_group_2_fragment_2_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[8:11], v24 offset:20480\n\t" \
                "s_bitcmp1_b32 %[mask], 3\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_2_fragment_3_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c30], v[0:1], v[14:15], %[c30]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c31], v[0:1], v[18:19], %[c31]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c32], v[0:1], v[22:23], %[c32]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c30], v[2:3], v[12:13], %[c30]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c31], v[2:3], v[16:17], %[c31]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c32], v[2:3], v[20:21], %[c32]\n\t" \
                ".Lskip_columns_3_group_2_fragment_3_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "s_bitcmp1_b32 %[mask], 4\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_2_fragment_4_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c40], v[4:5], v[14:15], %[c40]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c41], v[4:5], v[18:19], %[c41]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c42], v[4:5], v[22:23], %[c42]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c40], v[6:7], v[12:13], %[c40]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c41], v[6:7], v[16:17], %[c41]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c42], v[6:7], v[20:21], %[c42]\n\t" \
                ".Lskip_columns_3_group_2_fragment_4_%=:\n\t" \
                "s_waitcnt lgkmcnt(0)\n\t" \
                "s_bitcmp1_b32 %[mask], 5\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_2_fragment_5_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c50], v[8:9], v[14:15], %[c50]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c51], v[8:9], v[18:19], %[c51]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c52], v[8:9], v[22:23], %[c52]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c50], v[10:11], v[12:13], %[c50]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c51], v[10:11], v[16:17], %[c51]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c52], v[10:11], v[20:21], %[c52]\n\t" \
                ".Lskip_columns_3_group_2_fragment_5_%=:\n\t" \
                "v_xor_b32 v24, 192, %[pd_lane]\n\t" \
                "v_add_u32 v24, %[lds_base], v24\n\t" \
                "ds_read_b128 v[0:3], v24 offset:0\n\t" \
                "ds_read_b128 v[4:7], v24 offset:4096\n\t" \
                "s_waitcnt vmcnt(0) lgkmcnt(1)\n\t" \
                ".if %[carry_qd]\n\t" \
                "s_cmp_eq_u32 %[qd_next_row], 0\n\t" \
                "s_cbranch_scc1 .Lno_next_qd_3_%=\n\t" \
                "buffer_load_dwordx4 v[12:15], %[qd_base], %[qd], %[qd_next_row] offen offset:0\n\t" \
                "buffer_load_dwordx4 v[16:19], v25, %[qd], %[qd_next_row] offen offset:0\n\t" \
                "buffer_load_dwordx4 v[20:23], v26, %[qd], %[qd_next_row] offen offset:0\n\t" \
                ".Lno_next_qd_3_%=:\n\t" \
                ".endif\n\t" \
                "ds_read_b128 v[8:11], v24 offset:8192\n\t" \
                "s_bitcmp1_b32 %[mask], 0\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_3_fragment_0_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c00], v[0:1], v[30:31], %[c00]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c01], v[0:1], v[34:35], %[c01]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c02], v[0:1], v[38:39], %[c02]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c00], v[2:3], v[28:29], %[c00]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c01], v[2:3], v[32:33], %[c01]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c02], v[2:3], v[36:37], %[c02]\n\t" \
                ".Lskip_columns_3_group_3_fragment_0_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[0:3], v24 offset:12288\n\t" \
                "s_bitcmp1_b32 %[mask], 1\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_3_fragment_1_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c10], v[4:5], v[30:31], %[c10]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c11], v[4:5], v[34:35], %[c11]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c12], v[4:5], v[38:39], %[c12]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c10], v[6:7], v[28:29], %[c10]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c11], v[6:7], v[32:33], %[c11]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c12], v[6:7], v[36:37], %[c12]\n\t" \
                ".Lskip_columns_3_group_3_fragment_1_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[4:7], v24 offset:16384\n\t" \
                "s_bitcmp1_b32 %[mask], 2\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_3_fragment_2_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c20], v[8:9], v[30:31], %[c20]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c21], v[8:9], v[34:35], %[c21]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c22], v[8:9], v[38:39], %[c22]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c20], v[10:11], v[28:29], %[c20]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c21], v[10:11], v[32:33], %[c21]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c22], v[10:11], v[36:37], %[c22]\n\t" \
                ".Lskip_columns_3_group_3_fragment_2_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[8:11], v24 offset:20480\n\t" \
                "s_bitcmp1_b32 %[mask], 3\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_3_fragment_3_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c30], v[0:1], v[30:31], %[c30]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c31], v[0:1], v[34:35], %[c31]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c32], v[0:1], v[38:39], %[c32]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c30], v[2:3], v[28:29], %[c30]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c31], v[2:3], v[32:33], %[c31]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c32], v[2:3], v[36:37], %[c32]\n\t" \
                ".Lskip_columns_3_group_3_fragment_3_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "s_bitcmp1_b32 %[mask], 4\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_3_fragment_4_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c40], v[4:5], v[30:31], %[c40]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c41], v[4:5], v[34:35], %[c41]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c42], v[4:5], v[38:39], %[c42]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c40], v[6:7], v[28:29], %[c40]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c41], v[6:7], v[32:33], %[c41]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c42], v[6:7], v[36:37], %[c42]\n\t" \
                ".Lskip_columns_3_group_3_fragment_4_%=:\n\t" \
                "s_waitcnt lgkmcnt(0)\n\t" \
                "s_bitcmp1_b32 %[mask], 5\n\t" \
                "s_cbranch_scc0 .Lskip_columns_3_group_3_fragment_5_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c50], v[8:9], v[30:31], %[c50]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c51], v[8:9], v[34:35], %[c51]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c52], v[8:9], v[38:39], %[c52]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c50], v[10:11], v[28:29], %[c50]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c51], v[10:11], v[32:33], %[c51]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c52], v[10:11], v[36:37], %[c52]\n\t" \
                ".Lskip_columns_3_group_3_fragment_5_%=:\n\t" \
                "s_branch .Ldkv_done_%=\n\t" \
                ".Ltwo_columns_%=:\n\t" \
                "v_xor_b32 v24, 0, %[pd_lane]\n\t" \
                "v_add_u32 v24, %[lds_base], v24\n\t" \
                ".if %[carry_qd]\n\t" \
                "ds_read_b128 v[0:3], v24 offset:0\n\t" \
                "ds_read_b128 v[4:7], v24 offset:4096\n\t" \
                "s_cmp_lg_u32 %[qd_row], 0\n\t" \
                "s_cbranch_scc1 .Lreuse_qd_2_%=\n\t" \
                ".endif\n\t" \
                "buffer_load_dwordx4 v[12:15], %[qd_base], %[qd], %[qd_row] offen offset:0\n\t" \
                ".if !%[carry_qd]\n\t" \
                "ds_read_b128 v[0:3], v24 offset:0\n\t" \
                ".endif\n\t" \
                "buffer_load_dwordx4 v[16:19], v25, %[qd], %[qd_row] offen offset:0\n\t" \
                ".if !%[carry_qd]\n\t" \
                "ds_read_b128 v[4:7], v24 offset:4096\n\t" \
                ".endif\n\t" \
                "s_waitcnt vmcnt(0) lgkmcnt(1)\n\t" \
                ".if %[carry_qd]\n\t" \
                "s_branch .Lfirst_qd_ready_2_%=\n\t" \
                ".Lreuse_qd_2_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                ".Lfirst_qd_ready_2_%=:\n\t" \
                ".endif\n\t" \
                "ds_read_b128 v[8:11], v24 offset:8192\n\t" \
                "buffer_load_dwordx4 v[28:31], %[qd_base], %[qd], %[qd_row] offen offset:1024\n\t" \
                "buffer_load_dwordx4 v[32:35], v25, %[qd], %[qd_row] offen offset:1024\n\t" \
                "s_bitcmp1_b32 %[mask], 0\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_0_fragment_0_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c00], v[0:1], v[14:15], %[c00]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c01], v[0:1], v[18:19], %[c01]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c00], v[2:3], v[12:13], %[c00]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c01], v[2:3], v[16:17], %[c01]\n\t" \
                ".Lskip_columns_2_group_0_fragment_0_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[0:3], v24 offset:12288\n\t" \
                "s_bitcmp1_b32 %[mask], 1\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_0_fragment_1_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c10], v[4:5], v[14:15], %[c10]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c11], v[4:5], v[18:19], %[c11]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c10], v[6:7], v[12:13], %[c10]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c11], v[6:7], v[16:17], %[c11]\n\t" \
                ".Lskip_columns_2_group_0_fragment_1_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[4:7], v24 offset:16384\n\t" \
                "s_bitcmp1_b32 %[mask], 2\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_0_fragment_2_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c20], v[8:9], v[14:15], %[c20]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c21], v[8:9], v[18:19], %[c21]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c20], v[10:11], v[12:13], %[c20]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c21], v[10:11], v[16:17], %[c21]\n\t" \
                ".Lskip_columns_2_group_0_fragment_2_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[8:11], v24 offset:20480\n\t" \
                "s_bitcmp1_b32 %[mask], 3\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_0_fragment_3_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c30], v[0:1], v[14:15], %[c30]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c31], v[0:1], v[18:19], %[c31]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c30], v[2:3], v[12:13], %[c30]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c31], v[2:3], v[16:17], %[c31]\n\t" \
                ".Lskip_columns_2_group_0_fragment_3_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "s_bitcmp1_b32 %[mask], 4\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_0_fragment_4_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c40], v[4:5], v[14:15], %[c40]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c41], v[4:5], v[18:19], %[c41]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c40], v[6:7], v[12:13], %[c40]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c41], v[6:7], v[16:17], %[c41]\n\t" \
                ".Lskip_columns_2_group_0_fragment_4_%=:\n\t" \
                "s_waitcnt lgkmcnt(0)\n\t" \
                "s_bitcmp1_b32 %[mask], 5\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_0_fragment_5_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c50], v[8:9], v[14:15], %[c50]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c51], v[8:9], v[18:19], %[c51]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c50], v[10:11], v[12:13], %[c50]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c51], v[10:11], v[16:17], %[c51]\n\t" \
                ".Lskip_columns_2_group_0_fragment_5_%=:\n\t" \
                "v_xor_b32 v24, 64, %[pd_lane]\n\t" \
                "v_add_u32 v24, %[lds_base], v24\n\t" \
                "ds_read_b128 v[0:3], v24 offset:0\n\t" \
                "ds_read_b128 v[4:7], v24 offset:4096\n\t" \
                "s_waitcnt vmcnt(0) lgkmcnt(1)\n\t" \
                "ds_read_b128 v[8:11], v24 offset:8192\n\t" \
                "buffer_load_dwordx4 v[12:15], %[qd_base], %[qd], %[qd_row] offen offset:2048\n\t" \
                "buffer_load_dwordx4 v[16:19], v25, %[qd], %[qd_row] offen offset:2048\n\t" \
                "s_bitcmp1_b32 %[mask], 0\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_1_fragment_0_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c00], v[0:1], v[30:31], %[c00]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c01], v[0:1], v[34:35], %[c01]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c00], v[2:3], v[28:29], %[c00]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c01], v[2:3], v[32:33], %[c01]\n\t" \
                ".Lskip_columns_2_group_1_fragment_0_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[0:3], v24 offset:12288\n\t" \
                "s_bitcmp1_b32 %[mask], 1\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_1_fragment_1_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c10], v[4:5], v[30:31], %[c10]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c11], v[4:5], v[34:35], %[c11]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c10], v[6:7], v[28:29], %[c10]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c11], v[6:7], v[32:33], %[c11]\n\t" \
                ".Lskip_columns_2_group_1_fragment_1_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[4:7], v24 offset:16384\n\t" \
                "s_bitcmp1_b32 %[mask], 2\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_1_fragment_2_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c20], v[8:9], v[30:31], %[c20]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c21], v[8:9], v[34:35], %[c21]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c20], v[10:11], v[28:29], %[c20]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c21], v[10:11], v[32:33], %[c21]\n\t" \
                ".Lskip_columns_2_group_1_fragment_2_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[8:11], v24 offset:20480\n\t" \
                "s_bitcmp1_b32 %[mask], 3\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_1_fragment_3_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c30], v[0:1], v[30:31], %[c30]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c31], v[0:1], v[34:35], %[c31]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c30], v[2:3], v[28:29], %[c30]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c31], v[2:3], v[32:33], %[c31]\n\t" \
                ".Lskip_columns_2_group_1_fragment_3_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "s_bitcmp1_b32 %[mask], 4\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_1_fragment_4_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c40], v[4:5], v[30:31], %[c40]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c41], v[4:5], v[34:35], %[c41]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c40], v[6:7], v[28:29], %[c40]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c41], v[6:7], v[32:33], %[c41]\n\t" \
                ".Lskip_columns_2_group_1_fragment_4_%=:\n\t" \
                "s_waitcnt lgkmcnt(0)\n\t" \
                "s_bitcmp1_b32 %[mask], 5\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_1_fragment_5_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c50], v[8:9], v[30:31], %[c50]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c51], v[8:9], v[34:35], %[c51]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c50], v[10:11], v[28:29], %[c50]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c51], v[10:11], v[32:33], %[c51]\n\t" \
                ".Lskip_columns_2_group_1_fragment_5_%=:\n\t" \
                "v_xor_b32 v24, 128, %[pd_lane]\n\t" \
                "v_add_u32 v24, %[lds_base], v24\n\t" \
                "ds_read_b128 v[0:3], v24 offset:0\n\t" \
                "ds_read_b128 v[4:7], v24 offset:4096\n\t" \
                "s_waitcnt vmcnt(0) lgkmcnt(1)\n\t" \
                "ds_read_b128 v[8:11], v24 offset:8192\n\t" \
                "buffer_load_dwordx4 v[28:31], %[qd_base], %[qd], %[qd_row] offen offset:3072\n\t" \
                "buffer_load_dwordx4 v[32:35], v25, %[qd], %[qd_row] offen offset:3072\n\t" \
                "s_bitcmp1_b32 %[mask], 0\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_2_fragment_0_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c00], v[0:1], v[14:15], %[c00]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c01], v[0:1], v[18:19], %[c01]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c00], v[2:3], v[12:13], %[c00]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c01], v[2:3], v[16:17], %[c01]\n\t" \
                ".Lskip_columns_2_group_2_fragment_0_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[0:3], v24 offset:12288\n\t" \
                "s_bitcmp1_b32 %[mask], 1\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_2_fragment_1_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c10], v[4:5], v[14:15], %[c10]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c11], v[4:5], v[18:19], %[c11]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c10], v[6:7], v[12:13], %[c10]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c11], v[6:7], v[16:17], %[c11]\n\t" \
                ".Lskip_columns_2_group_2_fragment_1_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[4:7], v24 offset:16384\n\t" \
                "s_bitcmp1_b32 %[mask], 2\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_2_fragment_2_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c20], v[8:9], v[14:15], %[c20]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c21], v[8:9], v[18:19], %[c21]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c20], v[10:11], v[12:13], %[c20]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c21], v[10:11], v[16:17], %[c21]\n\t" \
                ".Lskip_columns_2_group_2_fragment_2_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[8:11], v24 offset:20480\n\t" \
                "s_bitcmp1_b32 %[mask], 3\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_2_fragment_3_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c30], v[0:1], v[14:15], %[c30]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c31], v[0:1], v[18:19], %[c31]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c30], v[2:3], v[12:13], %[c30]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c31], v[2:3], v[16:17], %[c31]\n\t" \
                ".Lskip_columns_2_group_2_fragment_3_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "s_bitcmp1_b32 %[mask], 4\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_2_fragment_4_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c40], v[4:5], v[14:15], %[c40]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c41], v[4:5], v[18:19], %[c41]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c40], v[6:7], v[12:13], %[c40]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c41], v[6:7], v[16:17], %[c41]\n\t" \
                ".Lskip_columns_2_group_2_fragment_4_%=:\n\t" \
                "s_waitcnt lgkmcnt(0)\n\t" \
                "s_bitcmp1_b32 %[mask], 5\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_2_fragment_5_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c50], v[8:9], v[14:15], %[c50]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c51], v[8:9], v[18:19], %[c51]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c50], v[10:11], v[12:13], %[c50]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c51], v[10:11], v[16:17], %[c51]\n\t" \
                ".Lskip_columns_2_group_2_fragment_5_%=:\n\t" \
                "v_xor_b32 v24, 192, %[pd_lane]\n\t" \
                "v_add_u32 v24, %[lds_base], v24\n\t" \
                "ds_read_b128 v[0:3], v24 offset:0\n\t" \
                "ds_read_b128 v[4:7], v24 offset:4096\n\t" \
                "s_waitcnt vmcnt(0) lgkmcnt(1)\n\t" \
                ".if %[carry_qd]\n\t" \
                "s_cmp_eq_u32 %[qd_next_row], 0\n\t" \
                "s_cbranch_scc1 .Lno_next_qd_2_%=\n\t" \
                "buffer_load_dwordx4 v[12:15], %[qd_base], %[qd], %[qd_next_row] offen offset:0\n\t" \
                "buffer_load_dwordx4 v[16:19], v25, %[qd], %[qd_next_row] offen offset:0\n\t" \
                ".Lno_next_qd_2_%=:\n\t" \
                ".endif\n\t" \
                "ds_read_b128 v[8:11], v24 offset:8192\n\t" \
                "s_bitcmp1_b32 %[mask], 0\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_3_fragment_0_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c00], v[0:1], v[30:31], %[c00]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c01], v[0:1], v[34:35], %[c01]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c00], v[2:3], v[28:29], %[c00]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c01], v[2:3], v[32:33], %[c01]\n\t" \
                ".Lskip_columns_2_group_3_fragment_0_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[0:3], v24 offset:12288\n\t" \
                "s_bitcmp1_b32 %[mask], 1\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_3_fragment_1_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c10], v[4:5], v[30:31], %[c10]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c11], v[4:5], v[34:35], %[c11]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c10], v[6:7], v[28:29], %[c10]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c11], v[6:7], v[32:33], %[c11]\n\t" \
                ".Lskip_columns_2_group_3_fragment_1_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[4:7], v24 offset:16384\n\t" \
                "s_bitcmp1_b32 %[mask], 2\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_3_fragment_2_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c20], v[8:9], v[30:31], %[c20]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c21], v[8:9], v[34:35], %[c21]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c20], v[10:11], v[28:29], %[c20]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c21], v[10:11], v[32:33], %[c21]\n\t" \
                ".Lskip_columns_2_group_3_fragment_2_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "ds_read_b128 v[8:11], v24 offset:20480\n\t" \
                "s_bitcmp1_b32 %[mask], 3\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_3_fragment_3_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c30], v[0:1], v[30:31], %[c30]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c31], v[0:1], v[34:35], %[c31]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c30], v[2:3], v[28:29], %[c30]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c31], v[2:3], v[32:33], %[c31]\n\t" \
                ".Lskip_columns_2_group_3_fragment_3_%=:\n\t" \
                "s_waitcnt lgkmcnt(1)\n\t" \
                "s_bitcmp1_b32 %[mask], 4\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_3_fragment_4_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c40], v[4:5], v[30:31], %[c40]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c41], v[4:5], v[34:35], %[c41]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c40], v[6:7], v[28:29], %[c40]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c41], v[6:7], v[32:33], %[c41]\n\t" \
                ".Lskip_columns_2_group_3_fragment_4_%=:\n\t" \
                "s_waitcnt lgkmcnt(0)\n\t" \
                "s_bitcmp1_b32 %[mask], 5\n\t" \
                "s_cbranch_scc0 .Lskip_columns_2_group_3_fragment_5_%=\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c50], v[8:9], v[30:31], %[c50]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c51], v[8:9], v[34:35], %[c51]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c50], v[10:11], v[28:29], %[c50]\n\t" \
                "v_mmac_f32_16x16x16_bf16 %[c51], v[10:11], v[32:33], %[c51]\n\t" \
                ".Lskip_columns_2_group_3_fragment_5_%=:\n\t" \
                ".Ldkv_done_%=:\n\t" \
                : [c00] "+&v"(*reinterpret_cast<Float4*>(acc[0][0].x)), \
                [c01] "+&v"(*reinterpret_cast<Float4*>(acc[0][1].x)), \
                [c02] "+&v"(*reinterpret_cast<Float4*>(acc[0][2].x)), \
                [c10] "+&v"(*reinterpret_cast<Float4*>(acc[1][0].x)), \
                [c11] "+&v"(*reinterpret_cast<Float4*>(acc[1][1].x)), \
                [c12] "+&v"(*reinterpret_cast<Float4*>(acc[1][2].x)), \
                [c20] "+&v"(*reinterpret_cast<Float4*>(acc[2][0].x)), \
                [c21] "+&v"(*reinterpret_cast<Float4*>(acc[2][1].x)), \
                [c22] "+&v"(*reinterpret_cast<Float4*>(acc[2][2].x)), \
                [c30] "+&v"(*reinterpret_cast<Float4*>(acc[3][0].x)), \
                [c31] "+&v"(*reinterpret_cast<Float4*>(acc[3][1].x)), \
                [c32] "+&v"(*reinterpret_cast<Float4*>(acc[3][2].x)), \
                [c40] "+&v"(*reinterpret_cast<Float4*>(acc[4][0].x)), \
                [c41] "+&v"(*reinterpret_cast<Float4*>(acc[4][1].x)), \
                [c42] "+&v"(*reinterpret_cast<Float4*>(acc[4][2].x)), \
                [c50] "+&v"(*reinterpret_cast<Float4*>(acc[5][0].x)), \
                [c51] "+&v"(*reinterpret_cast<Float4*>(acc[5][1].x)), \
                [c52] "+&v"(*reinterpret_cast<Float4*>(acc[5][2].x)) CarryOutputs \
                : [mask] "s"(fragment_mask), \
                [columns] "s"(nc), \
                [pd_lane] "v"(pd_lane), [lds_base] "s"(lds_base), \
                [qd] "s"(qd_group_resource), \
                [qd_base] "v"(qd_offset), [carry_qd] "n"(Carry), QdInputs \
                : "scc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11" CarryClobbers, "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39")
                if constexpr (InvLayout == 3) {
                    const unsigned row_offset = unsigned(t - qbegin) * qd_query_bytes;
                    const unsigned next_row   = t + 1 < end ? row_offset + qd_query_bytes : 0u;
                    SAF_DKV_QD_MMAC(1, SAF_DKV_CARRY_INPUTS, SAF_DKV_CARRY_OUTPUTS, );
                } else {
                    SAF_DKV_QD_MMAC(0, SAF_DKV_LEGACY_INPUTS, , SAF_DKV_CARRY_CLOBBERS);
                }
#    undef SAF_DKV_QD_MMAC
#    undef SAF_DKV_CARRY_CLOBBERS
#    undef SAF_DKV_CARRY_OUTPUTS
#    undef SAF_DKV_LEGACY_INPUTS
#    undef SAF_DKV_CARRY_INPUTS
            } else {
#    pragma unroll
                for (int j = 0; j < MAXNC; j++)
                    if (j < nc) {
                        saf_u4e bits = operands[j];
                        DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> qb, db;
                        ((uint32_t*)&qb.x[0])[0] = bits[0];
                        ((uint32_t*)&qb.x[0])[1] = bits[1];
                        ((uint32_t*)&db.x[0])[0] = bits[2];
                        ((uint32_t*)&db.x[0])[1] = bits[3];
#    pragma unroll
                        for (int k = 0; k < KB; k++) {
                            du_mma_sync(acc[k][j], pa[k], db, acc[k][j]);
                            du_mma_sync(acc[k][j], da[k], qb, acc[k][j]);
                        }
                    }
            }
        }
        __syncthreads();  // All P/dS readers finish before the next query rewrites LDS.
        if constexpr (MaskMmac && (!MaskMmac || InvLayout != 3)) {
            const uint64_t address = (uint64_t(uint32_t(qd_group_resource[1])) << 32) | uint32_t(qd_group_resource[0]);
            const uint64_t next    = address + qd_query_bytes;
            qd_group_resource[0]   = uint32_t(next);
            qd_group_resource[1]   = next >> 32;
        }
    }

#    pragma unroll
    for (int k = 0; k < KB; ++k) {
        int key = keybase + k * 16 + r;
        if constexpr (ReorderPools) {
            if (use_pool_plan) key = keybase + pool_order[k * 4 + (r >> 2)] * 4 + (r & 3);
        }
        if (key >= key_end) continue;
#    pragma unroll
        for (int j = 0; j < MAXNC; ++j) {
            if (j >= nc) continue;
            if constexpr (Atomic) {
                auto* address      = partials + size_t(key) * D + (column + j) * 16 + 4 * g;
                saf_floatx4 values = {acc[k][j].x[0], acc[k][j].x[1], acc[k][j].x[2], acc[k][j].x[3]};
#    if defined(__gfx92a__)
                auto* dst = reinterpret_cast<float*>(reinterpret_cast<uint64_t>(address));
#        pragma unroll
                for (int element = 0; element < 4; ++element)
                    values[element] = atomicAdd(dst + element, values[element]);
#    else
                asm volatile(
                    "global_atomic_add_f32_x4 %0, %1, %0, off glc\n\t" "s_waitcnt vmcnt(0)"
                    : "+v"(values)
                    : "v"(reinterpret_cast<uint64_t>(address))
                    : "memory");
#    endif
            } else if constexpr (MaskMmac && NativePd) {
                const size_t tile = ((size_t)query_group * S + key) * D + (column + j) * 16;
                // Each lane naturally holds four adjacent partials in the
                // temporary layout. The ordered reducer restores column order.
                const float4 chunk = make_float4(acc[k][j].x[0], acc[k][j].x[1], acc[k][j].x[2], acc[k][j].x[3]);
                *reinterpret_cast<float4*>(partials + tile + 4 * g) = chunk;
            } else {
#    pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int col                                       = (column + j) * 16 + g + 4 * e;
                    partials[((size_t)query_group * S + key) * D + col] = acc[k][j].x[e];
                }
            }
        }
    }
}

// Keep the original query/duplicate/head MMAC recurrence. A wave reads its
// two 16-key fragments directly, so no CTA-wide P/dS panel or barrier is needed.
template<bool CoarseBitmap, bool DenseInverse = false>
__global__ __launch_bounds__(256, 2) void saf_csa2_dkv_wave(const uint4* packed, const uint32_t* pd, const int* inverse,
                                                            const int* next, float* partials, int T, int S,
                                                            int group_rows, int groups, const int* guard,
                                                            const int* selection, const unsigned* bitmap) {
    if constexpr (!DenseInverse) {
        if (!*guard || csa2_use_slot_gradients(selection)) return;
    }
    constexpr int D = 512, K = 640, H = 64, KeyRows = 32, Columns = 4;
    constexpr int ColumnTiles = D / (256 / 64 * Columns * 16);
    const int lane            = threadIdx.x & 63;
    const int wave            = threadIdx.x >> 6;
    const int row             = lane & 15;
    const int quad            = lane >> 4;
    const int key_tiles       = (S + KeyRows - 1) / KeyRows;
    const int query_words     = (T + 31) / 32;
    for (int owner = blockIdx.x; owner < key_tiles * ColumnTiles * groups; owner += gridDim.x) {
        const int tile         = owner % key_tiles;
        const int column_tiles = (owner / key_tiles % ColumnTiles) * (D / 16 / ColumnTiles) + wave * Columns;
        const int group        = owner / (key_tiles * ColumnTiles);
        const int key_base     = tile * KeyRows;
        const int query_begin  = group * group_rows;
        const int query_end    = min(T, query_begin + group_rows);
        const unsigned* words  = bitmap + size_t(CoarseBitmap ? tile / 3 : tile) * query_words;
        DUFragment<accumulator, 16, 16, 16, float> acc[2][Columns];
#    pragma unroll
        for (int key = 0; key < 2; ++key) {
#    pragma unroll
            for (int col = 0; col < Columns; ++col) du_fill_fragment(acc[key][col], 0.f);
        }
        for (int word = query_begin / 32; word < (query_end + 31) / 32; ++word) {
            unsigned active_queries = words[word];
            while (active_queries) {
                const int query  = word * 32 + __ffs(active_queries) - 1;
                active_queries  &= active_queries - 1;
                if (query < query_begin) continue;
                if (query >= query_end) break;

                const int key = key_base + lane;
                int chain     = 0;
                if (lane < KeyRows && key < S) {
                    if constexpr (DenseInverse)
                        chain = inverse[size_t(query) * S + key];
                    else
                        chain = csa2_find_inverse(inverse, query, key);
                }
                while (__any(chain != 0)) {
                    const int slots[2] = {__shfl(chain, row, 64), __shfl(chain, row + 16, 64)};
                    const int live[2]  = {__any(slots[0] != 0), __any(slots[1] != 0)};
#    pragma unroll 1
                    for (int head = 0; head < H / 16; ++head) {
                        DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> p[2], ds[2];
#    pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            uint4 bits = make_uint4(0, 0, 0, 0);
                            if (slots[k]) {
                                const auto* src = pd + (size_t(query) * K + slots[k] - 1) * H + head * 16 + quad * 4;
                                bits            = *reinterpret_cast<const uint4*>(src);
                            }
                            reinterpret_cast<uint32_t*>(p[k].x)[0]  = (bits.x & 65535u) | (bits.y << 16);
                            reinterpret_cast<uint32_t*>(p[k].x)[1]  = (bits.z & 65535u) | (bits.w << 16);
                            reinterpret_cast<uint32_t*>(ds[k].x)[0] = (bits.x >> 16) | (bits.y & 0xffff0000u);
                            reinterpret_cast<uint32_t*>(ds[k].x)[1] = (bits.z >> 16) | (bits.w & 0xffff0000u);
                        }
#    pragma unroll
                        for (int col = 0; col < Columns; ++col) {
                            const uint4 bits =
                                packed[((size_t(query) * (D / 16) + column_tiles + col) * (H / 16) + head) * 64 + lane];
                            DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> q, dout;
                            reinterpret_cast<uint32_t*>(q.x)[0]    = bits.x;
                            reinterpret_cast<uint32_t*>(q.x)[1]    = bits.y;
                            reinterpret_cast<uint32_t*>(dout.x)[0] = bits.z;
                            reinterpret_cast<uint32_t*>(dout.x)[1] = bits.w;
#    pragma unroll
                            for (int k = 0; k < 2; ++k) {
                                if (live[k]) {
                                    auto value = acc[k][col];
                                    du_mma_sync(value, p[k], dout, value);
                                    du_mma_sync(value, ds[k], q, value);
                                    if (slots[k]) acc[k][col] = value;
                                }
                            }
                        }
                    }
                    if (chain) chain = next[size_t(query) * K + chain - 1];
                }
            }
        }
#    pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int key = key_base + k * 16 + row;
#    pragma unroll
            for (int col = 0; col < Columns; ++col) {
#    pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int channel = (column_tiles + col) * 16 + quad + 4 * e;
                    if (key < S) partials[(size_t(group) * S + key) * D + channel] = acc[k][col].x[e];
                }
            }
        }
    }
}

template<int D, int NT, int KB, int NC, int PH, bool HashedInverse = false, bool UseTileBitmap = false,
         int BitmapKeys = 96, bool TaggedLinks = false>
__device__ __forceinline__ void saf_deterministic_dkv_vector_body(const uint4* packed, const uint32_t* pd,
                                                                  const int* inv, const int* next, float* partial,
                                                                  int T, int H, int K, int S, int rows, int bx, int by,
                                                                  int bz, const unsigned* bitmap) {
    const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6, r = lane & 15, g = lane >> 4;
    constexpr int KR  = KB * 16;
    constexpr int PLD = PH + 4;
    const int keybase = bx * KR, colbase = by * (NT / 64) * NC * 16;
    extern __shared__ hbf16 stage[];
    hbf16* pl = stage;
    hbf16* dl = pl + KR * PLD;
    __shared__ int positions[KR];
    DUFragment<accumulator, 16, 16, 16, float> acc[KB][NC];
#    pragma unroll
    for (int k = 0; k < KB; k++) {
#    pragma unroll
        for (int j = 0; j < NC; j++) du_fill_fragment(acc[k][j], 0.f);
    }
    const int begin = bz * rows, end = min(T, begin + rows);
    const unsigned* query_words = UseTileBitmap ? bitmap + size_t(bx * KR / BitmapKeys) * ((T + 31) / 32) : nullptr;
    int current_word            = -1;
    unsigned pending            = 0;
    for (int t = begin; t < end;) {
        if constexpr (UseTileBitmap) {
            const int word = t >> 5;
            if (word != current_word) {
                current_word = word;
                pending      = query_words[word] & (~0u << (t & 31));
            }
            if (!pending) {
                t = (current_word + 1) * 32;
                continue;
            }
            t = current_word * 32 + __ffs(pending) - 1;
            if (t >= end) break;
            pending &= pending - 1;
        }
        int owner_position = 0;
        if (threadIdx.x < KR) {
            const int key = keybase + threadIdx.x;
            const int position =
                key < S ? (HashedInverse ? csa2_find_inverse(inv, t, key) : inv[size_t(t) * S + key]) : 0;
            if constexpr (TaggedLinks) owner_position = position;
            positions[threadIdx.x] = TaggedLinks ? abs(position) : position;
        }
        if constexpr (!TaggedLinks) __syncthreads();
        while (true) {
            if constexpr (TaggedLinks) {
                // The tile bitmap admits the first iteration. Subsequent iterations
                // enter only after owners report at least one remaining link.
                __syncthreads();
            } else {
                if (!__syncthreads_or(threadIdx.x < KR && positions[threadIdx.x] != 0)) break;
            }
            for (int i = threadIdx.x; i < KR * (PH / 4); i += NT) {
                const int key = i / (PH / 4), h = (i % (PH / 4)) * 4, pos = positions[key];
                uint4 v = make_uint4(0, 0, 0, 0);
                if (pos && h < H) {
                    const uint32_t* src = pd + ((size_t)t * K + pos - 1) * H + h;
                    if (H % 4 == 0 && h + 3 < H)
                        v = *(const uint4*)src;
                    else {
                        unsigned* p = (unsigned*)&v;
#    pragma unroll
                        for (int e = 0; e < 4; e++)
                            if (h + e < H) p[e] = src[e];
                    }
                }
                uint32_t* pp = (uint32_t*)(pl + key * PLD + h);
                uint32_t* dd = (uint32_t*)(dl + key * PLD + h);
                pp[0]        = (v.x & 65535u) | (v.y << 16);
                pp[1]        = (v.z & 65535u) | (v.w << 16);
                dd[0]        = (v.x >> 16) | (v.y & 0xffff0000u);
                dd[1]        = (v.z >> 16) | (v.w & 0xffff0000u);
            }
            __syncthreads();
#    pragma unroll 1
            for (int hb = 0; hb < PH; hb += 16) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa[KB], da[KB];
#    pragma unroll
                for (int k = 0; k < KB; k++) {
                    du_load_matrix_sync(pa[k], pl + k * 16 * PLD + hb, PLD);
                    du_load_matrix_sync(da[k], dl + k * 16 * PLD + hb, PLD);
                }
#    pragma unroll
                for (int j = 0; j < NC; j++) {
                    const int col = colbase + (wave * NC + j) * 16 + r;
                    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> qb, db;
                    uint4 bits = make_uint4(0, 0, 0, 0);
                    if (col < D) bits = packed[(((size_t)t * (D / 16) + col / 16) * (PH / 16) + hb / 16) * 64 + lane];
                    ((uint32_t*)qb.x)[0] = bits.x;
                    ((uint32_t*)qb.x)[1] = bits.y;
                    ((uint32_t*)db.x)[0] = bits.z;
                    ((uint32_t*)db.x)[1] = bits.w;
#    pragma unroll
                    for (int k = 0; k < KB; k++) {
                        DUFragment<accumulator, 16, 16, 16, float> value = acc[k][j];
                        du_mma_sync(value, pa[k], db, value);
                        du_mma_sync(value, da[k], qb, value);
                        if (positions[k * 16 + r]) {
#    pragma unroll
                            for (int e = 0; e < 4; e++) acc[k][j].x[e] = value.x[e];
                        }
                    }
                }
            }
            if constexpr (TaggedLinks) {
                owner_position = owner_position < 0 ? next[(size_t)t * K + (-owner_position - 1)] : 0;
                // The vote retires all stage and position reads before any owner writes
                // the next link. Empty chains advance directly to the next query.
                if (!__syncthreads_or(owner_position != 0)) break;
                if (threadIdx.x < KR) positions[threadIdx.x] = abs(owner_position);
            } else {
                __syncthreads();
                if (threadIdx.x < KR) {
                    const int p = positions[threadIdx.x];
                    if (p) positions[threadIdx.x] = next[(size_t)t * K + p - 1];
                }
                __syncthreads();
            }
        }
        ++t;
    }
#    pragma unroll
    for (int k = 0; k < KB; k++) {
        const int key = keybase + k * 16 + r;
#    pragma unroll
        for (int j = 0; j < NC; j++) {
#    pragma unroll
            for (int e = 0; e < 4; e++) {
                const int col = colbase + (wave * NC + j) * 16 + g + 4 * e;
                if (key < S && col < D) partial[((size_t)bz * S + key) * D + col] = acc[k][j].x[e];
            }
        }
    }
}
// A 64-key owner reuses its packed Q/dO fragments across all duplicate
// positions. Positions stay in the inverse builder's original key order.
template<int TopK, int Heads>
__device__ __forceinline__ void saf_ordered_dkv_chain_tile(const uint4* packed, const uint32_t* pd, const int* inverse,
                                                           const int* next, float* partial, int T, int S, int rows,
                                                           int key_tile, int query_group) {
    constexpr int Width = 512, Threads = 512;
    constexpr int KeyFragments = 4, Keys = 16 * KeyFragments, Columns = 4;
    constexpr int PdStride = Heads + 4, PdElements = Keys * PdStride;
    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int row = lane & 15, quad = lane >> 4;
    const int key_base = key_tile * Keys, column_start = wave * Columns;
    const int query_begin = query_group * rows, query_end = min(T, query_begin + rows);

    bool has_keys = false;
    for (int i = threadIdx.x; i < (query_end - query_begin) * Keys; i += Threads) {
        const int key  = key_base + i % Keys;
        has_keys      |= key < S && inverse[size_t(query_begin + i / Keys) * S + key] != 0;
    }
    if (!__syncthreads_or(has_keys)) {
        for (int i = threadIdx.x; i < Keys * Width; i += Threads) {
            const int key = key_base + i / Width;
            if (key < S) partial[(size_t(query_group) * S + key) * Width + i % Width] = 0.f;
        }
        return;
    }

    __shared__ int positions[Keys];
    extern __shared__ char chain_workspace[];
    auto* prob    = reinterpret_cast<hbf16*>(chain_workspace);
    auto* d_score = prob + PdElements;
    DUFragment<accumulator, 16, 16, 16, float> acc[KeyFragments][Columns];
#    pragma unroll
    for (int key = 0; key < KeyFragments; ++key)
#    pragma unroll
        for (int col = 0; col < Columns; ++col) du_fill_fragment(acc[key][col], 0.f);

#    pragma unroll 1
    for (int query = query_begin; query < query_end; ++query) {
        if (threadIdx.x < Keys) {
            const int key          = key_base + threadIdx.x;
            positions[threadIdx.x] = key < S ? inverse[size_t(query) * S + key] : 0;
        }
        __syncthreads();
        do {
            constexpr int Loads = (Keys * (Heads / 4) + Threads - 1) / Threads;
            uint4 staged[Loads];
#    pragma unroll
            for (int i = 0; i < Loads; ++i) {
                const int element = threadIdx.x + i * Threads;
                const int key     = element / (Heads / 4);
                const int head    = (element % (Heads / 4)) * 4;
                const int pos     = positions[key];
                staged[i]         = pos == 0
                                        ? make_uint4(0, 0, 0, 0)
                                        : *reinterpret_cast<const uint4*>(pd + (size_t(query) * TopK + pos - 1) * Heads + head);
            }
            __builtin_amdgcn_sched_barrier(0);
#    pragma unroll
            for (int i = 0; i < Loads; ++i) {
                const int element = threadIdx.x + i * Threads;
                const int key     = element / (Heads / 4);
                const int head    = (element % (Heads / 4)) * 4;
                const uint4 value = staged[i];
                auto* pp          = reinterpret_cast<uint32_t*>(prob + key * PdStride + head);
                auto* dd          = reinterpret_cast<uint32_t*>(d_score + key * PdStride + head);
                pp[0]             = (value.x & 65535u) | (value.y << 16);
                pp[1]             = (value.z & 65535u) | (value.w << 16);
                dd[0]             = (value.x >> 16) | (value.y & 0xffff0000u);
                dd[1]             = (value.z >> 16) | (value.w & 0xffff0000u);
            }
            __syncthreads();
#    pragma unroll 1
            for (int heads = 0; heads < Heads / 16; ++heads) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> pa[KeyFragments], da[KeyFragments];
#    pragma unroll
                for (int key = 0; key < KeyFragments; ++key) {
                    du_load_matrix_sync(pa[key], prob + key * 16 * PdStride + heads * 16, PdStride);
                    du_load_matrix_sync(da[key], d_score + key * 16 * PdStride + heads * 16, PdStride);
                }
                uint4 operands[Columns];
#    pragma unroll
                for (int col = 0; col < Columns; ++col)
                    operands[col] =
                        packed[((size_t(query) * (Width / 16) + column_start + col) * (Heads / 16) + heads) * 64 +
                               lane];
                __builtin_amdgcn_sched_barrier(0);
#    pragma unroll
                for (int col = 0; col < Columns; ++col) {
                    const uint4 value = operands[col];
                    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> q, dout;
                    reinterpret_cast<uint32_t*>(q.x)[0]    = value.x;
                    reinterpret_cast<uint32_t*>(q.x)[1]    = value.y;
                    reinterpret_cast<uint32_t*>(dout.x)[0] = value.z;
                    reinterpret_cast<uint32_t*>(dout.x)[1] = value.w;
#    pragma unroll
                    for (int key = 0; key < KeyFragments; ++key) {
                        du_mma_sync(acc[key][col], pa[key], dout, acc[key][col]);
                        du_mma_sync(acc[key][col], da[key], q, acc[key][col]);
                    }
                }
            }
            // Retire all LDS readers before either staging area is reused.
            __syncthreads();
            if (threadIdx.x < Keys) {
                const int pos = positions[threadIdx.x];
                if (pos != 0) positions[threadIdx.x] = next[size_t(query) * TopK + pos - 1];
            }
            __syncthreads();
        } while (__syncthreads_or(threadIdx.x < Keys && positions[threadIdx.x] != 0));
    }

#    pragma unroll
    for (int tile = 0; tile < KeyFragments; ++tile) {
        const int key = key_base + tile * 16 + row;
        if (key < S) {
#    pragma unroll
            for (int col = 0; col < Columns; ++col)
#    pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int channel = (column_start + col) * 16 + quad + 4 * i;
                    partial[(size_t(query_group) * S + key) * Width + channel] = acc[tile][col].x[i];
                }
        }
    }
}

template<int TopK, int Heads>
__global__ __launch_bounds__(512, 1) void saf_ordered_dkv_chain(const uint4* packed, const uint32_t* pd,
                                                                const int* inverse, const int* next, float* partial,
                                                                int T, int S, int rows, int groups, const int* guard,
                                                                const int* padding) {
    if ((*guard & 3) != 1 || (padding && ((!*padding) != (Heads == 32)))) return;
    const int key_tiles = (S + 63) / 64;
    for (int tile = blockIdx.x; tile < key_tiles * groups; tile += gridDim.x) {
        saf_ordered_dkv_chain_tile<TopK, Heads>(
            packed, pd, inverse, next, partial, T, S, rows, tile % key_tiles, tile / key_tiles);
        __syncthreads();
    }
}

// Bound the physical fallback grid. Unique finite calls used to launch
// tens of thousands of CTAs that immediately returned. Every logical
// owner is still processed on fallback, with the original exact recurrence.
template<int D, int NT, int KB, int NC, int PH, bool HashedInverse = false, bool UseTileBitmap = false,
         bool RequireNonfinite = false, int BitmapKeys = 96, bool TaggedLinks = false>
__global__ __launch_bounds__(NT, 1) void saf_deterministic_dkv_vector(const uint4* packed, const uint32_t* pd,
                                                                      const int* inv, const int* next, float* partial,
                                                                      int T, int H, int K, int S, int rows, int groups,
                                                                      const int* guard, const int* padding = nullptr,
                                                                      const int* selection   = nullptr,
                                                                      const unsigned* bitmap = nullptr) {
    if (csa2_use_slot_gradients(selection)) return;
    if ((guard && !*guard) || (padding && ((*padding == 0) != (PH == 32)))) return;
    if constexpr (RequireNonfinite) {
        if (!(*guard & 2)) return;
    }
    constexpr int KR = KB * 16, DC = (NT / 64) * NC * 16;
    const int nx = (S + KR - 1) / KR, ny = (D + DC - 1) / DC, total = nx * ny * groups;
    for (int flat = blockIdx.x; flat < total; flat += gridDim.x) {
        const int bx = flat % nx, by = (flat / nx) % ny, bz = flat / (nx * ny);
        saf_deterministic_dkv_vector_body<D, NT, KB, NC, PH, HashedInverse, UseTileBitmap, BitmapKeys, TaggedLinks>(
            packed, pd, inv, next, partial, T, H, K, S, rows, bx, by, bz, bitmap);
        // Retire all LDS readers before this physical CTA reuses its staging.
        __syncthreads();
    }
}

#else
template<int TopK, int Heads>
__global__ void saf_ordered_dkv_chain(const uint4*, const uint32_t*, const int*, const int*, float*, int, int, int, int,
                                      const int*, const int*) {}
template<bool CoarseBitmap, bool DenseInverse = false>
__global__ void saf_csa2_dkv_wave(const uint4*, const uint32_t*, const int*, const int*, float*, int, int, int, int,
                                  const int*, const int*, const unsigned*) {}
template<int D, int NT, int KB, int NC, int PH, bool HashedInverse = false, bool UseTileBitmap = false,
         bool RequireNonfinite = false, int BitmapKeys = 96, bool TaggedLinks = false>
__global__ void saf_deterministic_dkv_vector(const uint4*, const uint32_t*, const int*, const int*, float*, int, int,
                                             int, int, int, int, const int*, const int* = nullptr, const int* = nullptr,
                                             const unsigned* = nullptr) {}
template<int K, int D, int HC = 64, int KB = K == 1024 ? 4 : 6, bool UseFragmentMask = false, bool NativePd = false,
         int InvLayout = 0, int InputHeads = HC, bool Atomic = false, bool QueryBitmap = K == 640, int C4Mode = 0>
__global__ void saf_ordered_dkv_wide(const uint32_t*, const int*, const uint4*, const int*, float*, int*, int, int, int,
                                     const int* = nullptr, const unsigned* = nullptr, const int* = nullptr,
                                     const int* = nullptr) {}
#endif

// Keep the input addresses private while the H32 stats use global-to-LDS
// transfers. The physical head stride remains 64, and only the two live
// waves' rows need copying.
static __global__ void saf_snapshot_padded_nope(const uint4* q, const uint4* k, const uint4* out, const uint4* dout,
                                                const float* lse, uint4* q_copy, uint4* k_copy, uint4* out_copy,
                                                uint4* dout_copy, float* lse_copy, int T, int S, const int* padding) {
    if (*padding) return;
    constexpr int vectors_per_half = 32 * 512 / 8;
    const size_t worker            = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t workers           = size_t(gridDim.x) * blockDim.x;
    for (size_t i = worker; i < size_t(T) * vectors_per_half; i += workers) {
        const size_t offset = i + (i / vectors_per_half) * vectors_per_half;
        const uint4 q_value = q[offset], out_value = out[offset], dout_value = dout[offset];
        q_copy[offset]    = q_value;
        out_copy[offset]  = out_value;
        dout_copy[offset] = dout_value;
    }
    for (size_t i = worker; i < size_t(S) * 512 / 8; i += workers) k_copy[i] = k[i];
    for (size_t i = worker; i < size_t(T) * 32; i += workers) {
        const size_t offset = i + (i & ~size_t(31));
        lse_copy[offset]    = lse[offset];
    }
}

// The Q/dO inputs retain their physical stride of 64. Publish compact
// operands and zero dQ/dSink's inactive heads to preserve the public layout.
template<int Width>
__global__ void saf_pack_ordered_h32(const bf16* q, const bf16* dout, uint4* operands, bf16* dq, float* sink_rows,
                                     const int* padding, int* guard) {
    if (*padding) return;
    const int t = blockIdx.x, lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    const int group = wave % 2, head = group * 16 + (lane >> 4) * 4;
    unsigned nonfinite = 0;
    for (int coltile = wave / 2; coltile < Width / 16; coltile += 2) {
        const int col = coltile * 16 + (lane & 15);
        unsigned x[4], y[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            x[e]       = q[((size_t)t * 64 + head + e) * Width + col];
            y[e]       = col < 512 ? dout[((size_t)t * 64 + head + e) * 512 + col] : 0;
            nonfinite |= (x[e] & 0x7f80) == 0x7f80 || (y[e] & 0x7f80) == 0x7f80;
        }
        operands[(((size_t)t * (Width / 16) + coltile) * 2 + group) * 64 + lane] =
            make_uint4(x[0] | (x[1] << 16), x[2] | (x[3] << 16), y[0] | (y[1] << 16), y[2] | (y[3] << 16));
    }
    if (__any(nonfinite) && lane == 0) atomicOr(guard, Width == 512 ? 2 : 1);
    for (int i = threadIdx.x; i < 32 * Width / 8; i += blockDim.x)
        reinterpret_cast<uint4*>(dq)[((size_t)t * 64 + 32) * Width / 8 + i] = make_uint4(0, 0, 0, 0);
    if (threadIdx.x < 32) sink_rows[(size_t)t * 64 + 32 + threadIdx.x] = 0.0f;
}

__global__ void saf_deterministic_reduce_dkv(const float* partial, bf16* dkv, size_t n, int groups) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)blockDim.x * gridDim.x) {
        float sum = 0.f;
        for (int b = 0; b < groups; ++b) sum += partial[(size_t)b * n + i];
        dkv[i] = hip_dsa_numeric::bf16_rne(sum);
    }
}

// A key tile shares one activity entry across all its columns.
template<bool NativePartial, bool ShiftedC4 = false>
__global__ void saf_ordered_reduce_wide(const float* partial, const int* activity, const int* guard, bf16* dkv, int S,
                                        int D, int groups, int KEYS, const int* selection = nullptr,
                                        const int* padding = nullptr) {
    if (csa2_use_slot_gradients(selection)) return;
    const int tile   = blockIdx.x;
    const int offset = blockIdx.y * 1024 + threadIdx.x * 4;
    if (offset >= KEYS * D) return;
    const int key_start = ShiftedC4 && tile > 0 ? C4KeyTileOrigin + (tile - 1) * KEYS : tile * KEYS;
    const int key_end   = ShiftedC4 && tile == 0 ? C4KeyTileOrigin : S;
    const size_t first  = size_t(key_start) * D + offset;
    const size_t count  = size_t(S) * D;
    if (first >= size_t(key_end) * D) return;
    const bool complete_partials = !activity || *guard != 0;
    float4 sum                   = make_float4(0, 0, 0, 0);
    for (int group = 0; group < groups; ++group) {
        if (complete_partials || activity[group * gridDim.x + tile]) {
            const float4 v  = *reinterpret_cast<const float4*>(partial + group * count + first);
            sum.x          += v.x;
            sum.y          += v.y;
            sum.z          += v.z;
            sum.w          += v.w;
        }
    }
    if constexpr (NativePartial) {
        if (!complete_partials && (!padding || *padding)) {
            const size_t col = (first & ~size_t(15)) + ((first >> 2) & 3);
            dkv[col]         = hip_dsa_numeric::bf16_rne(sum.x);
            dkv[col + 4]     = hip_dsa_numeric::bf16_rne(sum.y);
            dkv[col + 8]     = hip_dsa_numeric::bf16_rne(sum.z);
            dkv[col + 12]    = hip_dsa_numeric::bf16_rne(sum.w);
            return;
        }
    }
    dkv[first]     = hip_dsa_numeric::bf16_rne(sum.x);
    dkv[first + 1] = hip_dsa_numeric::bf16_rne(sum.y);
    dkv[first + 2] = hip_dsa_numeric::bf16_rne(sum.z);
    dkv[first + 3] = hip_dsa_numeric::bf16_rne(sum.w);
}

// Reduce only active query groups, in the same ascending FP32 order as
// saf_ordered_reduce_wide. Each packet is full for the D512 window path.
__global__ void saf_reduce_active_groups_short128(const float* partial, const int* activity, const int* guard,
                                                  bf16* dkv, int S, int groups, const int* selection) {
    if (csa2_use_slot_gradients(selection)) return;
    constexpr int width      = 512;
    constexpr int tile_keys  = 128;
    const int tile           = blockIdx.x;
    const int tid            = threadIdx.x;
    const size_t count       = size_t(S) * width;
    const size_t end         = min(count, size_t(tile + 1) * tile_keys * width);
    const size_t tile_offset = size_t(tile) * tile_keys * width + size_t(blockIdx.y) * 1024;
    if (tile_offset >= end) return;
    const size_t offset = tile_offset + size_t(tid) * 4;
    float4 sum          = make_float4(0.f, 0.f, 0.f, 0.f);
    __shared__ unsigned long long selected;
    const bool complete_partials = *guard != 0;
    for (int base = 0; base < groups; base += 64) {
        const int group = base + tid;
        const bool active =
            tid < 64 && group < groups && (complete_partials || activity[group * gridDim.x + tile] != 0);
        const unsigned long long mask = __ballot(active);
        if (tid == 0) selected = mask;
        __syncthreads();
        unsigned long long remaining = selected;
        while (remaining != 0) {
            const int active_group = base + __ffsll(remaining) - 1;
            if (offset < end) {
                const auto value  = *reinterpret_cast<const float4*>(partial + size_t(active_group) * count + offset);
                sum.x            += value.x;
                sum.y            += value.y;
                sum.z            += value.z;
                sum.w            += value.w;
            }
            remaining &= remaining - 1;
        }
        __syncthreads();
    }
    if (offset < end) {
        const uint64_t bits =
            uint64_t(hip_dsa_numeric::bf16_rne(sum.x)) | (uint64_t(hip_dsa_numeric::bf16_rne(sum.y)) << 16) |
            (uint64_t(hip_dsa_numeric::bf16_rne(sum.z)) << 32) | (uint64_t(hip_dsa_numeric::bf16_rne(sum.w)) << 48);
        *reinterpret_cast<uint64_t*>(dkv + offset) = bits;
    }
}

// Preserve ascending additions while skipping inactive partial groups.
template<int width, int tile_keys = 64, bool NativePartial = false>
__global__ void saf_reduce_active_groups_native(const float* partial, const int* activity, const int* guard, bf16* dkv,
                                                int S, int groups, const int* padding = nullptr) {
    const int tile           = blockIdx.x;
    const int tid            = threadIdx.x;
    const size_t count       = size_t(S) * width;
    const size_t end         = min(count, size_t(tile + 1) * tile_keys * width);
    const size_t tile_offset = size_t(tile) * tile_keys * width + size_t(blockIdx.y) * 1024;
    if (tile_offset >= end) return;
    const size_t offset = tile_offset + size_t(tid) * 4;
    float4 sum          = make_float4(0.f, 0.f, 0.f, 0.f);
    __shared__ unsigned long long selected;
    const bool complete_partials = *guard != 0;
    for (int base = 0; base < groups; base += 64) {
        const int group = base + tid;
        const bool active =
            tid < 64 && group < groups && (complete_partials || activity[group * gridDim.x + tile] != 0);
        const unsigned long long mask = __ballot(active);
        if (tid == 0) selected = mask;
        __syncthreads();
        unsigned long long remaining = selected;
        while (remaining != 0) {
            const int active_group = base + __ffsll(remaining) - 1;
            if (offset < end) {
                const auto value  = *reinterpret_cast<const float4*>(partial + size_t(active_group) * count + offset);
                sum.x            += value.x;
                sum.y            += value.y;
                sum.z            += value.z;
                sum.w            += value.w;
            }
            remaining &= remaining - 1;
        }
        __syncthreads();
    }
    if (offset < end) {
        if constexpr (NativePartial) {
            if (!complete_partials && (!padding || *padding)) {
                const size_t column = (offset & ~size_t(15)) + ((offset >> 2) & 3);
                dkv[column]         = hip_dsa_numeric::bf16_rne(sum.x);
                dkv[column + 4]     = hip_dsa_numeric::bf16_rne(sum.y);
                dkv[column + 8]     = hip_dsa_numeric::bf16_rne(sum.z);
                dkv[column + 12]    = hip_dsa_numeric::bf16_rne(sum.w);
                return;
            }
        }
        const uint64_t bits =
            uint64_t(hip_dsa_numeric::bf16_rne(sum.x)) | (uint64_t(hip_dsa_numeric::bf16_rne(sum.y)) << 16) |
            (uint64_t(hip_dsa_numeric::bf16_rne(sum.z)) << 32) | (uint64_t(hip_dsa_numeric::bf16_rne(sum.w)) << 48);
        *reinterpret_cast<uint64_t*>(dkv + offset) = bits;
    }
}

__global__ void saf_deterministic_reduce_sink(const float* rows, float* sink, int T, int H) {
    if (T < 512) {
        const int h = blockIdx.x * 256 + threadIdx.x;
        if (h < H) {
            float sum = 0.f;
            for (int t = 0; t < T; t++) sum += rows[(size_t)t * H + h];
            sink[h] = sum;
        }
        return;
    }
    const int h = blockIdx.x, tid = threadIdx.x;
    __shared__ float sums[256];
    float sum = 0.f;
    for (size_t t = tid; t < size_t(T); t += 256) sum += rows[t * H + h];
    sums[tid] = sum;
    __syncthreads();
    // Fixed binary tree: each entry has one writer at each level.
    for (int d = 128; d; d >>= 1) {
        if (tid < d) sums[tid] += sums[tid + d];
        __syncthreads();
    }
    if (tid == 0) sink[h] = sums[0];
}

static __device__ __forceinline__ bool saf_nonfinite_bf16x8(uint4 values) {
    const auto nonfinite_word = [](unsigned word) {
        constexpr unsigned exponent = 0x7f80u;
        return (word & exponent) == exponent || ((word >> 16) & exponent) == exponent;
    };
    return nonfinite_word(values.x) || nonfinite_word(values.y) || nonfinite_word(values.z) || nonfinite_word(values.w);
}

// The optional duplicate-chain MMAC assumes that absent positions multiplied
// by zero cannot turn a neighboring key's accumulator into NaN.
template<bool Vectorized>
__global__ void saf_check_duplicate_chain_operands(const bf16* q, const bf16* kv, const bf16* out, const bf16* dout,
                                                   const float* lse, const float* sink, size_t query_values,
                                                   size_t key_values, int H, int* guard) {
    // The stats producer can request ordered fallback after inverse construction.
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const size_t first  = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    bool nonfinite      = false;
    if constexpr (Vectorized) {
        const auto* q_vec    = reinterpret_cast<const uint4*>(q);
        const auto* out_vec  = reinterpret_cast<const uint4*>(out);
        const auto* dout_vec = reinterpret_cast<const uint4*>(dout);
        const auto* kv_vec   = reinterpret_cast<const uint4*>(kv);
        for (size_t i = first; i < query_values / 8; i += stride) {
            nonfinite |= saf_nonfinite_bf16x8(q_vec[i]);
            nonfinite |= saf_nonfinite_bf16x8(out_vec[i]);
            nonfinite |= saf_nonfinite_bf16x8(dout_vec[i]);
        }
        for (size_t i = first; i < key_values / 8; i += stride) nonfinite |= saf_nonfinite_bf16x8(kv_vec[i]);
    } else {
        for (size_t i = first; i < query_values; i += stride) {
            nonfinite |= (q[i] & 0x7f80) == 0x7f80;
            nonfinite |= (out[i] & 0x7f80) == 0x7f80;
            nonfinite |= (dout[i] & 0x7f80) == 0x7f80;
        }
        for (size_t i = first; i < key_values; i += stride) nonfinite |= (kv[i] & 0x7f80) == 0x7f80;
    }
    for (size_t i = first; i < query_values / 512; i += stride) nonfinite |= isnan(lse[i]) || lse[i] == INFINITY;
    if (first < static_cast<size_t>(H)) nonfinite |= isnan(sink[first]) || sink[first] == INFINITY;
    if (__any(nonfinite) && (threadIdx.x & 63) == 0) atomicOr(guard, 2);
}

static __device__ __forceinline__ bool saf_snapshot_nonfinite_bf16x8(uint4 values) {
    const auto nonfinite_word = [](unsigned word) {
        constexpr unsigned exponent = 0x7f80u;
        return ((word & exponent) == exponent) | (((word >> 16) & exponent) == exponent);
    };
    return nonfinite_word(values.x) | nonfinite_word(values.y) | nonfinite_word(values.z) | nonfinite_word(values.w);
}

// Keep private addresses for direct-LDS consumers and validate each value as
// it is copied. The workspace layout is the same as the five original copies.
static __global__ void saf_snapshot_duplicate_chain_operands(const uint4* q, const uint4* kv, const uint4* out,
                                                             const uint4* dout, const float4* lse, const float* sink,
                                                             uint4* snapshot, size_t query_vectors, size_t key_vectors,
                                                             size_t lse_vectors, int heads, int* guard) {
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const size_t first  = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    auto* q_copy        = snapshot;
    auto* kv_copy       = q_copy + query_vectors;
    auto* out_copy      = kv_copy + key_vectors;
    auto* dout_copy     = out_copy + query_vectors;
    auto* lse_copy      = reinterpret_cast<float4*>(dout_copy + query_vectors);
    bool nonfinite      = false;
    for (size_t i = first; i < query_vectors; i += stride) {
        const uint4 q_values     = q[i];
        const uint4 out_values   = out[i];
        const uint4 dout_values  = dout[i];
        q_copy[i]                = q_values;
        out_copy[i]              = out_values;
        dout_copy[i]             = dout_values;
        nonfinite               |= saf_snapshot_nonfinite_bf16x8(q_values) | saf_snapshot_nonfinite_bf16x8(out_values) |
                     saf_snapshot_nonfinite_bf16x8(dout_values);
    }
    for (size_t i = first; i < key_vectors; i += stride) {
        const uint4 values  = kv[i];
        kv_copy[i]          = values;
        nonfinite          |= saf_snapshot_nonfinite_bf16x8(values);
    }
    const auto nonfinite_norm = [](float value) { return isnan(value) || value == INFINITY; };
    for (size_t i = first; i < lse_vectors; i += stride) {
        const float4 values = lse[i];
        lse_copy[i]         = values;
        nonfinite |=
            nonfinite_norm(values.x) | nonfinite_norm(values.y) | nonfinite_norm(values.z) | nonfinite_norm(values.w);
    }
    if (first < static_cast<size_t>(heads)) nonfinite |= nonfinite_norm(sink[first]);
    if (__any(nonfinite) && (threadIdx.x & 63) == 0) atomicOr(guard, 2);
}

static __global__ void saf_tp_finite(const bf16* x, int n, int* guard) {
    bool bad = false;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        bad |= (x[i] & 0x7f80) == 0x7f80;
    if (__any(bad) && (threadIdx.x & 63) == 0) atomicOr(guard, 1 << 28);
}

// D576 TP operands are usually 16-byte aligned. Retain the scalar scan
// for an offset view and catch both Inf and NaN in every BF16 halfword.
static __global__ void saf_tp_finite_vector(const uint4* values, int count, int* guard) {
    bool bad = false;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        bad |= saf_nonfinite_bf16x8(values[i]);
    if (__any(bad) && (threadIdx.x & 63) == 0) atomicOr(guard, 1 << 28);
}

static __global__ void saf_glm_flash_inverse(const int* indices, const int* lengths, int* inverse, int* guard, int keys,
                                             float scale) {
    constexpr int TopK = 2051;
    const int query    = blockIdx.x;
    const int length   = max(0, min(TopK, lengths[query]));
    bool duplicate     = !isfinite(scale) && threadIdx.x == 0;
    for (int slot = threadIdx.x; slot < length; slot += blockDim.x) {
        const int key = indices[size_t(query) * TopK + slot];
        if (key >= 0 && key < keys) duplicate |= atomicCAS(inverse + size_t(query) * keys + key, 0, slot + 1) != 0;
    }
    if (__any(duplicate) && (threadIdx.x & 63) == 0) atomicOr(guard, 1 << 28);
}

namespace ftrain {
namespace dsa {

static __global__ __launch_bounds__(256) void saf_zero_workspace_bytes(unsigned char* memory, size_t bytes) {
    constexpr size_t vector_bytes = sizeof(uint4);
    const auto thread             = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto stride             = size_t(gridDim.x) * blockDim.x;
    const auto prefix             = (0 - reinterpret_cast<uintptr_t>(memory)) & (vector_bytes - 1);
    if (thread < prefix && thread < bytes) memory[thread] = 0;
    if (bytes <= prefix) return;

    auto* vectors           = reinterpret_cast<uint4*>(memory + prefix);
    const auto vector_count = (bytes - prefix) / vector_bytes;
    for (size_t i = thread; i < vector_count; i += stride) vectors[i] = make_uint4(0, 0, 0, 0);
    const auto tail = prefix + vector_count * vector_bytes;
    if (thread < bytes - tail) memory[tail + thread] = 0;
}

void bf16SparseAttnBwdZeroWorkspace(hipStream_t stream, void* memory, std::uint64_t bytes) {
    if (bytes == 0) return;
    hipError_t status;
    // Aligned scalar counters fit in one page. Larger buffers can span
    // multiple virtual-memory mappings in the expandable allocator.
    if (bytes == sizeof(int) && (reinterpret_cast<uintptr_t>(memory) & (alignof(int) - 1)) == 0) {
        status = hipMemsetAsync(memory, 0, bytes, stream);
    } else {
        constexpr unsigned threads = 256;
        const auto blocks          = std::min<std::uint64_t>(1 + (bytes - 1) / (threads * sizeof(uint4)), 1024);
        hipLaunchKernelGGL(
            saf_zero_workspace_bytes, dim3(blocks), threads, 0, stream, static_cast<unsigned char*>(memory), bytes);
        status = hipGetLastError();
    }
    if (status != hipSuccess)
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "Workspace zero-fill failed: %s", hipGetErrorString(status));
}

__global__ __launch_bounds__(256) void saf_reduce_sink_bf16_groups(const bf16* out, const bf16* dout, const float* lse,
                                                                   const float* sink, float* partials, int T, int H,
                                                                   int value_stride, size_t groups) {
    constexpr int waves = 4, lanes = 64, value_width = 512;
    constexpr int rows_per_group = ftrain::dsa::kSparseAttnBwdSinkRowsPerGroup;
    const int lane = threadIdx.x % lanes, wave = threadIdx.x / lanes;
    __shared__ float wave_sums[waves];
    for (size_t block = blockIdx.x; block < groups; block += gridDim.x) {
        const int head     = block % H;
        const size_t first = (block / H) * rows_per_group;
        float wave_sum     = 0.f;
        for (size_t t = first + wave; t < min(first + rows_per_group, size_t(T)); t += waves) {
            const size_t row    = t * H + head;
            const size_t offset = row * value_stride + lane;
            float delta         = 0.f;
#pragma unroll
            for (int col = 0; col < value_width; col += lanes) {
                const float o = __uint_as_float(static_cast<unsigned>(out[offset + col]) << 16);
                const float d = __uint_as_float(static_cast<unsigned>(dout[offset + col]) << 16);
                delta         = fmaf(o, d, delta);
            }
            for (int step = lanes / 2; step > 0; step /= 2) delta += __shfl_down(delta, step, lanes);
            if (lane == 0) {
                float maximum, inverse, sink_probability;
                saf_backward_normalization(lse[row], sink[head], maximum, inverse, sink_probability);
                wave_sum += -sink_probability * delta;
            }
        }
        if (lane == 0) wave_sums[wave] = wave_sum;
        __syncthreads();
        if (threadIdx.x == 0) { partials[block] = (wave_sums[0] + wave_sums[1]) + (wave_sums[2] + wave_sums[3]); }
        __syncthreads();
    }
}

void launchBf16SparseAttnBwdSink(hipStream_t stream, const void* out, const void* dout, const float* lse,
                                 const float* sink, float* partials, float* dsink, int tokens, int heads,
                                 int value_stride) {
    const int groups    = 1 + (tokens - 1) / kSparseAttnBwdSinkRowsPerGroup;
    const size_t blocks = size_t(groups) * heads;
    hipLaunchKernelGGL(saf_reduce_sink_bf16_groups,
                       dim3(std::min(blocks, size_t(65535))),
                       256,
                       0,
                       stream,
                       static_cast<const bf16*>(out),
                       static_cast<const bf16*>(dout),
                       lse,
                       sink,
                       partials,
                       tokens,
                       heads,
                       value_stride,
                       blocks);
    auto status = hipGetLastError();
    if (status != hipSuccess)
        FTRAIN_THROW(
            FTRAIN_STATUS_INTERNAL_ERROR, "long sparse attention dSink launch failed: %s", hipGetErrorString(status));
    hipLaunchKernelGGL(saf_deterministic_reduce_sink, dim3(heads), 256, 0, stream, partials, dsink, groups, heads);
    status = hipGetLastError();
    if (status != hipSuccess)
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "long sparse attention dSink reduction failed: %s",
                     hipGetErrorString(status));
}

__global__ void saf_unpack_pd_on_fallback(uint32_t* pd, const int* lengths, const int* flags, int T,
                                          const int* padding) {
    // The full-head fallback consumes interleaved words. Padded producers
    // already write that format for their compact head group.
    if (!flags[0] || (padding && !*padding)) return;
    constexpr int TopK = 2051, Heads = 64;
    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        const int length = max(0, min(TopK, lengths[t]));
        auto* row        = reinterpret_cast<uint4*>(pd + size_t(t) * TopK * Heads);
        for (int i = threadIdx.x; i < length * (Heads / 4); i += blockDim.x) {
            const auto bits = row[i];
            row[i]          = {(bits.x & 65535u) | (bits.z << 16),
                               (bits.x >> 16) | (bits.z & 0xffff0000u),
                               (bits.y & 65535u) | (bits.w << 16),
                               (bits.y >> 16) | (bits.w & 0xffff0000u)};
        }
    }
}

static __global__ __launch_bounds__(256) void saf_clear_compact_inverse(uint4* output, size_t vectors) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < vectors; i += size_t(gridDim.x) * blockDim.x) {
        output[i] = make_uint4(0, 0, 0, 0);
    }
}

// The bitmap is built from physical IDs. Only integer OR is shared;
// the contractions consume the set bits in fixed query order.

#if FTRAIN_DSA_SUPPORTED_DEVICE

// Each sample is summarized as a bitset of 96-key tiles. Collisions
// underestimate spread and leave the established locality path selected.
template<int K = 640>
static __global__ void csa2_count_key_tiles(const int* indices, const int* lengths, int* selected, int T, int S,
                                            int count_scale) {
    constexpr int Words = 128;
    __shared__ unsigned hits[Words];
    const int t         = int((size_t(blockIdx.x) * T + T / 2) / gridDim.x);
    const int length    = lengths ? max(0, min(K, lengths[t])) : K;
    const unsigned lane = threadIdx.x;
    hits[lane]          = 0;
    __syncthreads();
    for (int p = lane; p < length; p += Words) {
        const int key = indices[size_t(t) * K + p];
        if (key >= 0 && key < S) {
            const unsigned tile = (key / 96) & (Words * 32 - 1);
            atomicOr(hits + tile / 32, 1u << (tile % 32));
        }
    }
    __syncthreads();
    unsigned count = __popc(hits[lane]);
#    pragma unroll
    for (int stride = 32; stride; stride /= 2) count += __shfl_down(count, stride, 64);
    if ((lane & 63) == 0) atomicAdd(selected, int(count) * count_scale);
}

// DTK 7.2's aligned memset may leave the tail of a large inverse buffer
// untouched. Use size_t indexing for the whole extent, including odd tails.
static __global__ void saf_clear_large_inverse(int* inverse, size_t words, const int* selection) {
    if (csa2_use_slot_gradients(selection)) return;
    const size_t thread = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    if ((reinterpret_cast<uintptr_t>(inverse) & 15u) == 0) {
        auto* vectors = reinterpret_cast<uint4*>(inverse);
        for (size_t i = thread; i < words / 4; i += stride) vectors[i] = make_uint4(0, 0, 0, 0);
        if (thread < words % 4) inverse[(words & ~size_t(3)) + thread] = 0;
    } else {
        for (size_t i = thread; i < words; i += stride) inverse[i] = 0;
    }
}

// The slot reducer only reads keys certified by its per-key bitmap. The
// selected path writes their heads and links by sorting each query's original
// positions, so stale, absent entries never need to be read or initialized.
template<int Width, bool HashedInverse, bool DirectSlots = false, bool TrackDuplicates = false, bool PackedSort = false,
         bool OrdinalAware = false>
static __global__ __launch_bounds__(256) void csa2_write_inverse(const int* indices, const int* lengths, int* inverse,
                                                                 int* next, int* flags, int S, const int* selection,
                                                                 unsigned* fallback          = nullptr,
                                                                 const int* ordinal_fallback = nullptr) {
    if constexpr (OrdinalAware) {
        if (!*flags && !*ordinal_fallback && !csa2_use_slot_gradients(selection)) return;
    }
    constexpr int K = Width, Items = K <= 256 ? 1 : 4, Threads = 256;
    // Ten bits hold each slot, including the radix sorter padding.
    constexpr unsigned SlotBits = PackedSort ? 10u : 32u;
    constexpr uint64_t SlotMask = (uint64_t{1} << SlotBits) - 1;
    static_assert(!PackedSort || (K == 640 && HashedInverse && DirectSlots));
    using SortKey = std::conditional_t<PackedSort, uint32_t, uint64_t>;
    using Sort    = hipcub::BlockRadixSort<SortKey, Threads, Items>;
    __shared__ union {
        typename Sort::TempStorage sort;
        SortKey sorted[Threads * Items];
    } scratch;
    const int query         = blockIdx.x;
    const int n             = lengths ? max(0, min(K, lengths[query])) : K;
    const size_t row        = size_t(query) * K;
    int* heads              = inverse + size_t(query) * (HashedInverse ? Csa2HashWords : S);
    const bool direct_slots = DirectSlots && csa2_use_slot_gradients(selection);
    bool row_duplicates     = false;
    if constexpr (!HashedInverse) {
        if (!csa2_use_slot_gradients(selection)) {
            bool duplicate = false;
            for (int slot = threadIdx.x; slot < n; slot += Threads) {
                const int key = indices[row + slot];
                if (key < 0 || key >= S) continue;
                next[row + slot]  = 0;
                duplicate        |= atomicCAS(heads + key, 0, slot + 1) != 0;
            }
            if (!__syncthreads_or(duplicate)) return;
            if (threadIdx.x == 0) atomicOr(flags, 1);
        }
    }
#    if defined(__gfx938__)
    const bool try_unique =
        HashedInverse && K == 640 && DirectSlots && gridDim.x <= 8193 && selection && flags && !direct_slots;
    if constexpr (HashedInverse && K == 640 && DirectSlots) {
        if (try_unique) {
            bool duplicate = false;
            for (int slot = threadIdx.x; slot < n; slot += Threads) {
                const int key = indices[row + slot];
                if (key < 0 || key >= S) continue;
                next[row + slot]  = 0;
                duplicate        |= csa2_insert_unique_inverse<false>(heads, key, slot + 1);
            }
            if (!__syncthreads_or(duplicate)) return;
            if (threadIdx.x == 0) atomicOr(flags, 1);
        }
    }
#    endif
    SortKey keys[Items];
#    pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int slot = threadIdx.x * Items + i;
        const int key  = slot < n ? indices[row + slot] : S;
        keys[i]        = (SortKey(key >= 0 && key < S ? key : S) << SlotBits) | unsigned(slot);
    }
    if constexpr (PackedSort)
        Sort(scratch.sort).SortBlockedToStriped(keys, 0, SlotBits + 32 - __clz(unsigned(S)));
    else
        Sort(scratch.sort).SortBlockedToStriped(keys);
    __syncthreads();
#    pragma unroll
    for (int i = 0; i < Items; ++i) scratch.sorted[i * Threads + threadIdx.x] = keys[i];
    __syncthreads();
#    pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int index = i * Threads + threadIdx.x;
        if (index >= K) continue;
        const SortKey entry = keys[i];
        const int key       = int(entry >> SlotBits);
        if (key >= S) continue;
        const int slot   = int(entry & SlotMask);
        const bool first = index == 0 || (scratch.sorted[index - 1] >> SlotBits) != unsigned(key);
        if (first && !direct_slots) {
            if constexpr (HashedInverse) {
#    if defined(__gfx938__)
                if constexpr (K == 640 && DirectSlots) {
                    if (try_unique)
                        csa2_insert_unique_inverse<true>(heads, key, slot + 1);
                    else
                        csa2_insert_inverse(heads, key, slot + 1);
                } else
#    endif
                    csa2_insert_inverse(heads, key, slot + 1);
            } else
                heads[key] = slot + 1;
        }
        const bool duplicate = index + 1 < K && (scratch.sorted[index + 1] >> SlotBits) == unsigned(key);
        const int link       = duplicate ? int(scratch.sorted[index + 1] & SlotMask) + 1 : 0;
        // Only the first occurrence publishes a directory entry. Encode
        // links from later slots as complements to distinguish them.
        next[row + slot] = direct_slots && !first ? ~link : link;
        if constexpr (HashedInverse) {
            if (duplicate && !csa2_use_slot_gradients(selection)) atomicOr(flags, 1);
            if constexpr (TrackDuplicates) row_duplicates |= duplicate;
        }
    }
    if constexpr (TrackDuplicates) {
        if (direct_slots && __syncthreads_or(row_duplicates) && threadIdx.x == 0) atomicOr(fallback, 1u);
    }
}

// The workspace holds one query batch of FP32 slot gradients and the final
// per-key accumulator. Computation walks the sparse slots in input order and
// reuses each Q/dO fragment across four 16-key MMAC tiles.
static __global__ void csa2_clear_slot_bitmap(uint4* dst, size_t vectors, const int* selection) {
    if (!csa2_use_slot_gradients(selection)) return;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < vectors; i += size_t(gridDim.x) * blockDim.x)
        dst[i] = make_uint4(0, 0, 0, 0);
}
template<int Width>
static __global__ __launch_bounds__(512, 1) void csa2_slot_gradients(const uint32_t* pd, const uint4* packed,
                                                                     const int* indices, const int* lengths,
                                                                     float* slot_gradients, unsigned* bitmap, int words,
                                                                     int begin, int end, int S, const int* selection) {
    if (!csa2_use_slot_gradients(selection)) return;
    constexpr int H = 64, D = 512, K = Width, Slots = 64, Cols = 4, Frags = Slots / 16, Tiles = (K + Slots - 1) / Slots;
    const int lane = threadIdx.x & 63, wave = threadIdx.x / 64;
    for (int tile = blockIdx.x; tile < (end - begin) * Tiles; tile += gridDim.x) {
        const int t   = begin + tile / Tiles;
        const int row = lane & 15, group = lane / 16;
        const int length    = lengths ? max(0, min(K, lengths[t])) : K;
        const int slot_base = (tile % Tiles) * Slots;
        if (slot_base >= length) continue;
        bool valid[Frags];
        DUFragment<accumulator, 16, 16, 16, float> sum[Frags][Cols];
#    pragma unroll
        for (int f = 0; f < Frags; ++f) {
            const int slot = slot_base + f * 16 + row;
            const int key  = slot < length ? indices[size_t(t) * K + slot] : -1;
            valid[f]       = key >= 0 && key < S;
            if (wave == 0 && group == 0 && valid[f])
                atomicOr(bitmap + size_t(key) * words + (t - begin) / 32, 1u << ((t - begin) % 32));
#    pragma unroll
            for (int c = 0; c < Cols; ++c) du_fill_fragment(sum[f][c], 0.f);
        }

        const size_t q_col = size_t(t) * (D / 16) + wave * Cols;
#    pragma unroll 1
        for (int head_tile = 0; head_tile < H / 16; ++head_tile) {
            saf_u4e qd[Cols];
#    pragma unroll
            for (int c = 0; c < Cols; ++c)
                qd[c] = reinterpret_cast<const saf_u4e*>(packed)[((q_col + c) * 4 + head_tile) * 64 + lane];
            saf_u4e stats[Frags];
#    pragma unroll
            for (int f = 0; f < Frags; ++f) {
                stats[f] = {0, 0, 0, 0};
                if (valid[f]) {
                    const size_t pos = (size_t(t) * K + slot_base + f * 16 + row) * H + head_tile * 16 + group * 4;
                    stats[f]         = *reinterpret_cast<const saf_u4e*>(pd + pos);
                }
            }
#    pragma unroll
            for (int f = 0; f < Frags; ++f) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> p, ds;
                auto* p_bits  = reinterpret_cast<unsigned*>(p.x);
                auto* ds_bits = reinterpret_cast<unsigned*>(ds.x);
                const auto v  = stats[f];
                p_bits[0]     = __builtin_amdgcn_perm(v[1], v[0], 0x05040100u);
                p_bits[1]     = __builtin_amdgcn_perm(v[3], v[2], 0x05040100u);
                ds_bits[0]    = __builtin_amdgcn_perm(v[1], v[0], 0x07060302u);
                ds_bits[1]    = __builtin_amdgcn_perm(v[3], v[2], 0x07060302u);
#    pragma unroll
                for (int c = 0; c < Cols; ++c) {
                    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> q, dout;
                    auto* q_bits    = reinterpret_cast<unsigned*>(q.x);
                    auto* dout_bits = reinterpret_cast<unsigned*>(dout.x);
                    q_bits[0]       = qd[c][0];
                    q_bits[1]       = qd[c][1];
                    dout_bits[0]    = qd[c][2];
                    dout_bits[1]    = qd[c][3];
                    du_mma_sync(sum[f][c], p, dout, sum[f][c]);
                    du_mma_sync(sum[f][c], ds, q, sum[f][c]);
                }
            }
        }
#    pragma unroll
        for (int f = 0; f < Frags; ++f) {
            if (valid[f]) {
                const int slot = slot_base + f * 16 + row;
                float* dst     = slot_gradients + (size_t(t - begin) * K + slot) * D + wave * Cols * 16;
#    pragma unroll
                for (int c = 0; c < Cols; ++c) {
                    const auto& x                                 = sum[f][c].x;
                    reinterpret_cast<float4*>(dst)[c * 4 + group] = make_float4(x[0], x[1], x[2], x[3]);
                }
            }
        }
    }
}

// One group of 16 lanes owns one key. Add the selected queries and duplicate
// positions in input order, independent of producer/consumer CTA scheduling.
template<int Width, bool HashedInverse, bool InitializeFirst = true>
static __global__ __launch_bounds__(256, 1) void csa2_gather_slot_gradients(const float* slot_gradients,
                                                                            const int* inverse, const int* next,
                                                                            const unsigned* bitmap, float* accumulator,
                                                                            int words, int S, int begin, int end,
                                                                            const int* selection) {
    if (!csa2_use_slot_gradients(selection)) return;
    constexpr int D = 512, K = Width, Keys = 16, Cols = D / (16 * 4);
    const bool initialize = InitializeFirst && begin == 0;
    const int lane        = threadIdx.x % 16;
    for (int tile_id = blockIdx.x; tile_id < (S + Keys - 1) / Keys; tile_id += gridDim.x) {
        const int key = tile_id * Keys + threadIdx.x / 16;
        if (key >= S) continue;
        const unsigned* selected = bitmap + size_t(key) * words;
        const int limit          = (end - begin + 31) / 32;
        unsigned used            = 0;
        for (int word = 0; word < limit; ++word) used |= selected[word];
        if (!used && !initialize) continue;
        auto* output = reinterpret_cast<float4*>(accumulator + size_t(key) * D);
        float4 sum[Cols];
#    pragma unroll
        for (int c = 0; c < Cols; ++c) sum[c] = initialize ? make_float4(0.f, 0.f, 0.f, 0.f) : output[c * 16 + lane];
        for (int word = 0; word < limit; ++word) {
            unsigned bits = selected[word];
            while (bits) {
                const int query  = begin + word * 32 + __ffs(bits) - 1;
                bits            &= bits - 1;
                int pos =
                    HashedInverse ? csa2_find_inverse<Width>(inverse, query, key) : inverse[size_t(query) * S + key];
                while (pos) {
                    const auto* grad =
                        reinterpret_cast<const float4*>(slot_gradients + (size_t(query - begin) * K + pos - 1) * D);
#    pragma unroll
                    for (int c = 0; c < Cols; ++c) {
                        const float4 src  = grad[c * 16 + lane];
                        sum[c].x         += src.x;
                        sum[c].y         += src.y;
                        sum[c].z         += src.z;
                        sum[c].w         += src.w;
                    }
                    pos = next[size_t(query) * K + pos - 1];
                }
            }
        }
#    pragma unroll
        for (int c = 0; c < Cols; ++c) output[c * 16 + lane] = sum[c];
    }
}
static __global__ void csa2_clear_batch_directory(uint4* dst, size_t vectors, const int* selection,
                                                  unsigned* list_size = nullptr) {
    if (!csa2_use_slot_gradients(selection)) return;
    if (list_size && blockIdx.x == 0 && threadIdx.x < 2) list_size[threadIdx.x] = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < vectors; i += size_t(gridDim.x) * blockDim.x)
        dst[i] = make_uint4(0, 0, 0, 0);
}
constexpr uint16_t Csa2SlotHasLink = uint16_t{1} << 15;

template<int Slots, bool KeyMajor = false, bool CheckDuplicates = false, bool SkipLocal = false,
         bool StreamPayload = false>
static __global__ __launch_bounds__(256, 1) void csa2_slot_gradients_direct(
    const uint32_t* pd, const uint4* packed, const int* indices, const int* lengths, float* slot_gradients,
    unsigned* bitmap, int words, int begin, int end, int S, const int* selection, const int* next = nullptr,
    uint16_t* directory = nullptr, const unsigned* remapped_slots = nullptr, const unsigned* fallback = nullptr) {
    if (!csa2_use_slot_gradients(selection)) return;
    const bool key_major = KeyMajor && (!CheckDuplicates || !*fallback);
    constexpr int H = 64, D = 512, K = 640, Cols = 8, Frags = Slots / 16;
    constexpr int Tiles = (K + Slots - 1) / Slots;
#    if defined(__gfx938__)
    constexpr bool shared_stats = Slots == 64;
#    else
    constexpr bool shared_stats = false;
#    endif
    using StatsDesc          = int __attribute__((ext_vector_type(4)));
    constexpr int LdsVectors = StreamPayload ? 4 * 16 * Cols * 4 : (shared_stats ? 2 * Frags * 64 : 1);
    __shared__ __align__(16) saf_u4e lds_stats[LdsVectors];
    const int lane = threadIdx.x & 63, wave = threadIdx.x / 64;
    const int first_tile   = SkipLocal && !*fallback ? 128 / Slots : 0;
    const int active_tiles = Tiles - first_tile;
    for (int tile = blockIdx.x; tile < (end - begin) * active_tiles; tile += gridDim.x) {
        const int t   = begin + tile / active_tiles;
        const int row = lane & 15, group = lane / 16;
        const int length    = lengths ? max(0, min(K, lengths[t])) : K;
        const int slot_base = (tile % active_tiles + first_tile) * Slots;
        if (slot_base >= length) continue;
        bool valid[Frags];
        DUFragment<accumulator, 16, 16, 16, float> sum[Frags][Cols];
#    pragma unroll
        for (int f = 0; f < Frags; ++f) {
            const int slot = slot_base + f * 16 + row;
            const int key  = slot < length ? indices[size_t(t) * K + slot] : -1;
            valid[f]       = key >= 0 && key < S;
            if (!StreamPayload && !key_major && wave == 0 && group == 0 && valid[f]) {
                const int link = next[size_t(t) * K + slot];
                if (link >= 0) {
                    static_assert(K < Csa2SlotHasLink);
                    directory[size_t(key) * (words * 32) + t - begin] =
                        uint16_t(slot + 1) | (link ? Csa2SlotHasLink : 0);
                    atomicOr(bitmap + size_t(key) * words + (t - begin) / 32, 1u << ((t - begin) % 32));
                }
            }
#    pragma unroll
            for (int c = 0; c < Cols; ++c) du_fill_fragment(sum[f][c], 0.f);
        }

        const auto prefetch = [&](int head) {
            if (wave != 0) return;
            // Make the descriptor local to the slot tile. The full P/dS
            // tensor can exceed the 2 GiB descriptor range at 128K/CP8.
            const auto address   = reinterpret_cast<uintptr_t>(pd + (size_t(t) * K + slot_base) * H);
            const int low        = __builtin_amdgcn_readfirstlane(unsigned(address));
            const int high       = __builtin_amdgcn_readfirstlane(unsigned(address >> 32));
            const StatsDesc desc = {low, high | 0x40000000, int(0x80000000u), 0x00020000};
#    pragma unroll
            for (int f = 0; f < Frags; ++f) {
                const int offset = valid[f] ? ((f * 16 + row) * H + head * 16 + group * 4) * int(sizeof(unsigned)) : -1;
                const unsigned dst = __builtin_amdgcn_readfirstlane(
                    static_cast<unsigned>(reinterpret_cast<uintptr_t>(lds_stats + ((head & 1) * Frags + f) * 64)));
                asm volatile(
                    "s_mov_b32 m0, %1\n\ts_nop 0\n\t" "buffer_load_dwordx4 %0, %2, 0 offen lds" ::"v"(offset),
                    "s"(dst),
                    "s"(desc)
                    : "m0", "memory");
            }
        };
        if constexpr (shared_stats) prefetch(0);
        const size_t q_col = size_t(t) * (D / 16) + wave * Cols;
#    pragma unroll 1
        for (int head_tile = 0; head_tile < H / 16; ++head_tile) {
            if constexpr (shared_stats) {
                // The CTA barrier retires all reads of the earlier LDS
                // tile before its storage can be reused by the producer.
                asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
                if (head_tile + 1 < H / 16) prefetch(head_tile + 1);
                // The final head uses stage one. This barrier also retires
                // the last stage-zero reads before the next slot tile.
            }
            saf_u4e qd[Cols];
#    pragma unroll
            for (int c = 0; c < Cols; ++c)
                qd[c] = reinterpret_cast<const saf_u4e*>(packed)[((q_col + c) * 4 + head_tile) * 64 + lane];
            saf_u4e stats[Frags];
#    pragma unroll
            for (int f = 0; f < Frags; ++f) {
                stats[f] = {0, 0, 0, 0};
                if constexpr (shared_stats) {
                    stats[f] = lds_stats[((head_tile & 1) * Frags + f) * 64 + lane];
                } else if (valid[f]) {
                    const size_t pos = (size_t(t) * K + slot_base + f * 16 + row) * H + head_tile * 16 + group * 4;
                    stats[f]         = *reinterpret_cast<const saf_u4e*>(pd + pos);
                }
            }
#    pragma unroll
            for (int f = 0; f < Frags; ++f) {
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> p, ds;
                auto* p_bits  = reinterpret_cast<unsigned*>(p.x);
                auto* ds_bits = reinterpret_cast<unsigned*>(ds.x);
                const auto v  = stats[f];
                p_bits[0]     = __builtin_amdgcn_perm(v[1], v[0], 0x05040100u);
                p_bits[1]     = __builtin_amdgcn_perm(v[3], v[2], 0x05040100u);
                ds_bits[0]    = __builtin_amdgcn_perm(v[1], v[0], 0x07060302u);
                ds_bits[1]    = __builtin_amdgcn_perm(v[3], v[2], 0x07060302u);
#    pragma unroll
                for (int c = 0; c < Cols; ++c) {
                    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> q, dout;
                    auto* q_bits    = reinterpret_cast<unsigned*>(q.x);
                    auto* dout_bits = reinterpret_cast<unsigned*>(dout.x);
                    q_bits[0]       = qd[c][0];
                    q_bits[1]       = qd[c][1];
                    dout_bits[0]    = qd[c][2];
                    dout_bits[1]    = qd[c][3];
                    du_mma_sync(sum[f][c], p, dout, sum[f][c]);
                    du_mma_sync(sum[f][c], ds, q, sum[f][c]);
                }
            }
        }
        if constexpr (StreamPayload) {
            static_assert(Slots == 64 && !KeyMajor);
            constexpr int Vectors         = Cols * 4;
            constexpr int FragmentVectors = 16 * Vectors;
            auto* exchange                = lds_stats + wave * FragmentVectors;
            const auto index              = [](int r, int c) { return r * Vectors + (c ^ (r & 7)); };

            // All waves have consumed the final P/dS stage before it is
            // replaced by the first wave's exchange region.
            __syncthreads();
#    pragma unroll
            for (int f = 0; f < Frags; ++f) {
                const unsigned valid_rows = static_cast<unsigned>(__ballot(valid[f]));
                if (valid[f]) {
#    pragma unroll
                    for (int c = 0; c < Cols; ++c) {
                        const auto& x                       = sum[f][c].x;
                        const float4 payload                = make_float4(x[0], x[1], x[2], x[3]);
                        exchange[index(row, c * 4 + group)] = __builtin_bit_cast(saf_u4e, payload);
                    }
                }
                // Producer and consumer use the same wave and disjoint
                // exchange regions. Retire its writes before the transpose.
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#    pragma unroll
                for (int packet = 0; packet < FragmentVectors; packet += 64) {
                    const int linear  = packet + lane;
                    const int dst_row = linear / Vectors;
                    const int dst_col = linear % Vectors;
                    if (valid_rows & (1u << dst_row)) {
                        const auto data  = exchange[index(dst_row, dst_col)];
                        const int slot   = slot_base + f * 16 + dst_row;
                        const size_t dst = (size_t(t - begin) * K + slot) * D + wave * Cols * 16;
                        __builtin_nontemporal_store(data, reinterpret_cast<saf_u4e*>(slot_gradients + dst) + dst_col);
                    }
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            }
        } else {
#    pragma unroll
            for (int f = 0; f < Frags; ++f) {
                if (valid[f]) {
                    const int slot           = slot_base + f * 16 + row;
                    const size_t source_slot = size_t(t - begin) * K + slot;
                    const size_t output_slot = key_major ? remapped_slots[source_slot] : source_slot;
                    float* dst               = slot_gradients + output_slot * D + wave * Cols * 16;
#    pragma unroll
                    for (int c = 0; c < Cols; ++c) {
                        const auto& x        = sum[f][c].x;
                        const float4 payload = make_float4(x[0], x[1], x[2], x[3]);
                        if constexpr (StreamPayload) {
                            const auto bits = __builtin_bit_cast(saf_u4e, payload);
                            __builtin_nontemporal_store(bits, reinterpret_cast<saf_u4e*>(dst) + c * 4 + group);
                        } else {
                            reinterpret_cast<float4*>(dst)[c * 4 + group] = payload;
                        }
                    }
                }
            }
        }
    }
}

// One lane group owns one key. Add the selected queries and duplicate
// positions in input order, independent of producer/consumer CTA scheduling.
template<int K = 640, int Lanes = 32, bool PrefetchFour = false>
static __device__ __forceinline__ void csa2_gather_slot_gradients_direct_body(const float* slot_gradients,
                                                                              const int* inverse, const int* next,
                                                                              const unsigned* bitmap,
                                                                              float* accumulator, int words, int S,
                                                                              int begin, int end, bool first_chunk) {
    const bool initialize = begin == 0 && first_chunk;
    constexpr int D = 512, Keys = 256 / Lanes, Cols = D / (Lanes * 4);
    const int lane = threadIdx.x % Lanes;
    for (int tile_id = blockIdx.x; tile_id < (S + Keys - 1) / Keys; tile_id += gridDim.x) {
        int key = tile_id * Keys + threadIdx.x / Lanes;
#    if defined(__gfx938__)
        if constexpr (PrefetchFour) key = __builtin_amdgcn_readfirstlane(key);
#    endif
        if (key >= S) continue;
        const unsigned* selected = bitmap + size_t(key) * words;
        const int limit          = (end - begin + 31) / 32;
        unsigned used            = 0;
        for (int word = 0; word < limit; ++word) used |= selected[word];
        if (!used && !initialize) continue;
        auto* output = reinterpret_cast<float4*>(accumulator + size_t(key) * D);
        float4 sum[Cols];
#    pragma unroll
        for (int c = 0; c < Cols; ++c) sum[c] = initialize ? make_float4(0.f, 0.f, 0.f, 0.f) : output[c * Lanes + lane];
#    if defined(__gfx938__)
        if constexpr (K == 640 && Lanes == 64) {
            using Vector4   = unsigned __attribute__((ext_vector_type(4)));
            const auto* row = reinterpret_cast<const uint16_t*>(inverse) + size_t(key) * words * 32;
            const auto add  = [&](float4 lo, float4 hi) {
                sum[0].x += lo.x;
                sum[0].y += lo.y;
                sum[0].z += lo.z;
                sum[0].w += lo.w;
                sum[1].x += hi.x;
                sum[1].y += hi.y;
                sum[1].z += hi.z;
                sum[1].w += hi.w;
            };
            const auto linked = [&](int query, unsigned entry) {
                if (!(entry & Csa2SlotHasLink)) return;
                int pos           = entry & (Csa2SlotHasLink - 1);
                const auto* links = next + size_t(begin + query) * K;
                for (;;) {
                    const int link = links[pos - 1];
                    pos            = link < 0 ? ~link : link;
                    if (!pos) break;
                    const auto* grad =
                        reinterpret_cast<const float4*>(slot_gradients + (size_t(query) * K + pos - 1) * D);
                    add(grad[lane], grad[Lanes + lane]);
                }
            };
            for (int word = 0; word < limit; word += 2) {
                unsigned long long bits = selected[word];
                if (word + 1 < limit) bits |= static_cast<unsigned long long>(selected[word + 1]) << 32;
                while (bits) {
                    if constexpr (PrefetchFour) {
                        if (__popcll(bits) >= 4) {
                            const int q0        = word * 32 + __ffsll(bits) - 1;
                            bits               &= bits - 1;
                            const int q1        = word * 32 + __ffsll(bits) - 1;
                            bits               &= bits - 1;
                            const int q2        = word * 32 + __ffsll(bits) - 1;
                            bits               &= bits - 1;
                            const int q3        = word * 32 + __ffsll(bits) - 1;
                            bits               &= bits - 1;
                            const unsigned e0   = row[q0];
                            const unsigned e1   = row[q1];
                            const unsigned e2   = row[q2];
                            const unsigned e3   = row[q3];
                            const auto payload  = [&](int q, unsigned e) {
                                const int pos = e & (Csa2SlotHasLink - 1);
                                return reinterpret_cast<const float4*>(slot_gradients + (size_t(q) * K + pos - 1) * D);
                            };
                            const auto* g0   = payload(q0, e0);
                            const auto* g1   = payload(q1, e1);
                            const auto* g2   = payload(q2, e2);
                            const auto* g3   = payload(q3, e3);
                            const float4 g00 = g0[lane], g01 = g0[Lanes + lane];
                            const float4 g10 = g1[lane], g11 = g1[Lanes + lane];
                            const float4 g20 = g2[lane], g21 = g2[Lanes + lane];
                            const float4 g30 = g3[lane], g31 = g3[Lanes + lane];
                            asm volatile("" ::"v"(__builtin_bit_cast(Vector4, g00)),
                                         "v"(__builtin_bit_cast(Vector4, g01)),
                                         "v"(__builtin_bit_cast(Vector4, g10)),
                                         "v"(__builtin_bit_cast(Vector4, g11)),
                                         "v"(__builtin_bit_cast(Vector4, g20)),
                                         "v"(__builtin_bit_cast(Vector4, g21)),
                                         "v"(__builtin_bit_cast(Vector4, g30)),
                                         "v"(__builtin_bit_cast(Vector4, g31))
                                         : "memory");
                            add(g00, g01);
                            linked(q0, e0);
                            add(g10, g11);
                            linked(q1, e1);
                            add(g20, g21);
                            linked(q2, e2);
                            add(g30, g31);
                            linked(q3, e3);
                            continue;
                        }
                    }
                    const int first  = word * 32 + __ffsll(bits) - 1;
                    bits            &= bits - 1;
                    if (!bits) {
                        const unsigned entry = row[first];
                        const int pos        = entry & (Csa2SlotHasLink - 1);
                        const auto* grad =
                            reinterpret_cast<const float4*>(slot_gradients + (size_t(first) * K + pos - 1) * D);
                        add(grad[lane], grad[Lanes + lane]);
                        linked(first, entry);
                        break;
                    }
                    const int second        = word * 32 + __ffsll(bits) - 1;
                    bits                   &= bits - 1;
                    const unsigned entry_a  = row[first];
                    const unsigned entry_b  = row[second];
                    const int pos_a         = entry_a & (Csa2SlotHasLink - 1);
                    const int pos_b         = entry_b & (Csa2SlotHasLink - 1);
                    const auto* grad_a =
                        reinterpret_cast<const float4*>(slot_gradients + (size_t(first) * K + pos_a - 1) * D);
                    const auto* grad_b =
                        reinterpret_cast<const float4*>(slot_gradients + (size_t(second) * K + pos_b - 1) * D);
                    // Each named payload stays in a vector register. Require
                    // both independent loads before the ordered additions.
                    const float4 a0 = grad_a[lane], a1 = grad_a[Lanes + lane];
                    const float4 b0 = grad_b[lane], b1 = grad_b[Lanes + lane];
                    asm volatile("" ::"v"(__builtin_bit_cast(Vector4, a0)),
                                 "v"(__builtin_bit_cast(Vector4, a1)),
                                 "v"(__builtin_bit_cast(Vector4, b0)),
                                 "v"(__builtin_bit_cast(Vector4, b1))
                                 : "memory");
                    add(a0, a1);
                    linked(first, entry_a);
                    add(b0, b1);
                    linked(second, entry_b);
                }
            }
        } else
#    endif
            for (int word = 0; word < limit; ++word) {
                unsigned bits = selected[word];
                while (bits) {
                    const int query        = begin + word * 32 + __ffs(bits) - 1;
                    bits                  &= bits - 1;
                    const auto* directory  = reinterpret_cast<const uint16_t*>(inverse);
                    const uint16_t entry   = directory[size_t(key) * (words * 32) + query - begin];
                    int pos                = entry & (Csa2SlotHasLink - 1);
                    const bool has_link    = (entry & Csa2SlotHasLink) != 0;
                    while (pos) {
                        const auto* grad =
                            reinterpret_cast<const float4*>(slot_gradients + (size_t(query - begin) * K + pos - 1) * D);
#    pragma unroll
                        for (int c = 0; c < Cols; ++c) {
                            const float4 src  = grad[c * Lanes + lane];
                            sum[c].x         += src.x;
                            sum[c].y         += src.y;
                            sum[c].z         += src.z;
                            sum[c].w         += src.w;
                        }
                        if (!has_link) break;
                        pos = next[size_t(query) * K + pos - 1];
                        pos = pos < 0 ? ~pos : pos;
                    }
                }
            }
#    pragma unroll
        for (int c = 0; c < Cols; ++c) output[c * Lanes + lane] = sum[c];
    }
}

template<int K = 640, int Lanes = 32, bool PrefetchFour = false>
static __global__ __launch_bounds__(256, 1) void csa2_gather_slot_gradients_direct(
    const float* gradients, const int* inverse, const int* next, const unsigned* bitmap, float* accumulator, int words,
    int S, int begin, int end, const int* selection, bool first_chunk = true) {
    if (!csa2_use_slot_gradients(selection)) return;
    csa2_gather_slot_gradients_direct_body<K, Lanes, PrefetchFour>(
        gradients, inverse, next, bitmap, accumulator, words, S, begin, end, first_chunk);
}

// Record the first slot for each (key, query). The inverse builder links
// any repeated slots in their original order.
template<bool CheckDuplicates, bool SkipProvedLocal = false>
static __global__ void csa2_make_batch_slot_directory(const int* indices, const int* lengths, const int* next,
                                                      uint16_t* directory, unsigned* bitmap, unsigned* duplicate_flag,
                                                      int words, int begin, int S, const int* selection,
                                                      const unsigned* fallback) {
    if (!csa2_use_slot_gradients(selection) || (CheckDuplicates && *fallback)) return;
    constexpr int K     = 640;
    const int local_row = blockIdx.x;
    const int t         = begin + local_row;
    const int length    = lengths ? max(0, min(K, lengths[t])) : K;
    bool has_duplicate  = false;
    const int first     = SkipProvedLocal && !*fallback ? 128 : 0;
    for (int slot = first + threadIdx.x; slot < length; slot += blockDim.x) {
        const size_t p = size_t(t) * K + slot;
        const int key  = indices[p];
        if (key < 0 || key >= S) continue;
        const int link = next[p];
        if (link < 0) continue;
        has_duplicate                                     |= link != 0;
        directory[size_t(key) * (words * 32) + local_row]  = uint16_t(slot + 1) | (link ? Csa2SlotHasLink : 0);
        atomicOr(bitmap + size_t(key) * words + local_row / 32, 1u << (local_row % 32));
    }
    if constexpr (!SkipProvedLocal) {
        if (__syncthreads_or(has_duplicate) && threadIdx.x == 0) atomicOr(duplicate_flag, 1u);
    }
}

// Allocate one contiguous gradient range per key. Lanes reserve consecutive
// query ranges so the consumer adds in the same order as the bitmap gather.
template<bool CheckDuplicates>
static __global__ __launch_bounds__(256, 1) void csa2_build_slot_list(const uint16_t* directory, const unsigned* bitmap,
                                                                      uint2* bounds, unsigned* slots,
                                                                      unsigned* list_size, const int* next, int begin,
                                                                      int words, int rows, int S, const int* selection,
                                                                      const unsigned* fallback) {
    if (!csa2_use_slot_gradients(selection) || (CheckDuplicates && *fallback)) return;
    constexpr int K = 640, Threads = 256, Lanes = 4, Keys = Threads / Lanes;
    using Scan = hipcub::BlockScan<unsigned, Threads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ unsigned block_base;
    const int key                 = blockIdx.x * Keys + threadIdx.x / Lanes;
    const int lane                = threadIdx.x % Lanes;
    const int limit               = (rows + 31) / 32;
    const int per_lane            = (limit + Lanes - 1) / Lanes;
    const int first_word          = lane * per_lane;
    const int last_word           = min(first_word + per_lane, limit);
    const unsigned* selected      = key < S ? bitmap + size_t(key) * words : nullptr;
    unsigned count                = 0;
    const uint16_t* key_directory = selected ? directory + size_t(key) * (words * 32) : nullptr;
    if (selected) {
        for (int word = first_word; word < last_word; ++word) count += __popc(selected[word]);
    }
    if (selected && list_size[1]) {
        for (int word = first_word; word < last_word; ++word) {
            unsigned bits = selected[word];
            while (bits) {
                const int query       = word * 32 + __ffs(bits) - 1;
                bits                 &= bits - 1;
                const unsigned entry  = key_directory[query];
                if (!(entry & Csa2SlotHasLink)) continue;
                const auto* links = next + size_t(begin + query) * K;
                int pos           = entry & (Csa2SlotHasLink - 1);
                for (;;) {
                    const int link = links[pos - 1];
                    pos            = link < 0 ? ~link : link;
                    if (!pos) break;
                    ++count;
                }
            }
        }
    }
    unsigned key_count = count;
#    pragma unroll
    for (int step = 1; step < Lanes; step *= 2) key_count += __shfl_xor(key_count, step, Lanes);
    unsigned offset, total;
    Scan(scan).ExclusiveSum(count, offset, total);
    if (threadIdx.x == 0) block_base = total ? atomicAdd(list_size, total) : 0;
    __syncthreads();
    if (key >= S) return;
    unsigned position = block_base + offset;
    if (lane == 0) bounds[key] = make_uint2(position, key_count);
    if (!count) return;
    for (int word = first_word; word < last_word; ++word) {
        unsigned bits = selected[word];
        while (bits) {
            const int query        = word * 32 + __ffs(bits) - 1;
            bits                  &= bits - 1;
            const unsigned entry   = key_directory[query];
            const unsigned base    = query * K;
            int pos                = entry & (Csa2SlotHasLink - 1);
            slots[base + pos - 1]  = position++;
            if (entry & Csa2SlotHasLink) {
                const auto* links = next + size_t(begin + query) * K;
                for (;;) {
                    const int link = links[pos - 1];
                    pos            = link < 0 ? ~link : link;
                    if (!pos) break;
                    slots[base + pos - 1] = position++;
                }
            }
        }
    }
}

template<int Lanes, int Prefetch>
static __device__ __forceinline__ void csa2_gather_slot_list_body(const float4* slot_gradients, const uint2* bounds,
                                                                  float4* accumulator, int S, int begin) {
    constexpr int D = 512, Keys = 256 / Lanes, Cols = D / (Lanes * 4);
    const int lane = threadIdx.x % Lanes;
    for (int group = blockIdx.x; group < (S + Keys - 1) / Keys; group += gridDim.x) {
        const int key = group * Keys + threadIdx.x / Lanes;
        if (key >= S) continue;
        const auto range = bounds[key];
        if (!range.y && begin) continue;
        auto* output = accumulator + size_t(key) * (D / 4);
        float4 sum[Cols];
#    pragma unroll
        for (int c = 0; c < Cols; ++c) sum[c] = begin ? output[c * Lanes + lane] : make_float4(0.f, 0.f, 0.f, 0.f);
        const auto add_slot = [&](unsigned slot) {
            const auto* grad = slot_gradients + size_t(slot) * (D / 4);
#    pragma unroll
            for (int c = 0; c < Cols; ++c) {
                const float4 v  = grad[c * Lanes + lane];
                sum[c].x       += v.x;
                sum[c].y       += v.y;
                sum[c].z       += v.z;
                sum[c].w       += v.w;
            }
        };
        // Issue independent vector loads before adding slots in their original order.
        unsigned i = 0;
        for (; i + Prefetch <= range.y; i += Prefetch) {
            float4 values[Prefetch][Cols];
#    pragma unroll
            for (int q = 0; q < Prefetch; ++q) {
                const auto* grad = slot_gradients + size_t(range.x + i + q) * (D / 4);
#    pragma unroll
                for (int c = 0; c < Cols; ++c) values[q][c] = grad[c * Lanes + lane];
            }
#    pragma unroll
            for (int q = 0; q < Prefetch; ++q) {
#    pragma unroll
                for (int c = 0; c < Cols; ++c) {
                    const auto v  = values[q][c];
                    sum[c].x     += v.x;
                    sum[c].y     += v.y;
                    sum[c].z     += v.z;
                    sum[c].w     += v.w;
                }
            }
        }
        for (; i < range.y; ++i) add_slot(range.x + i);
#    pragma unroll
        for (int c = 0; c < Cols; ++c) output[c * Lanes + lane] = sum[c];
    }
}
template<int Lanes, int Prefetch>
static __global__ __launch_bounds__(256, 1) void csa2_gather_slot_list(const float4* gradients, const uint2* bounds,
                                                                       float4* accumulator, int S, int begin,
                                                                       const int* selection) {
    if (!csa2_use_slot_gradients(selection)) return;
    csa2_gather_slot_list_body<Lanes, Prefetch>(gradients, bounds, accumulator, S, begin);
}

static __global__ __launch_bounds__(256, 1) void csa2_gather_short_slots(
    const float* gradients, const uint2* bounds, const uint16_t* directory, const int* next, const unsigned* bitmap,
    float* accumulator, int words, int S, int begin, int end, const int* selection, const unsigned* fallback) {
    if (!csa2_use_slot_gradients(selection)) return;
    if (*fallback) {
        csa2_gather_slot_gradients_direct_body<640, 64>(
            gradients, reinterpret_cast<const int*>(directory), next, bitmap, accumulator, words, S, begin, end, true);
    } else {
        csa2_gather_slot_list_body<32, 2>(
            reinterpret_cast<const float4*>(gradients), bounds, reinterpret_cast<float4*>(accumulator), S, begin);
    }
}

// The slot gradients retain the MMAC lane order to permit packed stores
// and packed gathers. Transpose the four elements only when casting dKV.
template<bool SkipLocal = false, bool Always = false>
static __global__ __launch_bounds__(256) void csa2_cast_slot_accumulator(const float4* accumulator, bf16* out,
                                                                         size_t packets, const int* selection,
                                                                         const int* local_fallback = nullptr,
                                                                         size_t local_packets      = 0) {
    if (!Always && !csa2_use_slot_gradients(selection)) return;
    const size_t first = SkipLocal && !*local_fallback ? local_packets : 0;
    for (size_t i  = first + size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < packets;
         i        += size_t(gridDim.x) * blockDim.x) {
        const size_t col = (i / 4) * 16 + i % 4;
        const float4 a   = accumulator[i];
        out[col]         = hip_dsa_numeric::bf16_rne(a.x);
        out[col + 4]     = hip_dsa_numeric::bf16_rne(a.y);
        out[col + 8]     = hip_dsa_numeric::bf16_rne(a.z);
        out[col + 12]    = hip_dsa_numeric::bf16_rne(a.w);
    }
}
#else
static __global__ void saf_clear_large_inverse(int*, size_t, const int*) {}
template<int Width, bool HashedInverse, bool DirectSlots = false, bool TrackDuplicates = false, bool PackedSort = false,
         bool OrdinalAware = false>
static __global__ void csa2_write_inverse(const int*, const int*, int*, int*, int*, int, const int*,
                                          unsigned* = nullptr, const int* = nullptr) {}
template<bool SkipLocal = false, bool Always = false>
static __global__ void csa2_cast_slot_accumulator(const float4*, bf16*, size_t, const int*, const int* = nullptr,
                                                  size_t = 0) {}
template<int K = 640>
static __global__ void csa2_count_key_tiles(const int*, const int*, int*, int, int, int) {}
static __global__ void csa2_clear_slot_bitmap(uint4*, size_t, const int*) {}
template<int Width>
static __global__ void csa2_slot_gradients(const uint32_t*, const uint4*, const int*, const int*, float*, unsigned*,
                                           int, int, int, int, const int*) {}
template<int Width, bool HashedInverse, bool InitializeFirst = true>
static __global__ void csa2_gather_slot_gradients(const float*, const int*, const int*, const unsigned*, float*, int,
                                                  int, int, int, const int*) {}
static __global__ void csa2_clear_batch_directory(uint4*, size_t, const int*, unsigned*) {}
template<bool CheckDuplicates, bool SkipProvedLocal = false>
static __global__ void csa2_make_batch_slot_directory(const int*, const int*, const int*, uint16_t*, unsigned*,
                                                      unsigned*, int, int, int, const int*, const unsigned*) {}
template<bool CheckDuplicates>
static __global__ void csa2_build_slot_list(const uint16_t*, const unsigned*, uint2*, unsigned*, unsigned*, const int*,
                                            int, int, int, int, const int*, const unsigned*) {}
template<int Lanes, int Prefetch>
static __global__ void csa2_gather_slot_list(const float4*, const uint2*, float4*, int, int, const int*) {}
static __global__ void csa2_gather_short_slots(const float*, const uint2*, const uint16_t*, const int*, const unsigned*,
                                               float*, int, int, int, int, const int*, const unsigned*) {}
template<int Slots, bool KeyMajor = false, bool CheckDuplicates = false, bool SkipLocal = false,
         bool StreamPayload = false>
static __global__ void csa2_slot_gradients_direct(const uint32_t*, const uint4*, const int*, const int*, float*,
                                                  unsigned*, int, int, int, int, const int*, const int*, uint16_t*,
                                                  const unsigned* = nullptr, const unsigned* = nullptr) {}
template<int K = 640, int Lanes = 32, bool PrefetchFour = false>
static __global__ void csa2_gather_slot_gradients_direct(const float*, const int*, const int*, const unsigned*, float*,
                                                         int, int, int, int, const int*, bool = true) {}
#endif

#if FTRAIN_DSA_SUPPORTED_DEVICE

// The fast owner covers the position-major prefix [t+1, t+129) of
// each nonempty row. Reject shortened windows or a suffix using a local
// physical key before any producer can omit a slot.
static __global__ void csa2_check_local_window(const int* indices, const int* lengths, const int* flags,
                                               int* local_fallback, const int* selection, int T, int S) {
    if (!csa2_use_slot_gradients(selection)) return;
    if (*flags) {
        if (blockIdx.x == 0 && threadIdx.x == 0) atomicOr(local_fallback, 1);
        return;
    }
    const int t = blockIdx.x;
    const int n = max(0, min(640, lengths[t]));
    if (!n) return;
    const int* row = indices + size_t(t) * 640;
    bool invalid   = n < 128;
    for (int slot = threadIdx.x; slot < n; slot += blockDim.x) {
        const int key = row[slot];
        if (slot < 128)
            invalid |= key != t + 1 + slot;
        else
            invalid |= key >= 0 && key < min(S, T + 128);
    }
    if (__syncthreads_or(invalid) && threadIdx.x == 0) atomicOr(local_fallback, 1);
}

template<int KeyRows>
static __global__ __launch_bounds__(256, 1) void csa2_local_window_gradients(const uint32_t* pd, const uint4* packed,
                                                                             const int* lengths, bf16* dkv,
                                                                             const int* selection,
                                                                             const int* local_fallback, int T) {
    if (!csa2_use_slot_gradients(selection) || *local_fallback) return;
    constexpr int D = 512, H = 64, K = 640, Cols = 4, Frags = KeyRows / 16;
    using Acc      = DUFragment<accumulator, 16, 16, 16, float>;
    const int lane = threadIdx.x & 63, wave = threadIdx.x / 64;
    const int r = lane & 15, g = lane / 16;
    const int key0 = int(blockIdx.x) * KeyRows;
    const int col0 = (int(blockIdx.y) * 4 + wave) * Cols;
    Acc accum[Frags][Cols];
#    pragma unroll
    for (int f = 0; f < Frags; ++f) {
#    pragma unroll
        for (int c = 0; c < Cols; ++c) du_fill_fragment(accum[f][c], 0.0f);
    }
    const int begin = max(0, key0 - 128);
    const int end   = min(T, key0 + KeyRows - 1);
    for (int t = begin; t < end; ++t) {
        if (lengths[t] <= 0) continue;
        const int base = key0 - t - 1;
        Acc contribution[Frags][Cols];
#    pragma unroll
        for (int f = 0; f < Frags; ++f) {
#    pragma unroll
            for (int c = 0; c < Cols; ++c) du_fill_fragment(contribution[f][c], 0.0f);
        }
#    pragma unroll 1
        for (int h = 0; h < H / 16; ++h) {
            saf_u4e qd[Cols];
#    pragma unroll
            for (int c = 0; c < Cols; ++c)
                qd[c] = reinterpret_cast<const saf_u4e*>(
                    packed)[(((size_t(t) * (D / 16) + col0 + c) * (H / 16) + h) * 64) + lane];
#    pragma unroll
            for (int f = 0; f < Frags; ++f) {
                if ((base + f * 16 >= 128) || (base + f * 16 + 15 < 0)) continue;
                const int slot = base + f * 16 + r;
                saf_u4e stats  = {0, 0, 0, 0};
                if (unsigned(slot) < 128u)
                    stats = *reinterpret_cast<const saf_u4e*>(pd + (size_t(t) * K + slot) * H + h * 16 + g * 4);
                DUFragment<matrix_a, 16, 16, 16, hbf16, row_major> p, ds;
                auto* p_bits  = reinterpret_cast<unsigned*>(p.x);
                auto* ds_bits = reinterpret_cast<unsigned*>(ds.x);
                p_bits[0]     = __builtin_amdgcn_perm(stats[1], stats[0], 0x05040100u);
                p_bits[1]     = __builtin_amdgcn_perm(stats[3], stats[2], 0x05040100u);
                ds_bits[0]    = __builtin_amdgcn_perm(stats[1], stats[0], 0x07060302u);
                ds_bits[1]    = __builtin_amdgcn_perm(stats[3], stats[2], 0x07060302u);
#    pragma unroll
                for (int c = 0; c < Cols; ++c) {
                    DUFragment<matrix_b, 16, 16, 16, hbf16, row_major> q, dout;
                    auto* q_bits    = reinterpret_cast<unsigned*>(q.x);
                    auto* dout_bits = reinterpret_cast<unsigned*>(dout.x);
                    q_bits[0]       = qd[c][0];
                    q_bits[1]       = qd[c][1];
                    dout_bits[0]    = qd[c][2];
                    dout_bits[1]    = qd[c][3];
                    du_mma_sync(contribution[f][c], p, dout, contribution[f][c]);
                    du_mma_sync(contribution[f][c], ds, q, contribution[f][c]);
                }
            }
        }
// Each per-query contribution starts from +0, then follows the
// existing head-wise MMAC order. Merge valid queries in input order.
#    pragma unroll
        for (int f = 0; f < Frags; ++f) {
            if (unsigned(base + f * 16 + r) >= 128u) continue;
#    pragma unroll
            for (int c = 0; c < Cols; ++c) {
#    pragma unroll
                for (int e = 0; e < 4; ++e) accum[f][c].x[e] += contribution[f][c].x[e];
            }
        }
    }
#    pragma unroll
    for (int f = 0; f < Frags; ++f) {
        const int key = key0 + f * 16 + r;
        if (key >= T + 128) continue;
#    pragma unroll
        for (int c = 0; c < Cols; ++c) {
            const size_t offset = size_t(key) * D + (col0 + c) * 16 + g;
#    pragma unroll
            for (int e = 0; e < 4; ++e) dkv[offset + e * 4] = hip_dsa_numeric::bf16_rne(accum[f][c].x[e]);
        }
    }
}

#else
static __global__ void csa2_check_local_window(const int*, const int*, const int*, int*, const int*, int, int) {}
template<int KeyRows>
static __global__ void csa2_local_window_gradients(const uint32_t*, const uint4*, const int*, bf16*, const int*,
                                                   const int*, int) {}
#endif

#if FTRAIN_DSA_SUPPORTED_DEVICE
static __global__ void csa2_check_ordinal_indices(const int* indices, const int* lengths, const int* guard,
                                                  const int* selection, int* ordinal_fallback, int S) {
    if (*guard || csa2_use_slot_gradients(selection)) return;
    const int t    = blockIdx.x;
    const int n    = max(0, min(640, lengths[t]));
    const int* row = indices + size_t(t) * 640;
    bool invalid   = false;
    for (int slot = threadIdx.x; slot < n; slot += blockDim.x) {
        const int key  = row[slot];
        invalid       |= unsigned(key) >= unsigned(S) || (slot && row[slot - 1] >= key);
    }
    if (__syncthreads_or(invalid) && threadIdx.x == 0) atomicOr(ordinal_fallback, 1);
}

static __global__ void csa2_clear_hash_on_ordinal_fallback(int* inverse, size_t words, const int* guard,
                                                           const int* selection, const int* ordinal_fallback) {
    if (csa2_use_slot_gradients(selection) || (!*guard && !*ordinal_fallback)) return;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < words; i += size_t(gridDim.x) * blockDim.x)
        inverse[i] = 0;
}

static __global__ void csa2_write_ordinal_inverse(const int* indices, const int* lengths, const int* guard,
                                                  const int* selection, const int* ordinal_fallback, uint4* inverse,
                                                  int tiles) {
    if (*guard || *ordinal_fallback || csa2_use_slot_gradients(selection)) return;
    extern __shared__ uint4 tile_records[];
    const int t   = blockIdx.x;
    const int n   = max(0, min(640, lengths[t]));
    auto* records = reinterpret_cast<unsigned*>(tile_records);
    for (int i = threadIdx.x; i < 4 * tiles; i += blockDim.x) records[i] = 0;
    __syncthreads();
    const int* row = indices + size_t(t) * 640;
    for (int slot = threadIdx.x; slot < n; slot += blockDim.x) {
        const int key = row[slot], tile = key / 96, local = key % 96;
        atomicOr(records + tile * 4 + local / 32, 1u << (local & 31));
        if (!slot || row[slot - 1] / 96 != tile) records[tile * 4 + 3] = slot;
    }
    __syncthreads();
    for (int tile = threadIdx.x; tile < tiles; tile += blockDim.x)
        inverse[size_t(t) * tiles + tile] = tile_records[tile];
}

#else
static __global__ void csa2_check_ordinal_indices(const int*, const int*, const int*, const int*, int*, int) {}
static __global__ void csa2_clear_hash_on_ordinal_fallback(int*, size_t, const int*, const int*, const int*) {}
static __global__ void csa2_write_ordinal_inverse(const int*, const int*, const int*, const int*, const int*, uint4*,
                                                  int) {}
#endif

template<int KeyRows, bool MergeAdjacent = false>
static __global__ void saf_ordered_query_bitmap(const int* indices, const int* lengths, unsigned* bitmap, int T, int S,
                                                int K, const int* selection = nullptr) {
    if (csa2_use_slot_gradients(selection)) return;
    const int query = blockIdx.x, length = lengths ? max(0, min(K, lengths[query])) : K;
    for (int slot = threadIdx.x; slot < length; slot += blockDim.x) {
        const int key  = indices[size_t(query) * K + slot];
        const int tile = key >= 0 && key < S ? key / KeyRows : -1;
        if constexpr (MergeAdjacent) {
            // The valid slot prefix keeps every preceding lane in the wave live.
            const int previous = __shfl_up(tile, 1, 64);
            if ((threadIdx.x & 63) != 0 && previous == tile) continue;
        }
        if (tile >= 0) atomicOr(bitmap + size_t(tile) * ((T + 31) / 32) + query / 32, 1u << (query % 32));
    }
}

// In the short ordered path, a query can read only inverse rows whose
// key tile appears in the bitmap. Clear the other tiles only for fallback.
template<bool Touched>
__global__ __launch_bounds__(128) void saf_clear_window_inverse_tiles(int* inverse, const unsigned* bitmap,
                                                                      const int* flags, int T, int S,
                                                                      const int* selection = nullptr) {
    if (!Touched && (flags[0] == 0 || csa2_use_slot_gradients(selection))) return;
    constexpr int Tile = 128, WordsPerBlock = 16;
    const int words = (T + 31) / 32;
    const int key   = blockIdx.x * Tile + threadIdx.x;
    if (key >= S) return;
    const unsigned* queries = bitmap + size_t(blockIdx.x) * words;
    const int first         = blockIdx.y * WordsPerBlock;
    for (int word = first; word < min(words, first + WordsPerBlock); ++word) {
        unsigned selected = Touched ? queries[word] : ~queries[word];
        while (selected) {
            const int row  = word * 32 + __ffs(selected) - 1;
            selected      &= selected - 1;
            if (row < T) inverse[size_t(row) * S + key] = 0;
        }
    }
}

static __global__ void saf_select_short_duplicate_slots(const int* flags, int* selection) {
    // Keep the existing vector fallback when Q/dO has nonfinite values.
    if (flags[0] == 1) *selection = INT_MAX;
}

// Sort (key, original slot) pairs to link repeated keys in input order.
template<int K>
static __global__ __launch_bounds__(256) void saf_write_long_inverse(const int* indices, const int* lengths,
                                                                     int* inverse, int* next, int* guard, int S) {
#if FTRAIN_DSA_SUPPORTED_DEVICE
    constexpr int Threads       = 256;
    constexpr int Items         = (K + Threads - 1) / Threads;
    constexpr unsigned SlotBits = 32;
    constexpr unsigned SlotMask = 0xffffffffu;
    using Sort                  = hipcub::BlockRadixSort<uint64_t, Threads, Items>;
    __shared__ union {
        typename Sort::TempStorage sort;
        uint64_t sorted[Threads * Items];
    } scratch;
    const int query     = blockIdx.x;
    const int length    = lengths ? max(0, min(K, lengths[query])) : K;
    const size_t row    = size_t(query) * K;
    constexpr int Words = SparseAttnBwdLongHashWords;
    auto* heads         = reinterpret_cast<unsigned*>(inverse) + size_t(query) * Words;
    uint64_t keys[Items];
#    pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int slot = threadIdx.x * Items + i;
        const int key  = slot < length ? indices[row + slot] : S;
        keys[i]        = (uint64_t(key >= 0 && key < S ? key : S) << SlotBits) | unsigned(slot);
    }
    Sort(scratch.sort).SortBlockedToStriped(keys);
    __syncthreads();
#    pragma unroll
    for (int i = 0; i < Items; ++i) scratch.sorted[i * Threads + threadIdx.x] = keys[i];
    __syncthreads();
#    pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int position = i * Threads + threadIdx.x;
        if (position >= K) continue;
        const auto entry = keys[i];
        const auto key   = unsigned(entry >> SlotBits);
        if (key >= unsigned(S)) continue;
        const unsigned slot = entry & SlotMask;
        const bool first    = position == 0 || (scratch.sorted[position - 1] >> SlotBits) != key;
        if (first) {
            unsigned bucket      = (key * 0x9e3779b1u) >> 19;
            const unsigned value = ((key + 1) << 12) | (slot + 1);
            while (atomicCAS(heads + bucket, 0u, value) != 0) bucket = (bucket + 1) & (Words - 1);
        }
        const bool duplicate = position + 1 < K && (scratch.sorted[position + 1] >> SlotBits) == key;
        next[row + slot]     = duplicate ? (scratch.sorted[position + 1] & SlotMask) + 1 : 0;
        if (duplicate) atomicOr(guard, 1);
    }
#endif
}

static __global__ void saf_select_long_dkv(const int* guard, int* selection) {
    if (!guard || guard[0]) *selection = INT_MAX;
}

static __global__ __launch_bounds__(256) void saf_clear_ordered_tile_bitmap(unsigned* bitmap, size_t size,
                                                                            const int* selection) {
    if (csa2_use_slot_gradients(selection)) return;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size; i += size_t(gridDim.x) * blockDim.x)
        bitmap[i] = 0;
}

static __global__ void saf_accumulate_ordered_groups(const float* partial, const int* active, float* accumulator,
                                                     size_t extent, int groups, const int* selection) {
    if (csa2_use_slot_gradients(selection)) return;
    constexpr int Elements = 96 * 512;
    const int tile         = blockIdx.x;
    const size_t i         = size_t(tile) * Elements + (size_t(blockIdx.y) * blockDim.x + threadIdx.x) * 4;
    const size_t j         = (i & ~size_t(15)) + ((i >> 2) & 3);
    const bool valid       = i < extent;
    float4 sum = valid ? make_float4(accumulator[j], accumulator[j + 4], accumulator[j + 8], accumulator[j + 12])
                       : make_float4(0.f, 0.f, 0.f, 0.f);
    __shared__ unsigned mask;
    if (threadIdx.x < 64) {
        const unsigned bits =
            static_cast<unsigned>(__ballot(threadIdx.x < groups && active[threadIdx.x * gridDim.x + tile] != 0));
        if (threadIdx.x == 0) mask = bits;
    }
    __syncthreads();
    if (!valid || mask == 0) return;
    // Read dense partials in fixed group order. Store in the slot gather's
    // lane order, so every chunk shares one FP32 accumulator.
    for (unsigned pending = mask; pending; pending &= pending - 1) {
        const int g     = __ffs(pending) - 1;
        const float4 v  = *reinterpret_cast<const float4*>(partial + size_t(g) * extent + i);
        sum.x          += v.x;
        sum.y          += v.y;
        sum.z          += v.z;
        sum.w          += v.w;
    }
    accumulator[j]      = sum.x;
    accumulator[j + 4]  = sum.y;
    accumulator[j + 8]  = sum.z;
    accumulator[j + 12] = sum.w;
}

// Bound the per-edge intermediates by a query chunk. Local unique keys
// use grouped owners. Spread, duplicates, and nonfinite Q/dO use slot
// gradients, with both routes accumulating in the same fixed FP32 layout.
template<int K>
static void launch_long_ordered_bwd(hipStream_t stream, const bf16* q, const bf16* kv, const bf16* out,
                                    const bf16* dout, const float* lse, const float* sink, const int* idx,
                                    const int* lengths, uint32_t* pd, uint4* packed, int* inverse, int* next,
                                    unsigned* bitmap, unsigned* tile_bitmap, int* active, int* guard,
                                    float* slot_gradients, float* accumulator, float* sink_rows, bf16* dq, bf16* dkv,
                                    float* dsink, int T, int S, int rows, int slot_rows, float scale) {
    constexpr int H = 64, D = 512;
    const int words          = slot_rows / 32;
    const int tiles          = (S + 95) / 96;
    const int group_capacity = static_cast<int>(std::min<int64_t>(rows / 128, int64_t(slot_rows) * K / S));
    const size_t n           = size_t(S) * D;
    int* selection           = guard + 1;
    bf16SparseAttnBwdZeroWorkspace(stream, accumulator, n * sizeof(float));
    const size_t bitmap_vectors = size_t(S) * words / 4;
    const size_t bitmap_tail    = size_t(S) * words % 4;
    for (int start = 0; start < T;) {
        const int count          = std::min(rows, T - start);
        const size_t offset      = size_t(start) * H * D;
        const size_t head_offset = size_t(start) * H;
        const int* indices       = idx + size_t(start) * K;
        const int* lens          = lengths ? lengths + start : nullptr;
        hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel<32, 8, K, 1, 5, false, 4, false, false, 0, false, 0, true>),
                           dim3(count),
                           256,
                           16 * 536 * 2,
                           stream,
                           q + offset,
                           kv,
                           out + offset,
                           dout + offset,
                           lse + head_offset,
                           sink,
                           indices,
                           lens,
                           nullptr,
                           sink_rows + head_offset,
                           pd,
                           dq + offset,
                           dkv,
                           nullptr,
                           count,
                           H,
                           D,
                           S,
                           K,
                           scale);
        hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel<32, 16, K, 4, 5, true, 4, true, true>),
                           dim3(count, 1, 2),
                           256,
                           8448,
                           stream,
                           q + offset,
                           kv,
                           out + offset,
                           dout + offset,
                           lse + head_offset,
                           sink,
                           indices,
                           lens,
                           nullptr,
                           nullptr,
                           pd,
                           dq + offset,
                           dkv,
                           nullptr,
                           count,
                           H,
                           D,
                           S,
                           K,
                           scale);
        bf16SparseAttnBwdZeroWorkspace(stream, guard, 2 * sizeof(int));
        if (sparseAttnBwdOnGfx938()) {
            hipLaunchKernelGGL(
                (saf_pack_qd_mls<true>), dim3(count), 256, 0, stream, q + offset, dout + offset, packed, guard);
        } else {
            hipLaunchKernelGGL((saf_deterministic_pack_qd<true>),
                               dim3(count),
                               256,
                               0,
                               stream,
                               q + offset,
                               dout + offset,
                               packed,
                               H,
                               D,
                               D,
                               H,
                               guard);
        }
        hipLaunchKernelGGL(saf_clear_large_inverse,
                           dim3(256),
                           256,
                           0,
                           stream,
                           inverse,
                           size_t(count) * SparseAttnBwdLongHashWords,
                           nullptr);
        hipLaunchKernelGGL(
            (saf_write_long_inverse<K>), dim3(count), 256, 0, stream, indices, lens, inverse, next, guard, S);
        if (group_capacity != 0) {
            const int group_rows = std::max(128, ((count + group_capacity * 32 - 1) / (group_capacity * 32)) * 32);
            const int groups     = (count + group_rows - 1) / group_rows;
            hipLaunchKernelGGL(
                (csa2_count_key_tiles<K>), dim3(Csa2SampleRows), 128, 0, stream, indices, lens, selection, count, S, 1);
            hipLaunchKernelGGL(saf_select_long_dkv, dim3(1), 1, 0, stream, guard, selection);
            hipLaunchKernelGGL(saf_clear_ordered_tile_bitmap,
                               dim3(256),
                               256,
                               0,
                               stream,
                               tile_bitmap,
                               size_t(tiles) * ((count + 31) / 32),
                               selection);
            hipLaunchKernelGGL((saf_ordered_query_bitmap<96>),
                               dim3(count),
                               256,
                               0,
                               stream,
                               indices,
                               lens,
                               tile_bitmap,
                               count,
                               S,
                               K,
                               selection);
            hipLaunchKernelGGL((saf_ordered_dkv_wide<K, 512, 64, 6, false, false, 4, 64, false, true>),
                               dim3(tiles, groups),
                               768,
                               26112,
                               stream,
                               pd,
                               inverse,
                               packed,
                               guard,
                               slot_gradients,
                               active,
                               count,
                               S,
                               group_rows,
                               nullptr,
                               tile_bitmap,
                               selection);
            hipLaunchKernelGGL(saf_accumulate_ordered_groups,
                               dim3(tiles, 48),
                               256,
                               0,
                               stream,
                               slot_gradients,
                               active,
                               accumulator,
                               n,
                               groups,
                               selection);
        } else {
            hipLaunchKernelGGL(saf_select_long_dkv, dim3(1), 1, 0, stream, nullptr, selection);
        }
        for (int begin = 0; begin < count; begin += slot_rows) {
            const int end = std::min(count, begin + slot_rows);
            hipLaunchKernelGGL(csa2_clear_slot_bitmap,
                               dim3(256),
                               256,
                               0,
                               stream,
                               reinterpret_cast<uint4*>(bitmap),
                               bitmap_vectors,
                               selection);
            // The low-memory mode uses two words per key, including odd tails.
            if (bitmap_tail != 0)
                bf16SparseAttnBwdZeroWorkspace(stream, bitmap + 4 * bitmap_vectors, bitmap_tail * sizeof(unsigned));
            hipLaunchKernelGGL((csa2_slot_gradients<K>),
                               dim3(512),
                               512,
                               0,
                               stream,
                               pd,
                               packed,
                               indices,
                               lens,
                               slot_gradients,
                               bitmap,
                               words,
                               begin,
                               end,
                               S,
                               selection);
            hipLaunchKernelGGL((csa2_gather_slot_gradients<K, true, false>),
                               dim3((S + 15) / 16),
                               256,
                               0,
                               stream,
                               slot_gradients,
                               inverse,
                               next,
                               bitmap,
                               accumulator,
                               words,
                               S,
                               begin,
                               end,
                               selection);
        }
        start += count;
    }
    hipLaunchKernelGGL((csa2_cast_slot_accumulator<false, true>),
                       dim3(512),
                       256,
                       0,
                       stream,
                       reinterpret_cast<const float4*>(accumulator),
                       dkv,
                       size_t(S) * D / 4,
                       nullptr);
    hipLaunchKernelGGL(saf_deterministic_reduce_sink, dim3(H), 256, 0, stream, sink_rows, dsink, T, H);
    const auto status = hipGetLastError();
    if (status != hipSuccess)
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "long ordered DSA backward launch: %s", hipGetErrorString(status));
}

bool bf16SparseAttnBwdUseCp16Wave936(bool low_memory) noexcept {
#if __clang_major__ >= 22
    return true;
#else
    return low_memory;
#endif
}

void launchBf16SparseAttnBwdOrdered(hipStream_t stream, const void* q_ptr, const void* kv_ptr, const void* out_ptr,
                                    const void* dout_ptr, const float* lse, const float* sink, const int* indices,
                                    const int* lengths, void* dq_ptr, void* dkv_ptr, float* dsink, void* workspace,
                                    int T, int H, int D, int V, int S, int K, float scale,
                                    const Bf16SparseAttnBwdOrderedWorkspace& plan) {
    auto* scratch    = static_cast<char*>(workspace);
    auto* pd         = reinterpret_cast<uint32_t*>(scratch + plan.stats);
    auto* inverse    = reinterpret_cast<int*>(scratch + plan.inverse);
    auto* next       = reinterpret_cast<int*>(scratch + plan.links);
    auto* operands   = reinterpret_cast<uint4*>(scratch + plan.operands);
    auto* sink_rows  = reinterpret_cast<float*>(scratch + plan.sink_rows);
    auto* partials   = reinterpret_cast<float*>(scratch + plan.partials);
    auto* guard      = plan.wide_key_tiles ? reinterpret_cast<int*>(scratch + plan.guard) : nullptr;
    auto* activity   = plan.wide_key_tiles ? reinterpret_cast<int*>(scratch + plan.activity) : nullptr;
    const auto* q    = static_cast<const bf16*>(q_ptr);
    const auto* kv   = static_cast<const bf16*>(kv_ptr);
    const auto* out  = static_cast<const bf16*>(out_ptr);
    const auto* dout = static_cast<const bf16*>(dout_ptr);
    auto* dq         = static_cast<bf16*>(dq_ptr);
    auto* dkv        = static_cast<bf16*>(dkv_ptr);
    if (plan.long_chunk_rows) {
        auto* bitmap      = reinterpret_cast<unsigned*>(scratch + plan.bitmap);
        auto* tile_bitmap = reinterpret_cast<unsigned*>(scratch + plan.long_tile_bitmap);
        auto* accumulator = reinterpret_cast<float*>(scratch + plan.long_accumulator);
        auto* long_active = reinterpret_cast<int*>(scratch + plan.activity);
        auto* long_guard  = reinterpret_cast<int*>(scratch + plan.guard);
        const auto launch = [&](auto width) {
            launch_long_ordered_bwd<decltype(width)::value>(stream,
                                                            q,
                                                            kv,
                                                            out,
                                                            dout,
                                                            lse,
                                                            sink,
                                                            indices,
                                                            lengths,
                                                            pd,
                                                            operands,
                                                            inverse,
                                                            next,
                                                            bitmap,
                                                            tile_bitmap,
                                                            long_active,
                                                            long_guard,
                                                            partials,
                                                            accumulator,
                                                            sink_rows,
                                                            dq,
                                                            dkv,
                                                            dsink,
                                                            T,
                                                            S,
                                                            plan.long_chunk_rows,
                                                            plan.long_slot_rows,
                                                            scale);
        };
        if (K == 2051)
            launch(std::integral_constant<int, 2051>{});
        else
            launch(std::integral_constant<int, 2048>{});
        return;
    }
    const bool fuse_snapshot_guard =
        T == 8192 && S == T && H == 64 && D == 512 && V == 512 && K == 2051 && guard && lengths &&
        plan.stats_snapshot && !plan.bitmap_rows_per_group && std::isfinite(scale) &&
        (ftrain::currentDevice().arch == "gfx936") &&
        ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(kv) | reinterpret_cast<uintptr_t>(out) |
          reinterpret_cast<uintptr_t>(dout) | reinterpret_cast<uintptr_t>(lse) |
          reinterpret_cast<uintptr_t>(scratch + plan.stats_snapshot)) &
         15u) == 0;
    const float* const original_lse = lse;
    // Operands read via direct LDS may be shared by independent streams.
    // Give each wide gfx936 invocation its own backing addresses.
    const auto snapshot_stats = [&](const bf16*& q_copy,
                                    const bf16*& kv_copy,
                                    const bf16*& out_copy,
                                    const bf16*& dout_copy,
                                    const float*& lse_copy,
                                    char* cursor,
                                    int rows) {
        const size_t query_elements = size_t(rows) * H;
        const size_t q_bytes        = query_elements * D * sizeof(bf16);
        const size_t k_bytes        = size_t(S) * D * sizeof(bf16);
        const size_t value_bytes    = query_elements * V * sizeof(bf16);
        const auto snapshot         = [&](const void* input, size_t bytes) {
            auto* const destination = cursor;
            if (!fuse_snapshot_guard) {
                const auto status = hipMemcpyAsync(destination, input, bytes, hipMemcpyDeviceToDevice, stream);
                if (status != hipSuccess) {
                    FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                                 "ordered attention stats snapshot failed: %s",
                                 hipGetErrorString(status));
                }
            }
            cursor += bytes;
            return destination;
        };
        q_copy    = reinterpret_cast<const bf16*>(snapshot(q_copy, q_bytes));
        kv_copy   = reinterpret_cast<const bf16*>(snapshot(kv_copy, k_bytes));
        out_copy  = reinterpret_cast<const bf16*>(snapshot(out_copy, value_bytes));
        dout_copy = reinterpret_cast<const bf16*>(snapshot(dout_copy, value_bytes));
        lse_copy  = reinterpret_cast<const float*>(snapshot(lse_copy, query_elements * sizeof(float)));
    };
    if (H == 64 && plan.stats_snapshot) snapshot_stats(q, kv, out, dout, lse, scratch + plan.stats_snapshot, T);

    const bool short_heads    = H == 8 || H == 16 || H == 32;
    const bool bitmap_ordered = plan.bitmap_rows_per_group > 0;
    const bool r1_sink_bitmap = !guard && !plan.bitmap && plan.groups == 16 && T == 4096 && S == 8192 && H == 64 &&
                                D == 512 && V == 512 && K == 640 && (ftrain::currentDevice().arch == "gfx936");
    const bool cp16_wave =
        !guard && plan.bitmap && T == 4096 && S == 36992 && H == 64 && D == 512 && V == 512 && K == 640;
    const bool portable_duplicate_chain =
        H == 64 && plan.stats_snapshot && (K == 2048 || K == 2051) && std::isfinite(scale);
    const bool short_window = H == 64 && D == 512 && V == 512 && (K == 128 || K == 160);
    if (plan.short_grouped) {
        const int query_rows    = plan.bitmap_rows_per_group;
        const auto launch_short = [&](auto width, auto tile) {
            constexpr int TopK    = decltype(width)::value;
            constexpr int KeyRows = decltype(tile)::value;
            const int tiles       = (S + KeyRows - 1) / KeyRows;
            auto* bitmap          = reinterpret_cast<unsigned*>(scratch + plan.bitmap);
            bf16SparseAttnBwdZeroWorkspace(stream, guard, 2 * sizeof(int));
            bf16SparseAttnBwdZeroWorkspace(stream, inverse, size_t(T) * S * sizeof(int));
            hipLaunchKernelGGL(
                build_ordered_inverse, dim3(T), 256, 0, stream, indices, lengths, inverse, next, S, K, guard);
            bf16SparseAttnBwdZeroWorkspace(stream, bitmap, size_t(tiles) * ((T + 31) / 32) * sizeof(unsigned));
            hipLaunchKernelGGL(
                (saf_ordered_query_bitmap<KeyRows>), dim3(T), 256, 0, stream, indices, lengths, bitmap, T, S, K);
            hipLaunchKernelGGL(
                (sparse_attn_bwd_full_regs_kernel<32, 16, TopK, 1, 5, false, 4, false, false, 64, true, 0, true>),
                dim3(T),
                256,
                20480,
                stream,
                q,
                kv,
                out,
                dout,
                lse,
                sink,
                indices,
                lengths,
                nullptr,
                sink_rows,
                pd,
                dq,
                dkv,
                guard,
                T,
                H,
                D,
                S,
                K,
                scale,
                nullptr,
                operands);
            hipLaunchKernelGGL((saf_ordered_dkv_wide<TopK, 512, 64, KeyRows / 16, false, false, 0, 64, false, true>),
                               dim3(tiles, plan.groups),
                               KeyRows * 8,
                               KeyRows * 68 * sizeof(float),
                               stream,
                               pd,
                               inverse,
                               operands,
                               guard,
                               partials,
                               activity,
                               T,
                               S,
                               query_rows,
                               nullptr,
                               bitmap);
            const int fallback_blocks = std::min(256, ((S + 31) / 32) * 3 * plan.groups);
            hipLaunchKernelGGL((saf_deterministic_dkv_vector<512, 256, 2, 3, 64>),
                               dim3(fallback_blocks),
                               256,
                               32 * 68 * sizeof(float),
                               stream,
                               operands,
                               pd,
                               inverse,
                               next,
                               partials,
                               T,
                               H,
                               K,
                               S,
                               query_rows,
                               plan.groups,
                               guard);
            const dim3 reduce_grid(tiles, KeyRows * 512 / 1024);
            hipLaunchKernelGGL((saf_reduce_active_groups_native<512, KeyRows>),
                               reduce_grid,
                               256,
                               0,
                               stream,
                               partials,
                               activity,
                               guard,
                               dkv,
                               S,
                               plan.groups);
            hipLaunchKernelGGL(
                saf_deterministic_reduce_sink, dim3(T >= 512 ? H : 1), 256, 0, stream, sink_rows, dsink, T, H);
            const auto status = hipGetLastError();
            if (status != hipSuccess)
                FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "short ordered DSA backward: %s", hipGetErrorString(status));
        };
        if (K == 128)
            launch_short(std::integral_constant<int, 128>{}, std::integral_constant<int, 128>{});
        else
            launch_short(std::integral_constant<int, 160>{}, std::integral_constant<int, 96>{});
        return;
    }
    const bool csa2           = bitmap_ordered && K == 640;
    const bool fuse_csa2_pack = csa2 && sparseAttnBwdOnGfx938() &&
                                ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(dout)) & 15u) == 0;
    const bool fuse_c4_pack = guard && lengths && K == 1152 && H == 64 && D == 512 && V == 512 && T == 4096 &&
                              S == 5120 &&
                              (ftrain::currentDevice().arch == "gfx936" || ftrain::currentDevice().arch == "gfx938") &&
                              ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(dout)) & 15u) == 0;
    const bool hashed_inverse       = csa2 && csa2_hash_shape(T, S);
    const bool wide_hashed_fallback = hashed_inverse && T >= 8192 && T <= 8193 && S >= 32768 && sparseAttnBwdOnGfx938();
    // Keep the same workspace and ordered FP32 reduction. A short selection
    // can stage more queries per batch, amortizing per-key accumulator traffic.
    const int max_batch       = short_window ? 2048 : csa2 ? 512 : 256;
    const int extra_slot_rows = csa2 ? csa2_long_slot_rows(T, S, plan.groups) : 0;
    const int batch =
        extra_slot_rows > 0
            ? extra_slot_rows
            : (plan.groups > 1 && bitmap_ordered && (short_window || hashed_inverse)
                   ? int(std::min<size_t>(max_batch,
                                          (size_t(plan.groups - 1) * S * D / (K * D + (size_t(S) + 31) / 32))) &
                         ~size_t(127))
                   : 0);
    int* selection = batch ? guard + 1 : nullptr;
    const bool short_bitmap_owner =
        selection && plan.bitmap_rows_per_group == 128 && T == 8193 && S == 8321 && H == 64 && D == 512 && V == 512 &&
        K == 128 && (ftrain::currentDevice().arch == "gfx936" || ftrain::currentDevice().arch == "gfx938");
    auto* short_bitmap = short_bitmap_owner ? reinterpret_cast<unsigned*>(scratch + plan.bitmap) : nullptr;
    const bool fuse_short_ordered =
        short_bitmap_owner && sparseAttnBwdOnGfx938() &&
        ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(kv) | reinterpret_cast<uintptr_t>(out) |
          reinterpret_cast<uintptr_t>(dout) | reinterpret_cast<uintptr_t>(dq) | reinterpret_cast<uintptr_t>(operands)) &
         15u) == 0;
    constexpr int ShortTile = 128;
    const int short_tiles   = (S + ShortTile - 1) / ShortTile;
    const int short_words   = (T + 31) / 32;
    const dim3 short_clear_grid(short_tiles, (short_words + 15) / 16);
    const size_t directory_entries  = size_t(S) * batch;
    const size_t directory_offset   = size_t(S) * D + size_t(batch) * K * D + size_t(S) * (batch / 32);
    const size_t inverse_words      = size_t(T) * Csa2HashWords;
    const bool directory_in_inverse = hashed_inverse && selection && directory_entries <= inverse_words * 2;
    // The grouped and slot modes are exclusive. Reuse otherwise idle
    // grouped partial storage after the live accumulator, slots and bitmap.
    const bool directory_in_partial = hashed_inverse && selection && !directory_in_inverse &&
                                      directory_offset + (directory_entries + 1) / 2 <= size_t(plan.groups) * S * D;
    const bool direct_slots = directory_in_inverse || directory_in_partial;
    // The planner aligns activity separately. The padding after the two
    // guard words holds the fallback decision for the short grouped route.
    int* ordinal_fallback = csa2 && hashed_inverse && direct_slots && selection && lengths && T >= 4096 && T < 8192 &&
                                    4 * ((S + 95) / 96) <= Csa2HashWords &&
                                    plan.activity >= plan.guard + 3 * sizeof(int) && sparseAttnBwdOnGfx938()
                                ? guard + 2
                                : nullptr;
    auto* directory       = directory_in_partial ? reinterpret_cast<uint16_t*>(partials + directory_offset)
                                                 : reinterpret_cast<uint16_t*>(inverse);
    const bool track_duplicates = T <= 8193;
    const bool key_major =
        directory_in_partial && T >= 4096 && 2 * size_t(S) + size_t(batch) * K + 2 + track_duplicates <= inverse_words;
    auto* list_bounds          = key_major ? reinterpret_cast<uint2*>(inverse) : nullptr;
    auto* remapped_slots       = key_major ? reinterpret_cast<unsigned*>(list_bounds + S) : nullptr;
    auto* list_size            = key_major ? remapped_slots + size_t(batch) * K : nullptr;
    auto* slot_fallback        = key_major && track_duplicates ? list_size + 2 : nullptr;
    const bool native_dkv      = guard && (short_heads || K == 1152 || K == 128 || K == 160 || bitmap_ordered);
    const auto vector_operands = reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(out) |
                                 reinterpret_cast<uintptr_t>(dout) | reinterpret_cast<uintptr_t>(dq);
    const bool can_scan_padding = guard && !native_dkv && D == 576 && (vector_operands & 15u) == 0;
    const bool padded_nope =
        plan.padded_nope &&
        ((vector_operands | reinterpret_cast<uintptr_t>(kv) | reinterpret_cast<uintptr_t>(pd)) & 15u) == 0;
    auto* padding    = padded_nope ? guard + 2 : can_scan_padding ? guard + 1 : nullptr;
    const auto check = [] {
        const auto status = hipGetLastError();
        if (status != hipSuccess)
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "ordered DSA backward launch: %s", hipGetErrorString(status));
    };
    if (guard) bf16SparseAttnBwdZeroWorkspace(stream, guard, (padded_nope ? 3 : 2) * sizeof(int));
    if (slot_fallback) bf16SparseAttnBwdZeroWorkspace(stream, slot_fallback, sizeof(unsigned));
    if (selection && !short_bitmap_owner) {
        if (short_window) {
            const auto status = hipMemsetAsync(selection, 1, sizeof(int), stream);
            if (status != hipSuccess) FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "short DSA selector init");
        } else {
            hipLaunchKernelGGL((csa2_count_key_tiles<>),
                               dim3(Csa2SampleRows),
                               128,
                               0,
                               stream,
                               indices,
                               lengths,
                               selection,
                               T,
                               S,
                               direct_slots ? 2 : 1);
            check();
        }
    }
    const bool wave_local_qd = [&] {
        if (!guard || !lengths || T < 4096 || K != 2051 || H != 64 || D != 512 || V != 512 ||
            ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(dout)) & 15u))
            return false;
        return sparseAttnBwdOnGfx938();
    }();
    // Compact inverse pads the final key tile for vector loads while the
    // logical key bound and the 32-bit duplicate fallback retain S.
    const std::size_t compact_capacity = (std::size_t(S) + 3) & ~std::size_t(3);
    const bool compact_inverse         = wave_local_qd && S >= 4;
    const int rows_per_group           = plan.groups > 0 ? (T + plan.groups - 1) / plan.groups : 0;
    const bool pair_queries            = compact_inverse && rows_per_group > 0 && (rows_per_group & 1) == 0 &&
                              rows_per_group <= 128 && (reinterpret_cast<uintptr_t>(inverse) & 15u) == 0;
    const size_t inverse_rows       = size_t(T) + (pair_queries ? (T & 1) : 0);
    const std::size_t inverse_width = hashed_inverse ? Csa2HashWords : compact_inverse ? compact_capacity : S;
    const std::size_t inverse_bytes = inverse_rows * inverse_width * (compact_inverse ? sizeof(uint16_t) : sizeof(int));
    if (short_bitmap_owner) {
        bf16SparseAttnBwdZeroWorkspace(stream, short_bitmap, size_t(short_tiles) * short_words * sizeof(unsigned));
        hipLaunchKernelGGL((saf_ordered_query_bitmap<ShortTile, true>),
                           dim3(T),
                           256,
                           0,
                           stream,
                           indices,
                           lengths,
                           short_bitmap,
                           T,
                           S,
                           K);
        hipLaunchKernelGGL((saf_clear_window_inverse_tiles<true>),
                           short_clear_grid,
                           128,
                           0,
                           stream,
                           inverse,
                           short_bitmap,
                           guard,
                           T,
                           S,
                           selection);
        check();
    } else if (compact_inverse && ((reinterpret_cast<uintptr_t>(inverse) | inverse_bytes) & 15u) == 0) {
        hipLaunchKernelGGL(saf_clear_compact_inverse,
                           dim3(512),
                           256,
                           0,
                           stream,
                           reinterpret_cast<uint4*>(inverse),
                           inverse_bytes / sizeof(uint4));
        check();
    } else if (direct_slots) {
        if (!ordinal_fallback) {
            hipLaunchKernelGGL(
                saf_clear_large_inverse, dim3(1024), 256, 0, stream, inverse, inverse_bytes / sizeof(int), selection);
            check();
        }
    } else if (hashed_inverse) {
        bf16SparseAttnBwdZeroWorkspace(stream, inverse, inverse_bytes);
    } else if (selection || inverse_bytes >= (size_t(1) << 34)) {
        hipLaunchKernelGGL(
            saf_clear_large_inverse, dim3(1024), 256, 0, stream, inverse, inverse_bytes / sizeof(int), selection);
        check();
    } else {
        bf16SparseAttnBwdZeroWorkspace(stream, inverse, inverse_bytes);
    }
    if (pair_queries)
        hipLaunchKernelGGL((saf_build_compact_inverse<true, true>),
                           dim3(T / 2 + (T & 1)),
                           512,
                           0,
                           stream,
                           indices,
                           lengths,
                           reinterpret_cast<uint16_t*>(inverse),
                           guard,
                           T,
                           S);
    else if (compact_inverse)
        hipLaunchKernelGGL((saf_build_compact_inverse<true>),
                           dim3(T),
                           256,
                           0,
                           stream,
                           indices,
                           lengths,
                           reinterpret_cast<uint16_t*>(inverse),
                           guard,
                           T,
                           S);
    else if (direct_slots) {
        if (!ordinal_fallback) {
            const auto launch_direct_inverse = [&](auto packed) {
                constexpr bool Packed = decltype(packed)::value;
                if (slot_fallback)
                    hipLaunchKernelGGL((csa2_write_inverse<640, true, true, true, Packed>),
                                       dim3(T),
                                       256,
                                       0,
                                       stream,
                                       indices,
                                       lengths,
                                       inverse,
                                       next,
                                       guard,
                                       S,
                                       selection,
                                       slot_fallback);
                else
                    hipLaunchKernelGGL((csa2_write_inverse<640, true, true, false, Packed>),
                                       dim3(T),
                                       256,
                                       0,
                                       stream,
                                       indices,
                                       lengths,
                                       inverse,
                                       next,
                                       guard,
                                       S,
                                       selection);
            };
            if (S < (1 << 22) && sparseAttnBwdOnGfx938())
                launch_direct_inverse(std::true_type{});
            else
                launch_direct_inverse(std::false_type{});
        }
    } else if (hashed_inverse)
        hipLaunchKernelGGL((csa2_write_inverse<640, true>),
                           dim3(T),
                           256,
                           0,
                           stream,
                           indices,
                           lengths,
                           inverse,
                           next,
                           guard,
                           S,
                           selection);
    else if (selection) {
        if (K == 128)
            hipLaunchKernelGGL((csa2_write_inverse<128, false>),
                               dim3(T),
                               256,
                               0,
                               stream,
                               indices,
                               lengths,
                               inverse,
                               next,
                               guard,
                               S,
                               selection);
        else if (K == 160)
            hipLaunchKernelGGL((csa2_write_inverse<160, false>),
                               dim3(T),
                               256,
                               0,
                               stream,
                               indices,
                               lengths,
                               inverse,
                               next,
                               guard,
                               S,
                               selection);
        else
            hipLaunchKernelGGL((csa2_write_inverse<640, false>),
                               dim3(T),
                               256,
                               0,
                               stream,
                               indices,
                               lengths,
                               inverse,
                               next,
                               guard,
                               S,
                               selection);
    } else if (wave_local_qd)
        hipLaunchKernelGGL(
            build_ordered_inverse_causal, dim3(T), 256, 0, stream, indices, lengths, inverse, next, S, K, guard);
    else if (fuse_c4_pack)
        hipLaunchKernelGGL(build_ordered_inverse_c4, dim3(T), 256, 0, stream, indices, lengths, inverse, next, guard);
    else if (r1_sink_bitmap)
        hipLaunchKernelGGL(
            build_ordered_inverse_tagged, dim3(T), 256, 0, stream, indices, lengths, inverse, next, S, K);
    else
        hipLaunchKernelGGL(
            build_ordered_inverse, dim3(T), 256, 0, stream, indices, lengths, inverse, next, S, K, guard);
    check();
    if (fuse_snapshot_guard) {
        hipLaunchKernelGGL(saf_snapshot_duplicate_chain_operands,
                           dim3(1024),
                           256,
                           0,
                           stream,
                           reinterpret_cast<const uint4*>(q_ptr),
                           reinterpret_cast<const uint4*>(kv_ptr),
                           reinterpret_cast<const uint4*>(out_ptr),
                           reinterpret_cast<const uint4*>(dout_ptr),
                           reinterpret_cast<const float4*>(original_lse),
                           sink,
                           reinterpret_cast<uint4*>(scratch + plan.stats_snapshot),
                           size_t(T) * H * D / 8,
                           size_t(S) * D / 8,
                           size_t(T) * H / 4,
                           H,
                           guard);
        check();
    } else if (portable_duplicate_chain && guard && !native_dkv && !selection) {
        const auto query_values = size_t(T) * H * D;
        const auto key_values   = size_t(S) * D;
        const auto alignment    = reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(kv) |
                               reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(dout);
        if (K == 2051 && H == 64 && T == 4097 && S == 4097 && (ftrain::currentDevice().arch == "gfx936") &&
            (alignment & 15u) == 0 && ((query_values | key_values) & 7u) == 0)
            hipLaunchKernelGGL((saf_check_duplicate_chain_operands<true>),
                               dim3(1024),
                               256,
                               0,
                               stream,
                               q,
                               kv,
                               out,
                               dout,
                               lse,
                               sink,
                               query_values,
                               key_values,
                               H,
                               guard);
        else
            hipLaunchKernelGGL((saf_check_duplicate_chain_operands<false>),
                               dim3(1024),
                               256,
                               0,
                               stream,
                               q,
                               kv,
                               out,
                               dout,
                               lse,
                               sink,
                               query_values,
                               key_values,
                               H,
                               guard);
        check();
    }
    if (padding) {
        const auto check_padded = [&](auto width) {
            constexpr int Width = decltype(width)::value;
            // K2051's existing full-head compact inverse wins for unique keys.
            const int* duplicate_only = Width == 512 && K == 2051 ? guard : nullptr;
            const int* nonfinite      = Width == 512 && portable_duplicate_chain ? guard : nullptr;
            hipLaunchKernelGGL(
                (saf_reject_dense_h64<Width>), dim3(1), 256, 0, stream, q, sink, padding, duplicate_only, nonfinite);
            check();
            hipLaunchKernelGGL(
                (saf_check_padded_h32<Width>), dim3(T), 256, 0, stream, q, out, dout, lse, sink, padding, T);
            check();
        };
        if (padded_nope)
            check_padded(std::integral_constant<int, 512>{});
        else
            check_padded(std::integral_constant<int, 576>{});
        hipLaunchKernelGGL(saf_check_finite_kv, dim3(128), 256, 0, stream, kv, padding, S * D, scale);
        check();
    }
    const dim3 stats_grid(T, (H + 63) / 64);
    const dim3 dq_grid(T, (H + 63) / 64, (D + 255) / 256);
    // Reuse the bounded dKV partial allocation for per-call inputs during
    // stats and dQ. Both phases finish before any native dKV owner uses it.
    const bool private_glm_flash_938 =
        native_dkv && !plan.stats_snapshot && lengths && (T == 4096 || T == 8192 || (T == 8193 && H == 32)) && S == T &&
        (H == 16 || H == 32) && K == 2051 && D == 512 && V == 512 && sparseAttnBwdOnGfx938();
    const size_t partial_capacity   = size_t(plan.groups) * S * D * sizeof(float);
    const size_t kv_snapshot_bytes  = size_t(S) * D * sizeof(bf16);
    const size_t snapshot_row_bytes = size_t(H) * ((D + 2 * V) * sizeof(bf16) + sizeof(float));
    const int private_glm_flash_rows =
        private_glm_flash_938 && partial_capacity > kv_snapshot_bytes
            ? static_cast<int>(std::min<size_t>(T, (partial_capacity - kv_snapshot_bytes) / snapshot_row_bytes))
            : 0;

    auto launch = [&](auto nd_tag) {
        constexpr int ND    = decltype(nd_tag)::value;
        const bool glm52_tp = ND == 36 && native_dkv && K == 2048;
        if (fuse_short_ordered) {
            hipLaunchKernelGGL(
                (sparse_attn_bwd_full_regs_kernel<32, 16, 128, 1, 5, false, 4, false, false, 64, true, 0, true>),
                dim3(T),
                256,
                20480,
                stream,
                q,
                kv,
                out,
                dout,
                lse,
                sink,
                indices,
                lengths,
                nullptr,
                sink_rows,
                pd,
                dq,
                dkv,
                guard,
                T,
                H,
                D,
                S,
                K,
                scale,
                nullptr,
                operands);
            check();
        } else if (glm52_tp) {
            const bf16* q_stats    = q;
            const bf16* kv_stats   = kv;
            const bf16* out_stats  = out;
            const bf16* dout_stats = dout;
            const float* lse_stats = lse;
            if (plan.stats_snapshot)
                snapshot_stats(q_stats, kv_stats, out_stats, dout_stats, lse_stats, scratch + plan.stats_snapshot, T);
            const auto launch_tp = [&](auto heads, auto direct) {
                constexpr int Heads   = decltype(heads)::value;
                constexpr bool Direct = decltype(direct)::value;
                hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel<36,
                                                                  9,
                                                                  2048,
                                                                  1,
                                                                  5,
                                                                  false,
                                                                  4,
                                                                  false,
                                                                  false,
                                                                  Heads,
                                                                  false,
                                                                  0,
                                                                  true,
                                                                  false,
                                                                  false,
                                                                  false,
                                                                  Direct>),
                                   dim3(T),
                                   256,
                                   19200,
                                   stream,
                                   q_stats,
                                   kv_stats,
                                   out_stats,
                                   dout_stats,
                                   lse_stats,
                                   sink,
                                   indices,
                                   lengths,
                                   nullptr,
                                   sink_rows,
                                   pd,
                                   dq,
                                   dkv,
                                   nullptr,
                                   T,
                                   H,
                                   V,
                                   S,
                                   K,
                                   scale);
                hipLaunchKernelGGL(
                    (sparse_attn_bwd_fused2_kernel<36, 16, 2048, 4, 5, true, 4, true, true, Heads, false, 0>),
                    dim3(T, 1, 3),
                    256,
                    8448,
                    stream,
                    q,
                    kv,
                    out,
                    dout,
                    lse,
                    sink,
                    indices,
                    lengths,
                    nullptr,
                    nullptr,
                    pd,
                    dq,
                    dkv,
                    nullptr,
                    T,
                    H,
                    D,
                    S,
                    K,
                    scale);
            };
            if (H == 8)
                launch_tp(std::integral_constant<int, 8>{}, std::false_type{});
            else if (H == 16) {
                if (plan.stats_snapshot)
                    launch_tp(std::integral_constant<int, 16>{}, std::true_type{});
                else
                    launch_tp(std::integral_constant<int, 16>{}, std::false_type{});
            } else {
                if (plan.stats_snapshot)
                    launch_tp(std::integral_constant<int, 32>{}, std::true_type{});
                else
                    launch_tp(std::integral_constant<int, 32>{}, std::false_type{});
            }
            check();
        } else if (guard && !native_dkv && K != 1024) {
            const auto launch_phases = [&](auto width) {
                constexpr int WIDTH         = decltype(width)::value;
                constexpr unsigned pack_lds = 16 * (ND * 16 + 24) * sizeof(bf16);
                const auto launch_full      = [&](auto guard_mode) {
                    constexpr bool skip_padded = ND == 32 && decltype(guard_mode)::value == 5;
                    constexpr int Guard        = skip_padded ? 0 : decltype(guard_mode)::value;
                    const int* dispatch        = skip_padded ? guard : padding;
                    bool local_pack            = false;
                    if constexpr (ND == 32 && WIDTH == 2051) {
                        if (wave_local_qd) {
                            hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel < ND,
                                                ND == 36 ? 9 : 8,
                                                WIDTH,
                                                1,
                                                11,
                                                false,
                                                4,
                                                false,
                                                true,
                                                64,
                                                true,
                                                Guard,
                                                true,
                                                false,
                                                ND == 32 && WIDTH == 2051,
                                                true,
                                                true,
                                                false,
                                                false,
                                                false,
                                                skip_padded >),
                                               stats_grid,
                                               256,
                                               20480,
                                               stream,
                                               q,
                                               kv,
                                               out,
                                               dout,
                                               lse,
                                               sink,
                                               indices,
                                               lengths,
                                               nullptr,
                                               sink_rows,
                                               pd,
                                               dq,
                                               dkv,
                                               guard,
                                               T,
                                               H,
                                               V,
                                               S,
                                               K,
                                               scale,
                                               guard);
                            local_pack = true;
                        }
                    }
                    if (!local_pack) {
                        hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel < ND,
                                            ND == 36 ? 9 : 8,
                                            WIDTH,
                                            1,
                                            11,
                                            false,
                                            4,
                                            false,
                                            false,
                                            64,
                                            true,
                                            Guard,
                                            true,
                                            false,
                                            ND == 32 && WIDTH == 2051,
                                            false,
                                            true,
                                            false,
                                            false,
                                            false,
                                            skip_padded >),
                                           stats_grid,
                                           256,
                                           pack_lds,
                                           stream,
                                           q,
                                           kv,
                                           out,
                                           dout,
                                           lse,
                                           sink,
                                           indices,
                                           lengths,
                                           nullptr,
                                           sink_rows,
                                           pd,
                                           dq,
                                           dkv,
                                           guard,
                                           T,
                                           H,
                                           V,
                                           S,
                                           K,
                                           scale,
                                           dispatch);
                    }
                    check();
                    constexpr bool rope_tail    = ND == 36;
                    const bool fused_rope       = rope_tail && !sparseAttnBwdOnGfx938();
                    const int dq_slices         = rope_tail ? (fused_rope ? 4 : 3) : 2;
                    const auto launch_dq_layout = [&](auto layout) {
                        constexpr bool Native = ND == 32 && WIDTH == 2051 && decltype(layout)::value;
                        hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel < ND,
                                            rope_tail ? 8 : 16,
                                            WIDTH,
                                            4,
                                            rope_tail ? 7 : 5,
                                            true,
                                            4,
                                            true,
                                            true,
                                            64,
                                            false,
                                            Guard,
                                            false,
                                            false,
                                            ND == 32 && WIDTH == 2051,
                                            Native,
                                            true,
                                            false,
                                            false,
                                            false,
                                            skip_padded >),
                                           dim3(T, 1, dq_slices),
                                           256,
                                           Native ? 8192 : (fused_rope ? 4352 : 8448),
                                           stream,
                                           q,
                                           kv,
                                           out,
                                           dout,
                                           lse,
                                           sink,
                                           indices,
                                           lengths,
                                           nullptr,
                                           nullptr,
                                           pd,
                                           dq,
                                           dkv,
                                           nullptr,
                                           T,
                                           H,
                                           D,
                                           S,
                                           K,
                                           scale,
                                           Native ? guard : dispatch);
                    };
                    if (local_pack)
                        launch_dq_layout(std::true_type{});
                    else
                        launch_dq_layout(std::false_type{});
                    check();
                };
                if (padding) {
                    if constexpr (ND == 32 || ND == 36) {
                        const bf16* q_short    = q;
                        const bf16* k_short    = kv;
                        const bf16* o_short    = out;
                        const bf16* do_short   = dout;
                        const float* lse_short = lse;
                        if constexpr (ND == 32) {
                            // K>=2048 leaves at least T*256 KiB in the unused
                            // upper half of stats. These snapshots use under
                            // T*193 KiB plus at most 8 MiB of K (T>=4096).
                            auto* q_copy            = reinterpret_cast<bf16*>(pd + size_t(T) * WIDTH * 32);
                            const size_t q_elements = size_t(T) * 64 * 512;
                            auto* o_copy            = q_copy + q_elements;
                            auto* do_copy           = o_copy + q_elements;
                            auto* k_copy            = do_copy + q_elements;
                            auto* lse_copy          = reinterpret_cast<float*>(k_copy + size_t(S) * 512);
                            hipLaunchKernelGGL(saf_snapshot_padded_nope,
                                               dim3(512),
                                               256,
                                               0,
                                               stream,
                                               reinterpret_cast<const uint4*>(q),
                                               reinterpret_cast<const uint4*>(kv),
                                               reinterpret_cast<const uint4*>(out),
                                               reinterpret_cast<const uint4*>(dout),
                                               lse,
                                               reinterpret_cast<uint4*>(q_copy),
                                               reinterpret_cast<uint4*>(k_copy),
                                               reinterpret_cast<uint4*>(o_copy),
                                               reinterpret_cast<uint4*>(do_copy),
                                               lse_copy,
                                               T,
                                               S,
                                               padding);
                            check();
                            q_short   = q_copy;
                            k_short   = k_copy;
                            o_short   = o_copy;
                            do_short  = do_copy;
                            lse_short = lse_copy;
                        }
                        hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel < ND,
                                            ND == 36 ? 9 : 8,
                                            WIDTH,
                                            1,
                                            5,
                                            false,
                                            4,
                                            false,
                                            false,
                                            32,
                                            false,
                                            16,
                                            true,
                                            false,
                                            false,
                                            false,
                                            true >),
                                           dim3(T),
                                           256,
                                           pack_lds,
                                           stream,
                                           q_short,
                                           k_short,
                                           o_short,
                                           do_short,
                                           lse_short,
                                           sink,
                                           indices,
                                           lengths,
                                           nullptr,
                                           sink_rows,
                                           pd,
                                           dq,
                                           dkv,
                                           nullptr,
                                           T,
                                           32,
                                           V,
                                           S,
                                           K,
                                           scale,
                                           padding);
                        check();
                        hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel<ND,
                                                                          16,
                                                                          WIDTH,
                                                                          4,
                                                                          5,
                                                                          true,
                                                                          4,
                                                                          true,
                                                                          true,
                                                                          32,
                                                                          false,
                                                                          16,
                                                                          true>),
                                           dim3(T, 1, (ND + 15) / 16),
                                           256,
                                           8448,
                                           stream,
                                           q_short,
                                           k_short,
                                           o_short,
                                           do_short,
                                           lse_short,
                                           sink,
                                           indices,
                                           lengths,
                                           nullptr,
                                           nullptr,
                                           pd,
                                           dq,
                                           dkv,
                                           nullptr,
                                           T,
                                           32,
                                           D,
                                           S,
                                           K,
                                           scale,
                                           padding);
                        check();
                        hipLaunchKernelGGL((saf_pack_ordered_h32<ND * 16>),
                                           dim3(T),
                                           256,
                                           0,
                                           stream,
                                           q_short,
                                           do_short,
                                           operands,
                                           dq,
                                           sink_rows,
                                           padding,
                                           guard);
                        check();
                        launch_full(std::integral_constant<int, 5>{});
                        return;
                    }
                }
                launch_full(std::integral_constant<int, 0>{});
            };
            if (K == 2048)
                launch_phases(std::integral_constant<int, 2048>{});
            else
                launch_phases(std::integral_constant<int, 2051>{});
        } else {
            const auto launch_stats = [&](auto full_values, auto width, auto direct) {
                constexpr bool FULL_VALUES = decltype(full_values)::value;
                constexpr int WIDTH        = decltype(width)::value;
                const auto shared_bytes    = 16 * (D + 24) * 2 + WIDTH * sizeof(int);
                hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel < ND,
                                    ND == 36 ? 9 : 8,
                                    WIDTH,
                                    1,
                                    5,
                                    false,
                                    4,
                                    false,
                                    false,
                                    0,
                                    false,
                                    0,
                                    true,
                                    FULL_VALUES,
                                    false,
                                    false,
                                    decltype(direct)::value >),
                                   stats_grid,
                                   256,
                                   shared_bytes,
                                   stream,
                                   q,
                                   kv,
                                   out,
                                   dout,
                                   lse,
                                   sink,
                                   indices,
                                   lengths,
                                   nullptr,
                                   sink_rows,
                                   pd,
                                   dq,
                                   dkv,
                                   nullptr,
                                   T,
                                   H,
                                   V,
                                   S,
                                   K,
                                   scale);
            };
            if constexpr (ND == 32) {
                if (guard && !native_dkv)
                    launch_stats(std::false_type{}, std::integral_constant<int, 1024>{}, std::true_type{});
                else if (fuse_c4_pack) {
                    const auto launch_c4_stats = [&](auto mode) {
                        constexpr int dispatch = decltype(mode)::value;
                        hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel<32,
                                                                          8,
                                                                          1152,
                                                                          1,
                                                                          5,
                                                                          false,
                                                                          4,
                                                                          false,
                                                                          false,
                                                                          64,
                                                                          false,
                                                                          dispatch,
                                                                          true,
                                                                          false,
                                                                          false,
                                                                          false,
                                                                          false,
                                                                          true>),
                                           stats_grid,
                                           256,
                                           16 * (512 + 24) * 2,
                                           stream,
                                           q,
                                           kv,
                                           out,
                                           dout,
                                           lse,
                                           sink,
                                           indices,
                                           lengths,
                                           reinterpret_cast<float*>(operands),
                                           sink_rows,
                                           pd,
                                           dq,
                                           dkv,
                                           guard,
                                           T,
                                           H,
                                           V,
                                           S,
                                           K,
                                           scale);
                        check();
                    };
                    launch_c4_stats(std::integral_constant<int, C4DecodeStats>{});
                    launch_c4_stats(std::integral_constant<int, C4RawStats>{});
                } else if (native_dkv && K == 1152 && H == 64 && D == 512 && V == 512 && S <= 0x200000 &&
                           sparseAttnBwdOnGfx938()) {
                    hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel<32,
                                                                      8,
                                                                      1152,
                                                                      1,
                                                                      5,
                                                                      false,
                                                                      4,
                                                                      false,
                                                                      false,
                                                                      64,
                                                                      false,
                                                                      0,
                                                                      true,
                                                                      false,
                                                                      false,
                                                                      false,
                                                                      false>),
                                       stats_grid,
                                       256,
                                       16 * (512 + 24) * 2,
                                       stream,
                                       q,
                                       kv,
                                       out,
                                       dout,
                                       lse,
                                       sink,
                                       indices,
                                       lengths,
                                       nullptr,
                                       sink_rows,
                                       pd,
                                       dq,
                                       dkv,
                                       nullptr,
                                       T,
                                       H,
                                       V,
                                       S,
                                       K,
                                       scale);
                } else if (native_dkv && K == 2051 && V == 512 && short_heads) {
                    const int batch_rows     = H == 16 ? T : T / 2;
                    const size_t stats_bytes = (size_t(batch_rows) * H * (D + 2 * V) + size_t(S) * D) * sizeof(bf16) +
                                               size_t(batch_rows) * H * sizeof(float);
                    const size_t partial_bytes = size_t(plan.groups) * S * D * sizeof(float);
                    const bool private_stats   = !plan.stats_snapshot && lengths && T == 4096 && S == T &&
                                               (H == 16 || H == 32) && stats_bytes <= partial_bytes &&
                                               (ftrain::currentDevice().arch == "gfx936");
                    const auto launch_private = [&](auto tag) {
                        constexpr int Heads = decltype(tag)::value;
                        const int capacity  = private_glm_flash_rows ? private_glm_flash_rows : batch_rows;
                        for (int begin = 0; begin < T; begin += capacity) {
                            const int rows         = std::min(capacity, T - begin);
                            const size_t row       = size_t(begin) * Heads;
                            const bf16* q_stats    = q + row * D;
                            const bf16* k_stats    = kv;
                            const bf16* out_stats  = out + row * V;
                            const bf16* dout_stats = dout + row * V;
                            const float* lse_stats = lse + row;
                            snapshot_stats(q_stats,
                                           k_stats,
                                           out_stats,
                                           dout_stats,
                                           lse_stats,
                                           reinterpret_cast<char*>(partials),
                                           rows);
                            hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel<32,
                                                                              8,
                                                                              2051,
                                                                              1,
                                                                              5,
                                                                              false,
                                                                              4,
                                                                              false,
                                                                              false,
                                                                              Heads,
                                                                              false,
                                                                              0,
                                                                              true>),
                                               dim3(rows),
                                               256,
                                               16 * (512 + 24) * 2,
                                               stream,
                                               q_stats,
                                               k_stats,
                                               out_stats,
                                               dout_stats,
                                               lse_stats,
                                               sink,
                                               indices + size_t(begin) * K,
                                               lengths + begin,
                                               nullptr,
                                               sink_rows + row,
                                               pd + row * K,
                                               dq + row * D,
                                               dkv,
                                               nullptr,
                                               rows,
                                               Heads,
                                               V,
                                               S,
                                               K,
                                               scale);
                            check();
                            if (private_glm_flash_rows) {
                                hipLaunchKernelGGL(
                                    (sparse_attn_bwd_fused2_kernel<32, 16, 2051, 4, 5, true, 4, true, true, Heads>),
                                    dim3(rows, 1, 2),
                                    256,
                                    8448,
                                    stream,
                                    q_stats,
                                    k_stats,
                                    out_stats,
                                    dout_stats,
                                    lse_stats,
                                    sink,
                                    indices + size_t(begin) * K,
                                    lengths + begin,
                                    nullptr,
                                    nullptr,
                                    pd + row * K,
                                    dq + row * D,
                                    dkv,
                                    nullptr,
                                    rows,
                                    Heads,
                                    D,
                                    S,
                                    K,
                                    scale);
                                check();
                            }
                        }
                    };
                    if (private_stats || private_glm_flash_rows) {
                        if (H == 16)
                            launch_private(std::integral_constant<int, 16>{});
                        else
                            launch_private(std::integral_constant<int, 32>{});
                    } else {
                        const bf16* q_stats    = q;
                        const bf16* k_stats    = kv;
                        const bf16* out_stats  = out;
                        const bf16* dout_stats = dout;
                        const float* lse_stats = lse;
                        if (plan.stats_snapshot)
                            snapshot_stats(
                                q_stats, k_stats, out_stats, dout_stats, lse_stats, scratch + plan.stats_snapshot, T);
                        const auto launch_glm_stats = [&](auto heads, auto direct) {
                            constexpr int Heads = decltype(heads)::value;
                            hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel<32,
                                                                              8,
                                                                              2051,
                                                                              1,
                                                                              5,
                                                                              false,
                                                                              4,
                                                                              false,
                                                                              false,
                                                                              Heads,
                                                                              false,
                                                                              0,
                                                                              true,
                                                                              false,
                                                                              false,
                                                                              false,
                                                                              decltype(direct)::value>),
                                               dim3(T),
                                               256,
                                               16 * (512 + 24) * 2,
                                               stream,
                                               q_stats,
                                               k_stats,
                                               out_stats,
                                               dout_stats,
                                               lse_stats,
                                               sink,
                                               indices,
                                               lengths,
                                               nullptr,
                                               sink_rows,
                                               pd,
                                               dq,
                                               dkv,
                                               nullptr,
                                               T,
                                               H,
                                               V,
                                               S,
                                               K,
                                               scale);
                        };
                        if (H == 8)
                            launch_glm_stats(std::integral_constant<int, 8>{}, std::false_type{});
                        else if (H == 16) {
                            if (plan.stats_snapshot)
                                launch_glm_stats(std::integral_constant<int, 16>{}, std::true_type{});
                            else
                                launch_glm_stats(std::integral_constant<int, 16>{}, std::false_type{});
                        } else {
                            if (plan.stats_snapshot)
                                launch_glm_stats(std::integral_constant<int, 32>{}, std::true_type{});
                            else
                                launch_glm_stats(std::integral_constant<int, 32>{}, std::false_type{});
                        }
                    }
                } else if (fuse_csa2_pack) {
                    const auto launch_csa2 = [&](auto coherence, auto stats) {
                        constexpr bool Coherent = decltype(coherence)::value;
                        hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel<32,
                                                                          8,
                                                                          640,
                                                                          1,
                                                                          5,
                                                                          false,
                                                                          4,
                                                                          false,
                                                                          false,
                                                                          0,
                                                                          false,
                                                                          0,
                                                                          true,
                                                                          false,
                                                                          false,
                                                                          false,
                                                                          true,
                                                                          true,
                                                                          Coherent,
                                                                          decltype(stats)::value>),
                                           stats_grid,
                                           256,
                                           16 * (512 + 24) * 2 + 640 * sizeof(int),
                                           stream,
                                           q,
                                           kv,
                                           out,
                                           dout,
                                           lse,
                                           sink,
                                           indices,
                                           lengths,
                                           reinterpret_cast<float*>(operands),
                                           sink_rows,
                                           pd,
                                           dq,
                                           dkv,
                                           guard,
                                           T,
                                           H,
                                           V,
                                           S,
                                           K,
                                           scale);
                    };
                    if (T == 4096 && S == 36992 && H == 64)
                        launch_csa2(std::true_type{}, std::false_type{});
                    else if (T >= 16384 && T <= 16385 && S >= 5 * T && S <= 5 * T + 256 && H == 64 && lengths)
                        launch_csa2(std::false_type{}, std::true_type{});
                    else
                        launch_csa2(std::false_type{}, std::false_type{});
                } else if (K == 640 && sparseAttnBwdOnGfx938())
                    launch_stats(std::false_type{}, std::integral_constant<int, 640>{}, std::true_type{});
                else if (K == 640 && H == 64 && T == 4096 && S == 5120 && (ftrain::currentDevice().arch == "gfx936"))
                    launch_stats(std::false_type{}, std::integral_constant<int, 640>{}, std::true_type{});
                else if (K == 640 && (H == 32 || H == 64) && V == 512 && !guard && plan.bitmap && !cp16_wave)
                    // Use the fixed K640 producer with register-staged K for the ordered bitmap.
                    launch_stats(std::false_type{}, std::integral_constant<int, 640>{}, std::false_type{});
                else if (K == 640 || short_window || native_dkv)
                    launch_stats(std::false_type{}, std::integral_constant<int, 0>{}, std::false_type{});
                else
                    launch_stats(std::false_type{}, std::integral_constant<int, 0>{}, std::true_type{});
            } else {
                if (V == D)
                    launch_stats(std::true_type{}, std::integral_constant<int, 0>{}, std::true_type{});
                else if (H == 8 && bf16SparseAttnBwdUseGlmTp(T, H, D, V, S, K, lengths != nullptr))
                    // Register-staged K avoids direct LDS races between ordered calls.
                    launch_stats(std::false_type{}, std::integral_constant<int, 0>{}, std::false_type{});
                else
                    launch_stats(std::false_type{}, std::integral_constant<int, 0>{}, std::true_type{});
            }
            check();
            const auto launch_dq = [&](auto raw, auto width) {
                constexpr bool RAW  = decltype(raw)::value;
                constexpr int WIDTH = decltype(width)::value;
                hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel<ND, 16, WIDTH, 4, 5, true, 4, RAW, true>),
                                   dq_grid,
                                   256,
                                   8448,
                                   stream,
                                   q,
                                   kv,
                                   out,
                                   dout,
                                   lse,
                                   sink,
                                   indices,
                                   lengths,
                                   nullptr,
                                   nullptr,
                                   pd,
                                   dq,
                                   dkv,
                                   nullptr,
                                   T,
                                   H,
                                   D,
                                   S,
                                   K,
                                   scale);
            };
            if constexpr (ND == 32) {
                if (private_glm_flash_rows) {
                    // dQ has already consumed each batch's private K.
                } else if (native_dkv && K == 2051 && V == 512 && (H == 16 || H == 32) && S <= 0x200000 &&
                           sparseAttnBwdOnGfx938()) {
                    const auto launch_glm_dq = [&](auto heads) {
                        constexpr int Heads = decltype(heads)::value;
                        hipLaunchKernelGGL(
                            (sparse_attn_bwd_fused2_kernel<32, 16, 2051, 4, 5, true, 4, true, true, Heads>),
                            dq_grid,
                            256,
                            8448,
                            stream,
                            q,
                            kv,
                            out,
                            dout,
                            lse,
                            sink,
                            indices,
                            lengths,
                            nullptr,
                            nullptr,
                            pd,
                            dq,
                            dkv,
                            nullptr,
                            T,
                            H,
                            D,
                            S,
                            K,
                            scale);
                    };
                    if (H == 16)
                        launch_glm_dq(std::integral_constant<int, 16>{});
                    else
                        launch_glm_dq(std::integral_constant<int, 32>{});
                } else if (native_dkv && H == 64 && K == 1152 && V == 512 && lengths && sparseAttnBwdOnGfx938()) {
                    hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel<32, 16, 1152, 4, 5, true, 4, true, true, 64>),
                                       dq_grid,
                                       256,
                                       8448,
                                       stream,
                                       q,
                                       kv,
                                       out,
                                       dout,
                                       lse,
                                       sink,
                                       indices,
                                       lengths,
                                       nullptr,
                                       nullptr,
                                       pd,
                                       dq,
                                       dkv,
                                       nullptr,
                                       T,
                                       H,
                                       D,
                                       S,
                                       K,
                                       scale);
                } else if (short_window) {
                    // Register-backed K staging keeps dQ stable across streams.
                    hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel<32, 16, 0, 4, 5, true, 4, false, false>),
                                       dq_grid,
                                       256,
                                       8448,
                                       stream,
                                       q,
                                       kv,
                                       out,
                                       dout,
                                       lse,
                                       sink,
                                       indices,
                                       lengths,
                                       nullptr,
                                       nullptr,
                                       pd,
                                       dq,
                                       dkv,
                                       nullptr,
                                       T,
                                       H,
                                       D,
                                       S,
                                       K,
                                       scale);
                } else if (K == 640) {
                    if (fuse_csa2_pack && T >= 16384 && T <= 16385 && S >= 5 * T && S <= 5 * T + 256 && H == 64 &&
                        lengths) {
                        hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel<32,
                                                                          16,
                                                                          640,
                                                                          4,
                                                                          5,
                                                                          true,
                                                                          4,
                                                                          true,
                                                                          true,
                                                                          0,
                                                                          false,
                                                                          0,
                                                                          false,
                                                                          false,
                                                                          false,
                                                                          false,
                                                                          true,
                                                                          false,
                                                                          false,
                                                                          true>),
                                           dq_grid,
                                           256,
                                           8448,
                                           stream,
                                           q,
                                           kv,
                                           out,
                                           dout,
                                           lse,
                                           sink,
                                           indices,
                                           lengths,
                                           nullptr,
                                           nullptr,
                                           pd,
                                           dq,
                                           dkv,
                                           nullptr,
                                           T,
                                           H,
                                           D,
                                           S,
                                           K,
                                           scale);
                    } else if (fuse_csa2_pack && T == 4096 && S == 36992 && H == 64) {
                        hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel<32,
                                                                          16,
                                                                          640,
                                                                          4,
                                                                          5,
                                                                          true,
                                                                          4,
                                                                          true,
                                                                          true,
                                                                          0,
                                                                          false,
                                                                          0,
                                                                          false,
                                                                          false,
                                                                          false,
                                                                          false,
                                                                          true,
                                                                          false,
                                                                          true>),
                                           dq_grid,
                                           256,
                                           8448,
                                           stream,
                                           q,
                                           kv,
                                           out,
                                           dout,
                                           lse,
                                           sink,
                                           indices,
                                           lengths,
                                           nullptr,
                                           nullptr,
                                           pd,
                                           dq,
                                           dkv,
                                           nullptr,
                                           T,
                                           H,
                                           D,
                                           S,
                                           K,
                                           scale);
                    } else {
                        launch_dq(std::true_type{}, std::integral_constant<int, 640>{});
                    }
                } else if (guard && !native_dkv) {
                    launch_dq(std::true_type{}, std::integral_constant<int, 0>{});
                } else {
                    launch_dq(std::false_type{}, std::integral_constant<int, 0>{});
                }
            } else
                launch_dq(std::false_type{}, std::integral_constant<int, 0>{});
            check();
        }
        const int rows = bitmap_ordered ? plan.bitmap_rows_per_group : (T + plan.groups - 1) / plan.groups;
        if constexpr (ND == 32) {
            // For a small grid the unpacked reducer has more key owners
            // and avoids reading and writing a packed Q/dO workspace.
            const auto packed_ctas = ((int64_t(S) + 31) / 32) * 3 * plan.groups;
            if (!guard && V == 512 && packed_ctas < 1024) {
                const dim3 grid((S + 15) / 16, 8, plan.groups);
                hipLaunchKernelGGL((saf_deterministic_dkv<512>),
                                   grid,
                                   256,
                                   0,
                                   stream,
                                   q,
                                   dout,
                                   pd,
                                   inverse,
                                   next,
                                   partials,
                                   T,
                                   H,
                                   K,
                                   S,
                                   rows);
                check();
                return;
            }
        }
        const bool c4               = K == 1152 && H == 64 && D == 512 && V == 512;
        const bool gfx938_wide_pack = (short_window || c4) && sparseAttnBwdOnGfx938();
        if (fuse_short_ordered || (fuse_c4_pack && sparseAttnBwdOnGfx938())) {
            // The ordered stats producer already wrote the packed operands.
        } else if (!fuse_csa2_pack && guard && K == 1024 && V == 512 &&
                   ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(dout)) & 15u) == 0) {
            hipLaunchKernelGGL((saf_pack_qd_mls<>), dim3(T), 256, 0, stream, q, dout, operands, nullptr);
            check();
        } else if (!fuse_csa2_pack && native_dkv && (csa2 || gfx938_wide_pack) &&
                   ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(dout)) & 15u) == 0) {
            hipLaunchKernelGGL((saf_pack_qd_mls<true>), dim3(T), 256, 0, stream, q, dout, operands, guard);
            check();
        } else if (!fuse_csa2_pack && native_dkv) {
            // The unique owner evaluates zero operands for absent keys. Its
            // duplicate-chain fallback also covers nonfinite Q and dO.
            hipLaunchKernelGGL((saf_deterministic_pack_qd<true>),
                               dim3(T),
                               256,
                               0,
                               stream,
                               q,
                               dout,
                               operands,
                               H,
                               D,
                               V,
                               plan.heads,
                               guard);
            check();
        } else if (!guard || K == 1024) {
            hipLaunchKernelGGL((saf_deterministic_pack_qd<>),
                               dim3(T),
                               256,
                               0,
                               stream,
                               q,
                               dout,
                               operands,
                               H,
                               D,
                               V,
                               plan.heads,
                               nullptr);
            check();
        }
        if constexpr (ND == 32) {
            if (!guard && (plan.bitmap || r1_sink_bitmap) && (H == 32 || H == 64) && V == 512) {
                constexpr int KeyRows     = 32;
                constexpr int R1KeyRows   = 64;
                const int query_tile_rows = r1_sink_bitmap ? R1KeyRows : KeyRows;
                const int tiles           = (S + query_tile_rows - 1) / query_tile_rows;
                auto* bitmap              = reinterpret_cast<unsigned*>(scratch + plan.bitmap);
                if (r1_sink_bitmap) {
                    // The same-stream dSink reduction retires the last reader.
                    // This shape needs 64 KiB of the existing 1 MiB sink_rows region.
                    hipLaunchKernelGGL(saf_deterministic_reduce_sink, dim3(H), 256, 0, stream, sink_rows, dsink, T, H);
                    check();
                    bitmap = reinterpret_cast<unsigned*>(sink_rows);
                }
                bf16SparseAttnBwdZeroWorkspace(stream, bitmap, size_t(tiles) * ((T + 31) / 32) * sizeof(unsigned));
                if (r1_sink_bitmap) {
                    hipLaunchKernelGGL((saf_ordered_query_bitmap<R1KeyRows, true>),
                                       dim3(T),
                                       256,
                                       0,
                                       stream,
                                       indices,
                                       lengths,
                                       bitmap,
                                       T,
                                       S,
                                       K);
                } else {
                    hipLaunchKernelGGL((saf_ordered_query_bitmap<KeyRows, true>),
                                       dim3(T),
                                       256,
                                       0,
                                       stream,
                                       indices,
                                       lengths,
                                       bitmap,
                                       T,
                                       S,
                                       K);
                }
                // Preserve each output's original query order. The bitmap only
                // skips queries that contribute no key to this tile.
                const unsigned owners          = tiles * ((D + 191) / 192) * plan.groups;
                const auto launch_bitmap_owner = [&](auto head_count) {
                    constexpr int Heads = decltype(head_count)::value;
                    hipLaunchKernelGGL(
                        (saf_deterministic_dkv_vector<512, 256, 2, 3, Heads, false, true, false, KeyRows>),
                        dim3(owners),
                        256,
                        KeyRows * (Heads + 4) * sizeof(float),
                        stream,
                        operands,
                        pd,
                        inverse,
                        next,
                        partials,
                        T,
                        H,
                        K,
                        S,
                        rows,
                        plan.groups,
                        nullptr,
                        nullptr,
                        nullptr,
                        bitmap);
                };
                if (cp16_wave) {
                    hipLaunchKernelGGL((saf_csa2_dkv_wave<false, true>),
                                       dim3(tiles * 2 * plan.groups),
                                       256,
                                       0,
                                       stream,
                                       operands,
                                       pd,
                                       inverse,
                                       next,
                                       partials,
                                       T,
                                       S,
                                       rows,
                                       plan.groups,
                                       nullptr,
                                       nullptr,
                                       bitmap);
                } else if (r1_sink_bitmap) {
                    // Eight waves cover 256 columns and reuse Q/dO across 64 keys.
                    hipLaunchKernelGGL(
                        (saf_deterministic_dkv_vector<512, 512, 4, 2, 64, false, true, false, R1KeyRows, true>),
                        dim3(tiles * ((D + 255) / 256) * plan.groups),
                        512,
                        R1KeyRows * 68 * sizeof(float),
                        stream,
                        operands,
                        pd,
                        inverse,
                        next,
                        partials,
                        T,
                        H,
                        K,
                        S,
                        rows,
                        plan.groups,
                        nullptr,
                        nullptr,
                        nullptr,
                        bitmap);
                } else if (H == 64) {
                    launch_bitmap_owner(std::integral_constant<int, 64>{});
                } else {
                    launch_bitmap_owner(std::integral_constant<int, 32>{});
                }
                check();
                return;
            }
        }
        if (compact_inverse) {
            hipLaunchKernelGGL(saf_restore_ordered_inverse,
                               dim3(min(T, 256)),
                               256,
                               0,
                               stream,
                               indices,
                               lengths,
                               inverse,
                               next,
                               T,
                               S,
                               guard);
            check();
        }
        if constexpr (ND == 32) {
            if (bitmap_ordered) {
                auto* bitmap    = reinterpret_cast<unsigned*>(scratch + plan.bitmap);
                const int keys  = K == 128 ? 128 : 96;
                const int tiles = (S + keys - 1) / keys;
                if (ordinal_fallback) {
                    bf16SparseAttnBwdZeroWorkspace(stream, ordinal_fallback, sizeof(int));
                    hipLaunchKernelGGL(csa2_check_ordinal_indices,
                                       dim3(T),
                                       256,
                                       0,
                                       stream,
                                       indices,
                                       lengths,
                                       guard,
                                       selection,
                                       ordinal_fallback,
                                       S);
                    hipLaunchKernelGGL(csa2_clear_hash_on_ordinal_fallback,
                                       dim3(1024),
                                       256,
                                       0,
                                       stream,
                                       inverse,
                                       inverse_bytes / sizeof(int),
                                       guard,
                                       selection,
                                       ordinal_fallback);
                    if (slot_fallback)
                        hipLaunchKernelGGL((csa2_write_inverse<640, true, true, true, true, true>),
                                           dim3(T),
                                           256,
                                           0,
                                           stream,
                                           indices,
                                           lengths,
                                           inverse,
                                           next,
                                           guard,
                                           S,
                                           selection,
                                           slot_fallback,
                                           ordinal_fallback);
                    else
                        hipLaunchKernelGGL((csa2_write_inverse<640, true, true, false, true, true>),
                                           dim3(T),
                                           256,
                                           0,
                                           stream,
                                           indices,
                                           lengths,
                                           inverse,
                                           next,
                                           guard,
                                           S,
                                           selection,
                                           nullptr,
                                           ordinal_fallback);
                    hipLaunchKernelGGL(csa2_write_ordinal_inverse,
                                       dim3(T),
                                       256,
                                       size_t(tiles) * sizeof(uint4),
                                       stream,
                                       indices,
                                       lengths,
                                       guard,
                                       selection,
                                       ordinal_fallback,
                                       reinterpret_cast<uint4*>(inverse),
                                       tiles);
                    check();
                }
                if (short_bitmap_owner) {
                    hipLaunchKernelGGL(saf_select_short_duplicate_slots, dim3(1), 1, 0, stream, guard, selection);
                } else {
                    const size_t bitmap_words = size_t(tiles) * ((T + 31) / 32);
                    if (direct_slots) {
                        hipLaunchKernelGGL(saf_clear_large_inverse,
                                           dim3(256),
                                           256,
                                           0,
                                           stream,
                                           reinterpret_cast<int*>(bitmap),
                                           bitmap_words,
                                           selection);
                    } else {
                        bf16SparseAttnBwdZeroWorkspace(stream, bitmap, bitmap_words * sizeof(unsigned));
                    }
                    if (K == 128)
                        hipLaunchKernelGGL((saf_ordered_query_bitmap<128>),
                                           dim3(T),
                                           256,
                                           0,
                                           stream,
                                           indices,
                                           lengths,
                                           bitmap,
                                           T,
                                           S,
                                           K);
                    else
                        hipLaunchKernelGGL((saf_ordered_query_bitmap<96>),
                                           dim3(T),
                                           256,
                                           0,
                                           stream,
                                           indices,
                                           lengths,
                                           bitmap,
                                           T,
                                           S,
                                           K,
                                           direct_slots ? selection : nullptr);
                    check();
                }
                if (selection) {
                    const size_t accumulator_elements = size_t(S) * D;
                    float* buffer                     = partials + accumulator_elements;
                    auto* slot_bitmap                 = reinterpret_cast<unsigned*>(buffer + size_t(batch) * K * D);
                    const int words                   = batch / 32;
                    const size_t vectors              = size_t(S) * (words / 4);
                    const auto launch_slots           = [&](auto width) {
                        constexpr int Width = decltype(width)::value;
                        for (int begin = 0; begin < T; begin += batch) {
                            const int end = std::min(T, begin + batch);
                            hipLaunchKernelGGL(csa2_clear_slot_bitmap,
                                               dim3(256),
                                               256,
                                               0,
                                               stream,
                                               reinterpret_cast<uint4*>(slot_bitmap),
                                               vectors,
                                               selection);
                            hipLaunchKernelGGL((csa2_slot_gradients<Width>),
                                               dim3(512),
                                               512,
                                               0,
                                               stream,
                                               pd,
                                               operands,
                                               indices,
                                               lengths,
                                               buffer,
                                               slot_bitmap,
                                               words,
                                               begin,
                                               end,
                                               S,
                                               selection);
                            if (hashed_inverse)
                                hipLaunchKernelGGL((csa2_gather_slot_gradients<Width, true>),
                                                   dim3((S + 15) / 16),
                                                   256,
                                                   0,
                                                   stream,
                                                   buffer,
                                                   inverse,
                                                   next,
                                                   slot_bitmap,
                                                   partials,
                                                   words,
                                                   S,
                                                   begin,
                                                   end,
                                                   selection);
                            else
                                hipLaunchKernelGGL((csa2_gather_slot_gradients<Width, false>),
                                                   dim3((S + 15) / 16),
                                                   256,
                                                   0,
                                                   stream,
                                                   buffer,
                                                   inverse,
                                                   next,
                                                   slot_bitmap,
                                                   partials,
                                                   words,
                                                   S,
                                                   begin,
                                                   end,
                                                   selection);
                        }
                        check();
                    };
                    if (direct_slots) {
                        // The grouped and direct-slot paths are exclusive. The first
                        // grouped activity word is free while slot gradients are selected.
                        int* local_fallback =
                            csa2 && !key_major && lengths && T >= 4096 && S > T + 128 && sparseAttnBwdOnGfx938()
                                ? activity
                                : nullptr;
                        if (local_fallback) {
                            bf16SparseAttnBwdZeroWorkspace(stream, local_fallback, sizeof(int));
                            hipLaunchKernelGGL(csa2_check_local_window,
                                               dim3(T),
                                               256,
                                               0,
                                               stream,
                                               indices,
                                               lengths,
                                               guard,
                                               local_fallback,
                                               selection,
                                               T,
                                               S);
                            hipLaunchKernelGGL((csa2_local_window_gradients<64>),
                                               dim3((T + 191) / 64, 2),
                                               256,
                                               0,
                                               stream,
                                               pd,
                                               operands,
                                               lengths,
                                               dkv,
                                               selection,
                                               local_fallback,
                                               T);
                        }
                        const int gather_blocks = directory_in_partial ? 2048 : INT_MAX;
                        for (int begin = 0; begin < T; begin += batch) {
                            const int end = std::min(T, begin + batch);
                            hipLaunchKernelGGL(csa2_clear_batch_directory,
                                               dim3(256),
                                               256,
                                               0,
                                               stream,
                                               reinterpret_cast<uint4*>(slot_bitmap),
                                               vectors,
                                               selection,
                                               list_size);
                            if (key_major) {
                                const auto launch_key_major = [&](auto check_duplicates) {
                                    constexpr bool Check = decltype(check_duplicates)::value;
                                    hipLaunchKernelGGL((csa2_make_batch_slot_directory<Check>),
                                                       dim3(end - begin),
                                                       256,
                                                       0,
                                                       stream,
                                                       indices,
                                                       lengths,
                                                       next,
                                                       directory,
                                                       slot_bitmap,
                                                       list_size + 1,
                                                       words,
                                                       begin,
                                                       S,
                                                       selection,
                                                       slot_fallback);
                                    hipLaunchKernelGGL((csa2_build_slot_list<Check>),
                                                       dim3((S + 63) / 64),
                                                       256,
                                                       0,
                                                       stream,
                                                       directory,
                                                       slot_bitmap,
                                                       list_bounds,
                                                       remapped_slots,
                                                       list_size,
                                                       next,
                                                       begin,
                                                       words,
                                                       end - begin,
                                                       S,
                                                       selection,
                                                       slot_fallback);
                                    hipLaunchKernelGGL((csa2_slot_gradients_direct<64, true, Check>),
                                                       dim3(512),
                                                       256,
                                                       0,
                                                       stream,
                                                       pd,
                                                       operands,
                                                       indices,
                                                       lengths,
                                                       buffer,
                                                       slot_bitmap,
                                                       words,
                                                       begin,
                                                       end,
                                                       S,
                                                       selection,
                                                       next,
                                                       directory,
                                                       remapped_slots,
                                                       slot_fallback);
                                };
                                if (slot_fallback) {
                                    launch_key_major(std::true_type{});
                                    hipLaunchKernelGGL(csa2_gather_short_slots,
                                                       dim3(std::min(gather_blocks, (S + 3) / 4)),
                                                       256,
                                                       0,
                                                       stream,
                                                       buffer,
                                                       list_bounds,
                                                       directory,
                                                       next,
                                                       slot_bitmap,
                                                       partials,
                                                       words,
                                                       S,
                                                       begin,
                                                       end,
                                                       selection,
                                                       slot_fallback);
                                } else {
                                    launch_key_major(std::false_type{});
                                    hipLaunchKernelGGL((csa2_gather_slot_list<32, 2>),
                                                       dim3(std::min(gather_blocks, (S + 7) / 8)),
                                                       256,
                                                       0,
                                                       stream,
                                                       reinterpret_cast<const float4*>(buffer),
                                                       list_bounds,
                                                       reinterpret_cast<float4*>(partials),
                                                       S,
                                                       begin,
                                                       selection);
                                }
                            } else {
                                const auto launch_direct = [&](auto slot_count) {
                                    constexpr int Slots = decltype(slot_count)::value;
                                    hipLaunchKernelGGL((csa2_slot_gradients_direct<Slots>),
                                                       dim3(512),
                                                       256,
                                                       0,
                                                       stream,
                                                       pd,
                                                       operands,
                                                       indices,
                                                       lengths,
                                                       buffer,
                                                       slot_bitmap,
                                                       words,
                                                       begin,
                                                       end,
                                                       S,
                                                       selection,
                                                       next,
                                                       directory);
                                };
                                if (local_fallback) {
                                    if (T >= 16384 && T <= 16385 && S >= 5 * T && S <= 5 * T + 256) {
                                        // Publish the same ordered links in parallel before the MMAC tile.
                                        hipLaunchKernelGGL((csa2_make_batch_slot_directory<false, true>),
                                                           dim3(end - begin),
                                                           256,
                                                           0,
                                                           stream,
                                                           indices,
                                                           lengths,
                                                           next,
                                                           directory,
                                                           slot_bitmap,
                                                           nullptr,
                                                           words,
                                                           begin,
                                                           S,
                                                           selection,
                                                           reinterpret_cast<const unsigned*>(local_fallback));
                                        hipLaunchKernelGGL((csa2_slot_gradients_direct<64, false, false, true, true>),
                                                           dim3(512),
                                                           256,
                                                           0,
                                                           stream,
                                                           pd,
                                                           operands,
                                                           indices,
                                                           lengths,
                                                           buffer,
                                                           slot_bitmap,
                                                           words,
                                                           begin,
                                                           end,
                                                           S,
                                                           selection,
                                                           next,
                                                           directory,
                                                           nullptr,
                                                           reinterpret_cast<const unsigned*>(local_fallback));
                                    } else {
                                        hipLaunchKernelGGL((csa2_slot_gradients_direct<64, false, false, true>),
                                                           dim3(512),
                                                           256,
                                                           0,
                                                           stream,
                                                           pd,
                                                           operands,
                                                           indices,
                                                           lengths,
                                                           buffer,
                                                           slot_bitmap,
                                                           words,
                                                           begin,
                                                           end,
                                                           S,
                                                           selection,
                                                           next,
                                                           directory,
                                                           nullptr,
                                                           reinterpret_cast<const unsigned*>(local_fallback));
                                    }
                                } else if (T >= 4096)
                                    launch_direct(std::integral_constant<int, 64>{});
                                else
                                    launch_direct(std::integral_constant<int, 32>{});
                                const auto gather_direct = [&](auto lanes) {
                                    constexpr int Lanes = decltype(lanes)::value;
                                    constexpr int Keys  = 256 / Lanes;
                                    hipLaunchKernelGGL((csa2_gather_slot_gradients_direct<640, Lanes>),
                                                       dim3(std::min(gather_blocks, (S + Keys - 1) / Keys)),
                                                       256,
                                                       0,
                                                       stream,
                                                       buffer,
                                                       reinterpret_cast<const int*>(directory),
                                                       next,
                                                       slot_bitmap,
                                                       partials,
                                                       words,
                                                       S,
                                                       begin,
                                                       end,
                                                       selection);
                                };
                                if (local_fallback && T >= 16384 && T <= 16385 && S >= 5 * T && S <= 5 * T + 256) {
                                    hipLaunchKernelGGL((csa2_gather_slot_gradients_direct<640, 64, true>),
                                                       dim3(std::min(gather_blocks, (S + 3) / 4)),
                                                       256,
                                                       0,
                                                       stream,
                                                       buffer,
                                                       reinterpret_cast<const int*>(directory),
                                                       next,
                                                       slot_bitmap,
                                                       partials,
                                                       words,
                                                       S,
                                                       begin,
                                                       end,
                                                       selection);
                                } else if (T <= 8193)
                                    gather_direct(std::integral_constant<int, 64>{});
                                else
                                    gather_direct(std::integral_constant<int, 32>{});
                            }
                        }
                        check();
                        if (local_fallback) {
                            hipLaunchKernelGGL((csa2_cast_slot_accumulator<true>),
                                               dim3(512),
                                               256,
                                               0,
                                               stream,
                                               reinterpret_cast<const float4*>(partials),
                                               dkv,
                                               accumulator_elements / 4,
                                               selection,
                                               local_fallback,
                                               size_t(T + 128) * D / 4);
                        } else {
                            hipLaunchKernelGGL((csa2_cast_slot_accumulator<>),
                                               dim3(512),
                                               256,
                                               0,
                                               stream,
                                               reinterpret_cast<const float4*>(partials),
                                               dkv,
                                               accumulator_elements / 4,
                                               selection);
                        }
                    } else {
                        if (K == 128)
                            launch_slots(std::integral_constant<int, 128>{});
                        else if (K == 160)
                            launch_slots(std::integral_constant<int, 160>{});
                        else
                            launch_slots(std::integral_constant<int, 640>{});
                        hipLaunchKernelGGL((csa2_cast_slot_accumulator<>),
                                           dim3(512),
                                           256,
                                           0,
                                           stream,
                                           reinterpret_cast<const float4*>(partials),
                                           dkv,
                                           accumulator_elements / 4,
                                           selection);
                    }
                    check();
                }
                const auto launch_ordered = [&](auto width, auto tile) {
                    constexpr int Width = decltype(width)::value;
                    constexpr int Keys  = decltype(tile)::value;
                    hipLaunchKernelGGL(
                        (saf_ordered_dkv_wide<Width, 512, 64, Keys / 16, false, false, 0, 64, false, true>),
                        dim3(tiles, plan.groups),
                        Keys * 8,
                        Keys * 68 * 4,
                        stream,
                        pd,
                        inverse,
                        operands,
                        guard,
                        partials,
                        activity,
                        T,
                        S,
                        rows,
                        nullptr,
                        bitmap,
                        selection);
                };
                if (K == 128)
                    launch_ordered(std::integral_constant<int, 128>{}, std::integral_constant<int, 128>{});
                else if (K == 160)
                    launch_ordered(std::integral_constant<int, 160>{}, std::integral_constant<int, 96>{});
                else if (hashed_inverse) {
                    hipLaunchKernelGGL((saf_ordered_dkv_wide<640, 512, 64, 6, false, false, 4>),
                                       dim3(tiles, plan.groups),
                                       768,
                                       96 * 68 * 4,
                                       stream,
                                       pd,
                                       inverse,
                                       operands,
                                       guard,
                                       partials,
                                       activity,
                                       T,
                                       S,
                                       rows,
                                       nullptr,
                                       bitmap,
                                       selection,
                                       ordinal_fallback);
                    if (ordinal_fallback)
                        hipLaunchKernelGGL((saf_ordered_dkv_wide<640, 512, 64, 6, false, false, 5>),
                                           dim3(tiles, plan.groups),
                                           768,
                                           96 * 68 * 4,
                                           stream,
                                           pd,
                                           inverse,
                                           operands,
                                           guard,
                                           partials,
                                           activity,
                                           T,
                                           S,
                                           rows,
                                           nullptr,
                                           bitmap,
                                           selection,
                                           ordinal_fallback);
                } else
                    launch_ordered(std::integral_constant<int, 640>{}, std::integral_constant<int, 96>{});
                check();
            }
        }
        if (native_dkv && !bitmap_ordered) {
            const auto launch_native = [&](auto width, auto heads) {
                constexpr int WIDTH      = decltype(width)::value;
                constexpr int InputHeads = decltype(heads)::value;
                constexpr int HC         = InputHeads < 16 ? 16 : InputHeads;
                constexpr int keys       = HC == 64 ? 96 : 64;
                hipLaunchKernelGGL((saf_ordered_dkv_wide<WIDTH, ND * 16, HC, keys / 16, false, false, 0, InputHeads>),
                                   dim3((S + keys - 1) / keys, plan.groups),
                                   keys * 8,
                                   keys * (HC + 4) * 4,
                                   stream,
                                   pd,
                                   inverse,
                                   operands,
                                   guard,
                                   partials,
                                   activity,
                                   T,
                                   S,
                                   rows);
            };
            const auto launch_width = [&](auto width) {
                if (H == 8)
                    launch_native(width, std::integral_constant<int, 8>{});
                else if (H == 16)
                    launch_native(width, std::integral_constant<int, 16>{});
                else
                    launch_native(width, std::integral_constant<int, 32>{});
            };
            if (K == 128)
                launch_native(std::integral_constant<int, 128>{}, std::integral_constant<int, 64>{});
            else if (K == 160)
                launch_native(std::integral_constant<int, 160>{}, std::integral_constant<int, 64>{});
            else if (fuse_c4_pack) {
                constexpr int keys = 96;
                hipLaunchKernelGGL((saf_ordered_dkv_wide<1152, 512, 64, 6, false, false, 0, 64, false, false, 1>),
                                   dim3((S + keys - 1) / keys, plan.groups),
                                   keys * 8,
                                   keys * 68 * 4,
                                   stream,
                                   pd,
                                   inverse,
                                   operands,
                                   guard,
                                   partials,
                                   activity,
                                   T,
                                   S,
                                   rows);
                hipLaunchKernelGGL((saf_ordered_dkv_wide<1152, 512, 64, 6, false, false, 0, 64, false, false, 2>),
                                   dim3((S + keys - 1) / keys, plan.groups),
                                   keys * 8,
                                   keys * 68 * 4,
                                   stream,
                                   pd,
                                   inverse,
                                   operands,
                                   guard,
                                   partials,
                                   activity,
                                   T,
                                   S,
                                   rows);
            } else if (K == 1152)
                launch_native(std::integral_constant<int, 1152>{}, std::integral_constant<int, 64>{});
            else if (K == 2048)
                launch_width(std::integral_constant<int, 2048>{});
            else
                launch_width(std::integral_constant<int, 2051>{});
        } else if (guard && !bitmap_ordered) {
            const auto launch_wide = [&](auto width) {
                constexpr int WIDTH = decltype(width)::value;
                const auto run      = [&](auto head_tag) {
                    constexpr int HC        = decltype(head_tag)::value;
                    constexpr int keys      = WIDTH == 1024 ? 64 : 96;
                    const auto launch_owner = [&](auto mask_tag, auto pd_tag) {
                        constexpr bool Mask = decltype(mask_tag)::value;
                        hipLaunchKernelGGL(
                            (saf_ordered_dkv_wide<WIDTH, ND * 16, HC, keys / 16, Mask, decltype(pd_tag)::value>),
                            dim3((S + keys - 1) / keys, plan.groups),
                            keys * 8,
                            keys * (HC + 4) * 4,
                            stream,
                            pd,
                            inverse,
                            operands,
                            guard,
                            partials,
                            activity,
                            T,
                            S,
                            rows,
                            padding);
                    };
                    if constexpr (WIDTH == 2051 && ND == 32 && HC == 64) {
                        if (pair_queries) {
                            hipLaunchKernelGGL((saf_ordered_dkv_wide<2051, 512, 64, 6, true, true, 3>),
                                               dim3((S + keys - 1) / keys, plan.groups),
                                               keys * 8,
                                               keys * (HC + 4) * 4,
                                               stream,
                                               pd,
                                               inverse,
                                               operands,
                                               guard,
                                               partials,
                                               activity,
                                               T,
                                               S,
                                               rows,
                                               padding);
                        } else if (compact_inverse) {
                            hipLaunchKernelGGL((saf_ordered_dkv_wide<2051, 512, 64, 6, true, true, 2>),
                                               dim3((S + keys - 1) / keys, plan.groups),
                                               keys * 8,
                                               keys * (HC + 4) * 4,
                                               stream,
                                               pd,
                                               inverse,
                                               operands,
                                               guard,
                                               partials,
                                               activity,
                                               T,
                                               S,
                                               rows,
                                               padding);
                        } else if (wave_local_qd)
                            launch_owner(std::true_type{}, std::true_type{});
                        else if (lengths && T >= 4096)
                            launch_owner(std::true_type{}, std::false_type{});
                        else
                            launch_owner(std::false_type{}, std::false_type{});
                    } else if constexpr (WIDTH == 2051 && ND == 32 && HC == 32) {
                        const auto launch_compact = [&](auto layout) {
                            hipLaunchKernelGGL(
                                (saf_ordered_dkv_wide<2051, 512, 32, 6, true, false, decltype(layout)::value>),
                                dim3((S + keys - 1) / keys, plan.groups),
                                keys * 8,
                                keys * 36 * 4,
                                stream,
                                pd,
                                inverse,
                                operands,
                                guard,
                                partials,
                                activity,
                                T,
                                S,
                                rows,
                                padding);
                        };
                        if (pair_queries)
                            launch_compact(std::integral_constant<int, 3>{});
                        else if (compact_inverse)
                            launch_compact(std::integral_constant<int, 2>{});
                        else
                            launch_owner(std::true_type{}, std::false_type{});
                    } else
                        launch_owner(std::false_type{}, std::false_type{});
                    check();
                };
                if (padding) run(std::integral_constant<int, 32>{});
                run(std::integral_constant<int, 64>{});
            };
            if constexpr (ND == 32) {
                if (K == 1024) launch_wide(std::integral_constant<int, 1024>{});
            }
            if (K == 1024) {
            } else if (K == 2048)
                launch_wide(std::integral_constant<int, 2048>{});
            else
                launch_wide(std::integral_constant<int, 2051>{});
        }
        check();
        if (wave_local_qd) {
            hipLaunchKernelGGL(saf_unpack_pd_on_fallback, dim3(128), 256, 0, stream, pd, lengths, guard, T, padding);
            check();
        }
        if (short_bitmap_owner) {
            hipLaunchKernelGGL((saf_clear_window_inverse_tiles<false>),
                               short_clear_grid,
                               128,
                               0,
                               stream,
                               inverse,
                               short_bitmap,
                               guard,
                               T,
                               S,
                               selection);
            check();
        }
        const auto launch_dkv = [&](auto ph_tag) {
            constexpr int PH     = decltype(ph_tag)::value;
            const unsigned tiles = (S + 31) / 32 * ((D + 191) / 192) * plan.groups;
            if constexpr (ND == 32 && (PH == 32 || PH == 64)) {
                const bool duplicate_chain =
                    wave_local_qd ||
                    (guard && !native_dkv && !selection &&
                     (portable_duplicate_chain || (H == 64 && V == 512 && K == 2048 && sparseAttnBwdOnGfx938())));
                if (duplicate_chain && (PH == 64 || padded_nope)) {
                    const unsigned workers = ((S + 63) / 64) * plan.groups;
                    const auto chain = K == 2048 ? saf_ordered_dkv_chain<2048, PH> : saf_ordered_dkv_chain<2051, PH>;
                    hipLaunchKernelGGL(chain,
                                       dim3(std::min(1024u, workers)),
                                       512,
                                       64 * (PH + 4) * 4,
                                       stream,
                                       operands,
                                       pd,
                                       inverse,
                                       next,
                                       partials,
                                       T,
                                       S,
                                       rows,
                                       plan.groups,
                                       guard,
                                       padding);
                    check();
                    hipLaunchKernelGGL((saf_deterministic_dkv_vector<512, 256, 2, 3, PH, false, false, true>),
                                       dim3(std::min(tiles, 256u)),
                                       256,
                                       32 * (PH + 4) * 4,
                                       stream,
                                       operands,
                                       pd,
                                       inverse,
                                       next,
                                       partials,
                                       T,
                                       PH,
                                       K,
                                       S,
                                       rows,
                                       plan.groups,
                                       guard,
                                       padding);
                    check();
                    return;
                }
            }
            if constexpr (ND == 32 && PH == 64) {
                if (wide_hashed_fallback) {
                    const unsigned owners = ((S + 31) / 32) * 2 * plan.groups;
                    hipLaunchKernelGGL((saf_csa2_dkv_wave<true>),
                                       dim3(std::min(owners, 2048u)),
                                       256,
                                       0,
                                       stream,
                                       operands,
                                       pd,
                                       inverse,
                                       next,
                                       partials,
                                       T,
                                       S,
                                       rows,
                                       plan.groups,
                                       guard,
                                       selection,
                                       reinterpret_cast<const unsigned*>(scratch + plan.bitmap));
                    check();
                    return;
                }
            }
            if (hashed_inverse) {
                hipLaunchKernelGGL((saf_deterministic_dkv_vector<ND * 16, 256, 2, 3, PH, true>),
                                   dim3(guard ? std::min(tiles, 256u) : tiles),
                                   256,
                                   32 * (PH + 4) * 4,
                                   stream,
                                   operands,
                                   pd,
                                   inverse,
                                   next,
                                   partials,
                                   T,
                                   padding ? PH : H,
                                   K,
                                   S,
                                   rows,
                                   plan.groups,
                                   guard,
                                   padding,
                                   selection);
            } else {
                hipLaunchKernelGGL((saf_deterministic_dkv_vector<ND * 16, 256, 2, 3, PH>),
                                   dim3(guard ? std::min(tiles, 256u) : tiles),
                                   256,
                                   32 * (PH + 4) * 4,
                                   stream,
                                   operands,
                                   pd,
                                   inverse,
                                   next,
                                   partials,
                                   T,
                                   padding ? PH : H,
                                   K,
                                   S,
                                   rows,
                                   plan.groups,
                                   guard,
                                   padding,
                                   selection);
            }
            check();
        };
        if (padding) launch_dkv(std::integral_constant<int, 32>{});
        switch (plan.heads) {
            case 16: launch_dkv(std::integral_constant<int, 16>{}); break;
            case 32: launch_dkv(std::integral_constant<int, 32>{}); break;
            case 64: launch_dkv(std::integral_constant<int, 64>{}); break;
            default: launch_dkv(std::integral_constant<int, 128>{}); break;
        }
    };
    if (D == 512)
        launch(std::integral_constant<int, 32>{});
    else
        launch(std::integral_constant<int, 36>{});
    if (guard) {
        const int keys = bitmap_ordered && K == 128 ? 128 : short_heads || K == 1024 ? 64 : 96;
        const dim3 reduction_grid((S + keys - 1) / keys, (keys * D + 1023) / 1024);
        if (wave_local_qd && activity && (reinterpret_cast<uintptr_t>(dkv) & 7u) == 0) {
            hipLaunchKernelGGL((saf_reduce_active_groups_native<512, 96, true>),
                               reduction_grid,
                               256,
                               0,
                               stream,
                               partials,
                               activity,
                               guard,
                               dkv,
                               S,
                               plan.groups,
                               padding);
        } else if (wave_local_qd) {
            hipLaunchKernelGGL((saf_ordered_reduce_wide<true>),
                               reduction_grid,
                               256,
                               0,
                               stream,
                               partials,
                               activity,
                               guard,
                               dkv,
                               S,
                               D,
                               plan.groups,
                               keys,
                               nullptr,
                               padding);
        } else if (fuse_c4_pack) {
            hipLaunchKernelGGL((saf_ordered_reduce_wide<false, true>),
                               reduction_grid,
                               256,
                               0,
                               stream,
                               partials,
                               activity,
                               guard,
                               dkv,
                               S,
                               D,
                               plan.groups,
                               keys);
        } else if (bitmap_ordered && K == 128 && D == 512 && activity && (reinterpret_cast<uintptr_t>(dkv) & 7u) == 0 &&
                   (ftrain::currentDevice().arch == "gfx936" || ftrain::currentDevice().arch == "gfx938")) {
            hipLaunchKernelGGL(saf_reduce_active_groups_short128,
                               reduction_grid,
                               256,
                               0,
                               stream,
                               partials,
                               activity,
                               guard,
                               dkv,
                               S,
                               plan.groups,
                               selection);
        } else if (short_heads && activity && !selection && (reinterpret_cast<uintptr_t>(dkv) & 7u) == 0 &&
                   sparseAttnBwdOnGfx938() &&
                   ((H != 8 && (K == 2048 || K == 2051)) ||
                    (H == 8 && ((D == 512 && K == 2051) || (D == 576 && K == 2048))))) {
            if (D == 512) {
                hipLaunchKernelGGL((saf_reduce_active_groups_native<512>),
                                   reduction_grid,
                                   256,
                                   0,
                                   stream,
                                   partials,
                                   activity,
                                   guard,
                                   dkv,
                                   S,
                                   plan.groups);
            } else {
                hipLaunchKernelGGL((saf_reduce_active_groups_native<576>),
                                   reduction_grid,
                                   256,
                                   0,
                                   stream,
                                   partials,
                                   activity,
                                   guard,
                                   dkv,
                                   S,
                                   plan.groups);
            }
        } else {
            hipLaunchKernelGGL((saf_ordered_reduce_wide<false>),
                               reduction_grid,
                               256,
                               0,
                               stream,
                               partials,
                               K == 1024 ? nullptr : activity,
                               guard,
                               dkv,
                               S,
                               D,
                               plan.groups,
                               keys,
                               selection);
        }
    } else {
        hipLaunchKernelGGL(
            saf_deterministic_reduce_dkv, dim3(256), 256, 0, stream, partials, dkv, size_t(S) * D, plan.groups);
    }
    check();
    if (!r1_sink_bitmap) {
        hipLaunchKernelGGL(saf_deterministic_reduce_sink,
                           dim3(T >= 512 ? H : (H + 255) / 256),
                           256,
                           0,
                           stream,
                           sink_rows,
                           dsink,
                           T,
                           H);
        check();
    }
}

}  // namespace dsa
}  // namespace ftrain

// H8/D512 ordinary backward stages ported from the DSA HIP operator.

namespace hip_dsa_h8_key {

constexpr int kKeys         = 32;
constexpr int kQueryGroup   = 256;
constexpr int kWaves        = 4;
constexpr int kThreads      = 64 * kWaves;
constexpr int kFeatures     = 512;
constexpr int kHeads        = 8;
constexpr int kRejectNative = 1 << 28;
#if defined(__gfx938__)
using Acc         = float __attribute__((ext_vector_type(4)));
using Fragment    = short __attribute__((ext_vector_type(4)));
using OperandPair = uint64_t __attribute__((ext_vector_type(2)));
using Resource    = int __attribute__((ext_vector_type(4)));

__device__ __forceinline__ Acc mma(uint64_t a, uint64_t b, Acc acc) {
    // Match the 4-by-4 feature layout consumed by the native dKV cast.
    return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(
        __builtin_bit_cast(Fragment, a), __builtin_bit_cast(Fragment, b), acc, false, false);
}

__device__ __forceinline__ uint64_t pack4(uint16_t a, uint16_t b, uint16_t c, uint16_t d) {
    return uint64_t(a) | (uint64_t(b) << 16) | (uint64_t(c) << 32) | (uint64_t(d) << 48);
}

__device__ __forceinline__ OperandPair probability_and_signal(uint4 pd) {
    return {pack4(pd.x, pd.y, pd.z, pd.w), pack4(pd.x >> 16, pd.y >> 16, pd.z >> 16, pd.w >> 16)};
}
#endif

static __global__ void pack_q_and_dout(const uint16_t* q, const uint16_t* dout, uint4* packed, const int* guard,
                                       size_t count) {
#if defined(__gfx938__)
    if (*guard & kRejectNative) return;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        const int feature = i % kFeatures;
        const auto offset = i / kFeatures * 4 * kFeatures + feature;
        const auto* qcol  = q + offset;
        const auto* dcol  = dout + offset;
        const uint64_t qp = pack4(qcol[0], qcol[kFeatures], qcol[2 * kFeatures], qcol[3 * kFeatures]);
        const uint64_t dp = pack4(dcol[0], dcol[kFeatures], dcol[2 * kFeatures], dcol[3 * kFeatures]);
        packed[i]         = make_uint4(qp, qp >> 32, dp, dp >> 32);
    }
#endif
}

static __global__ __launch_bounds__(kThreads) void grouped_dkv(const uint32_t* pd, const int* inverse, const int* guard,
                                                               const uint4* packed, float* dk, int T, int S, int K) {
#if defined(__gfx938__)
    if (*guard & kRejectNative) return;
    constexpr int feature_tiles = (kFeatures / 16) / kWaves;
    const int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    const int r = lane % 16, g = lane / 16;
    const int first_key    = blockIdx.x * kKeys;
    const int first_query  = blockIdx.y * kQueryGroup;
    const int last_query   = min(first_query + kQueryGroup, T);
    const int feature_base = wave * feature_tiles * 16;
    Acc acc[2][feature_tiles]{};
    bool used = false;

    // The 16-wide reduction combines eight heads from each of two queries.
    // Reduce up to 256 queries in registers before committing to FP32 dKV.
    for (int query = first_query; query < last_query; query += 2) {
        const int qrow         = query + g / 2;
        const int head_group   = g % 2;
        const int* row_inverse = inverse + size_t(qrow) * S;
        const int first = first_key + r, second = first + 16;
        const int positions[2] = {
            qrow < last_query && first < S ? row_inverse[first] : 0,
            qrow < last_query && second < S ? row_inverse[second] : 0,
        };
        const bool first_live  = __any(positions[0] != 0);
        const bool second_live = __any(positions[1] != 0);
        if (!first_live && !second_live) continue;
        used = true;

        const size_t qd_plane = (size_t(qrow) * (kHeads / 4) + head_group) * kFeatures;
        OperandPair qd[feature_tiles];
#    pragma unroll
        for (int f = 0; f < feature_tiles; ++f) {
            qd[f] = qrow < last_query ? __builtin_bit_cast(OperandPair, packed[qd_plane + feature_base + f * 16 + r])
                                      : OperandPair{};
        }
#    pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            if (!(kt == 0 ? first_live : second_live)) continue;
            const int position       = positions[kt];
            const OperandPair values = position ? probability_and_signal(*reinterpret_cast<const uint4*>(
                                                      pd + (size_t(qrow) * K + position - 1) * kHeads + head_group * 4))
                                                : OperandPair{};
#    pragma unroll
            for (int f = 0; f < feature_tiles; ++f) {
                acc[kt][f] = mma(values[1], qd[f][0], acc[kt][f]);
                acc[kt][f] = mma(values[0], qd[f][1], acc[kt][f]);
            }
        }
    }
    if (!used) return;

    const uint64_t address = reinterpret_cast<uint64_t>(dk);
    const Resource desc    = {
        int(address), int((address >> 32) | 0x40000000u), int(size_t(S) * kFeatures * sizeof(float)), 0x00020000};
#    pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
        const int key = first_key + kt * 16 + r;
        if (key >= S) continue;
#    pragma unroll
        for (int f = 0; f < feature_tiles; ++f) {
            const int col    = feature_base + f * 16 + g * 4;
            const int offset = (key * kFeatures + col) * sizeof(float);
            (void)__builtin_amdgcn_buffer_atomic_fadd_v4f32(acc[kt][f], desc, 0, offset, false);
        }
    }
#endif
}

}  // namespace hip_dsa_h8_key

namespace dsa_h8_stats {

#if defined(__gfx938__)

using Acc        = float __attribute__((ext_vector_type(4)));
using BF16       = short __attribute__((ext_vector_type(4)));
using Descriptor = int __attribute__((ext_vector_type(4)));

__device__ __forceinline__ Acc multiply(uint64_t a, uint64_t b, Acc accum) {
    return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(
        __builtin_bit_cast(BF16, a), __builtin_bit_cast(BF16, b), accum, false, false);
}

__device__ __forceinline__ float as_float(uint16_t bits) { return __uint_as_float(uint32_t(bits) << 16); }

__global__ __launch_bounds__(64) void count_sparse_keys(const int* indices, const int* lengths,
                                                        const int* inverse_guard, int* farthest, int* totals, int S,
                                                        int K) {
    if (*inverse_guard & (1 << 28)) return;
    const int t    = blockIdx.x;
    const int* row = indices + size_t(t) * K;
    const int end  = lengths ? max(0, min(K, lengths[t])) : K;
    int maximum = -1, valid = 0;
    for (int i = threadIdx.x; i < end; i += 64) {
        const int key = row[i];
        if (unsigned(key) < unsigned(S)) {
            maximum = max(maximum, key);
            ++valid;
        }
    }
    for (int i = 32; i; i /= 2) {
        maximum  = max(maximum, __shfl_xor(maximum, i));
        valid   += __shfl_xor(valid, i);
    }
    if (threadIdx.x == 0) {
        farthest[t] = maximum;
        atomicAdd(totals, maximum + 1);
        atomicAdd(totals + 1, valid);
    }
}

__global__ void prepare_pd(const int* inverse_guard, const int* totals, int* fallback, uint32_t* pd, size_t size) {
    // The reused K tile still performs MMAC on every covered column.
    // Leave very sparse and duplicate-index inputs on the sparse producer.
    const bool reject = (*inverse_guard & (1 << 28)) || totals[1] == 0 || totals[1] * 4 < totals[0];
    if (blockIdx.x == 0 && threadIdx.x == 0) *fallback = reject;
    if (reject) return;
    auto* packets = reinterpret_cast<uint4*>(pd);
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size / 4; i += size_t(gridDim.x) * blockDim.x)
        packets[i] = uint4{};
}

template<int D, int Waves, int Keys, int Padding, int H = 8>
__global__ __launch_bounds__(Waves * 64, 1) void bf16_grouped_stats(const uint16_t* q, const uint16_t* kv,
                                                                    const uint16_t* out, const uint16_t* dout,
                                                                    const float* lse, const float* sink,
                                                                    const int* inverse, const int* farthest,
                                                                    uint32_t* pd, float* dsink, const int* fallback,
                                                                    int T, int S, int K, float scale) {
    if (*fallback) return;
    constexpr int ValueDim = 512, Queries = Waves * (16 / H), Threads = Waves * 64;
    static_assert(D == 512 || D == 576);
    static_assert(H == 8 || H == 16);
    const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64, r = lane % 16, g = lane / 16;
    const int group          = blockIdx.x * Queries;
    const int query_in_group = wave * (16 / H) + r / H;
    const int t              = group + query_in_group;
    const int h              = r % H;
    const bool query_ok      = t < T;
    const size_t row         = size_t(t) * H + h;
    __shared__ __align__(16) uint16_t shared_k[Keys][D + Padding];
    __shared__ int slots[Queries][Keys];
    __shared__ int limit;
    if (tid == 0) {
        int maximum = -1;
        for (int j = group; j < min(T, group + Queries); ++j) maximum = max(maximum, farthest[j]);
        limit = min(S, maximum + 1);
    }
    float delta = 0, m = 0, inv = 0;
    uint64_t q_reg[D / 16], do_reg[ValueDim / 16];
#    pragma unroll
    for (int c = 0; c < ValueDim / 16; ++c) {
        const size_t offset  = row * ValueDim + c * 16 + g * 4;
        const uint64_t grad  = query_ok ? *reinterpret_cast<const uint64_t*>(dout + offset) : 0;
        const uint64_t value = query_ok ? *reinterpret_cast<const uint64_t*>(out + offset) : 0;
        do_reg[c]            = grad;
#    pragma unroll
        for (int j = 0; j < 4; ++j) delta = fmaf(as_float(value >> (16 * j)), as_float(grad >> (16 * j)), delta);
    }
    delta += __shfl_xor(delta, 16);
    delta += __shfl_xor(delta, 32);
    if (query_ok) {
        const float l = lse[row], z = sink[h];
        float p_sink;
        saf_backward_normalization(l, z, m, inv, p_sink);
        if (g == 0) atomicAdd(dsink + h, -delta * p_sink);
    }
#    pragma unroll
    for (int c = 0; c < D / 16; ++c)
        q_reg[c] = query_ok ? *reinterpret_cast<const uint64_t*>(q + row * D + c * 16 + g * 4) : 0;
    const auto addr = reinterpret_cast<uint64_t>(kv);
    const Descriptor desc{int(addr), int(addr >> 32), int(0x80000000u), 0x00020000};
    __syncthreads();
    for (int first = 0; first < limit; first += Keys) {
        bool has_pair = false;
        for (int k = tid; k < Queries * Keys; k += Threads) {
            const int qt               = group + k / Keys;
            const int key              = first + k % Keys;
            const int slot             = qt < T && key < S ? inverse[size_t(qt) * S + key] : 0;
            slots[k / Keys][k % Keys]  = slot;
            has_pair                  |= slot != 0;
        }
        if (!__syncthreads_or(has_pair)) continue;
#    pragma unroll
        for (int i = 0; i < Keys / Waves; ++i) {
            const int tile_row    = i * Waves + wave;
            const int key         = first + tile_row;
            const unsigned offset = key < S ? unsigned(key) * D * 2 + lane * 16 : 0x80000000u;
            __builtin_amdgcn_raw_buffer_load_lds(
                desc, (__attribute__((address_space(3))) int*)shared_k[tile_row], 16, offset, 0, 0, 0);
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        Acc logits[Keys / 16]{}, dp[Keys / 16]{};
#    pragma unroll
        for (int c = 0; c < D / 16; ++c) {
#    pragma unroll
            for (int i = 0; i < Keys / 16; ++i) {
                const uint64_t bits = *reinterpret_cast<const uint64_t*>(shared_k[i * 16 + r] + c * 16 + g * 4);
                logits[i]           = multiply(q_reg[c], bits, logits[i]);
                if (c < ValueDim / 16) dp[i] = multiply(do_reg[c], bits, dp[i]);
            }
        }
        if (query_ok) {
#    pragma unroll
            for (int i = 0; i < Keys / 16; ++i) {
#    pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int slot = slots[query_in_group][i * 16 + g + j * 4];
                    if (slot) {
                        const float e = fmaf(logits[i][j], scale, -m);
                        const float p = (e > -80.f && e < 80.f ? __builtin_amdgcn_exp2f(e * 0x1.715476p+0f)
                                                               : hip_dsa_numeric::softmax_exp(e)) *
                                        inv;
                        const uint32_t result = hip_dsa_numeric::bf16_pair(p, p * (dp[i][j] - delta) * scale);
                        __builtin_nontemporal_store(result, pd + (size_t(t) * K + slot - 1) * H + h);
                    }
                }
            }
        }
        __syncthreads();
    }
}

#else
__global__ void count_sparse_keys(const int*, const int*, const int*, int*, int*, int, int) {}
__global__ void prepare_pd(const int*, const int*, int*, uint32_t*, size_t) {}
template<int D, int Waves, int Keys, int Padding, int H = 8>
__global__ void bf16_grouped_stats(const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*, const float*,
                                   const float*, const int*, const int*, uint32_t*, float*, const int*, int, int, int,
                                   float) {}
#endif

}  // namespace dsa_h8_stats

namespace hip_dsa_pool_dq {

constexpr int kTopK            = 2048;
constexpr int kTopKWithTail    = 2051;
constexpr int kThreads         = 256;
constexpr int kColumnsPerWave  = 128;
constexpr int kColumnsPerBlock = kColumnsPerWave * (kThreads / 64);

template<int D, bool CheckFallback = false>
__global__ void pack_keys(const uint16_t* keys, uint64_t* packed, int key_count, const int* fallback = nullptr) {
#if defined(__gfx938__)
    if constexpr (CheckFallback) {
        if (*fallback) return;
    }
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= ((key_count + 3) / 4) * D) return;

    const int row    = (index / D) * 4;
    const int packet = index % D;
    // Each aligned 16-byte load feeds two adjacent 16-column MMACs.
    const int col  = packet / 32 * 32 + (packet % 32) / 2 + (packet % 2) * 16;
    uint64_t value = 0;
#    pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (row + i < key_count) value |= uint64_t(keys[size_t(row + i) * D + col]) << (16 * i);
    }
    packed[index] = value;
#endif
}

static __global__ void classify_rows_with_tail(const int* indices, const int* lengths, int* bounds, int key_count) {
#if defined(__gfx938__)
    constexpr int groups  = (kTopKWithTail + 3) / 4;
    constexpr int no_tail = groups * 4;
    const int query       = blockIdx.x;
    const int lane        = threadIdx.x;
    const int limit       = lengths ? min(kTopKWithTail, max(0, lengths[query])) : kTopKWithTail;
    const auto* row       = indices + size_t(query) * kTopKWithTail;
    int last              = -1;
    int tail              = no_tail;
    bool pool_groups      = true;
    for (int group = lane; group < groups; group += 64) {
        const int slot = group * 4;
        if (slot >= limit) continue;
        // A 2051-wide row has no common 16-byte alignment. The final packet
        // can have three slots even with the full logical length.
        const int a    = row[slot];
        const int b    = slot + 1 < limit ? row[slot + 1] : -1;
        const int c    = slot + 2 < limit ? row[slot + 2] : -1;
        const int d    = slot + 3 < limit ? row[slot + 3] : -1;
        const int mask = (unsigned(a) < unsigned(key_count)) | ((unsigned(b) < unsigned(key_count)) << 1) |
                         ((unsigned(c) < unsigned(key_count)) << 2) | ((unsigned(d) < unsigned(key_count)) << 3);
        if (!mask) continue;
        last               = group;
        const bool prefix  = (mask & (mask + 1)) == 0;
        pool_groups       &= prefix && unsigned(a) < unsigned(key_count) && !(a & 3) && (!(mask & 2) || b == a + 1) &&
                       (!(mask & 4) || c == a + 2) && (!(mask & 8) || d == a + 3);
        if (mask != 15) tail = min(tail, group * 4 + __popc(mask));
    }
    for (int step = 32; step > 0; step /= 2) {
        last = max(last, __shfl_xor(last, step));
        tail = min(tail, __shfl_xor(tail, step));
    }
    const bool eligible = __all(pool_groups) && (tail == no_tail || tail / 4 == last);
    // Keep the first partial group only if it is also the last live group.
    // A valid descriptor stores the group count and the last prefix length.
    if (lane == 0) bounds[query] = eligible ? (last + 1) * 4 + (tail % 4) : -1;
#endif
}

static __global__ void select_tail_fallback(int* bounds, int queries) {
#if defined(__gfx938__)
    bool rejected = false;
    for (int query = threadIdx.x; query < queries; query += blockDim.x) rejected |= bounds[query] < 0;
    const int fallback = __syncthreads_or(rejected);
    if (threadIdx.x == 0) bounds[queries] = fallback;
#endif
}

template<int H, int D, int TopK, int WaveColumns, int BlockColumns, bool RejectWholeBatch = false>
__device__ __forceinline__ void grouped_dq_impl(const uint64_t* packed, const int* indices, const int* bounds,
                                                const uint32_t* pd, uint16_t* dq, int key_count) {
#if defined(__gfx938__)
    using Fragment          = short __attribute__((ext_vector_type(4)));
    using Acc               = float __attribute__((ext_vector_type(4)));
    using Packet            = unsigned __attribute__((ext_vector_type(4)));
    constexpr int fragments = WaveColumns / 16;
    const int query         = blockIdx.x;
    const int lane          = threadIdx.x % 64;
    const int wave          = threadIdx.x / 64;
    const int head          = lane % 16;
    const int subgroup      = lane / 16;
    const int col           = blockIdx.y * BlockColumns + wave * WaveColumns;
    if (__builtin_amdgcn_readfirstlane(col) >= D) return;
    constexpr bool with_tail = TopK == kTopKWithTail;
    if constexpr (with_tail || RejectWholeBatch) {
        if (bounds[gridDim.x]) return;
    }
    const int bound = bounds[query];
    if (bound < 0) return;
    const int count      = with_tail ? bound / 4 : bound;
    const int tail       = with_tail ? bound % 4 : 0;
    const auto* row      = indices + size_t(query) * TopK;
    const auto* query_pd = pd + size_t(query) * TopK * H;
    Acc result[fragments]{};
    const auto accumulate_tile = [&](int first, auto allow_tail) {
        constexpr bool final_tile = decltype(allow_tail)::value;
        const int group           = first + subgroup;
        const bool exists         = (!with_tail || final_tile) ? group < count : true;
        const bool partial        = final_tile && tail && group == count - 1;
        const int key             = !with_tail || exists ? row[group * 4] : -1;
        const int physical        = exists && unsigned(key) < unsigned(key_count) ? key / 4 : -1;
        // Missing dS and K lanes both need zero bits. A neighboring K can be
        // nonfinite even when this query never selected it.
        const uint64_t keep = partial ? (uint64_t(1) << (tail * 16)) - 1 : ~uint64_t(0);
        uint64_t signal     = 0;
        if (head < H && physical >= 0) {
            const auto* values = query_pd + group * 4 * H + head;
            if (partial) {
#    pragma unroll
                for (int i = 0; i < 3; ++i) {
                    if (i < tail) signal |= uint64_t(values[i * H] >> 16) << (i * 16);
                }
            } else {
                // Extract the high BF16 word from each packed P/dS value.
                const auto lo = __builtin_amdgcn_perm(values[H], values[0], 0x07060302);
                const auto hi = __builtin_amdgcn_perm(values[3 * H], values[2 * H], 0x07060302);
                signal        = uint64_t(lo) | (uint64_t(hi) << 32);
            }
        }
        const auto a = __builtin_bit_cast(Fragment, signal);
#    pragma unroll
        for (int f = 0; f < fragments; f += 2) {
            const int feature = col + f * 16;
            Packet packet{};
            if (physical >= 0 && feature < D) {
                packet = *reinterpret_cast<const Packet*>(packed + size_t(physical) * D + feature + head * 2);
            }
            const uint64_t lo = (uint64_t(packet[0]) | (uint64_t(packet[1]) << 32)) & keep;
            const uint64_t hi = (uint64_t(packet[2]) | (uint64_t(packet[3]) << 32)) & keep;
            result[f]         = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(
                a, __builtin_bit_cast(Fragment, lo), result[f], false, false);
            result[f + 1] = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(
                a, __builtin_bit_cast(Fragment, hi), result[f + 1], false, false);
        }
    };
    const int full_tiles = with_tail ? (count - (tail != 0)) / 4 * 4 : count;
#    pragma unroll 1
    for (int first = 0; first < full_tiles; first += 4) accumulate_tile(first, std::false_type{});
    if constexpr (with_tail) {
        if (full_tiles < count) accumulate_tile(full_tiles, std::true_type{});
    }
    if (head >= H) return;
    auto* output = dq + (size_t(query) * H + head) * D;
#    pragma unroll
    for (int f = 0; f < fragments; ++f) {
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int feature = col + f * 16 + subgroup + i * 4;
            if (feature < D) {
                const float value = result[f][i];
                output[feature]   = isnan(value) ? 0x7fc0 : hip_dsa_numeric::bf16_rne(value);
            }
        }
    }
#endif
}

template<int H, int D, int TopK>
__global__ __launch_bounds__(kThreads, 1) void grouped_dq(const uint64_t* packed, const int* indices, const int* bounds,
                                                          const uint32_t* pd, uint16_t* dq, int key_count) {
#if defined(__gfx938__)
    grouped_dq_impl<H, D, TopK, kColumnsPerWave, kColumnsPerBlock>(packed, indices, bounds, pd, dq, key_count);
#endif
}

}  // namespace hip_dsa_pool_dq

namespace ftrain {
namespace dsa {

template<bool LowMemory>
bool launchBf16SparseAttnBwdGlmFlashH8(hipStream_t stream, const void* q, const void* kv, const void* out,
                                       const void* dout, const float* lse, const float* sink, const int* indices,
                                       const int* lengths, void* dq, float* dkv_float, float* dsink, void* dkv,
                                       int* counters, void* workspace, int T, int, int, int, int S, int, float scale) {
    constexpr int Heads = 8, D = 512, K = 2051;
    const int capacity  = LowMemory ? (T + 1) / 2 : T;
    auto* pd            = static_cast<uint32_t*>(workspace);
    auto* inverse       = reinterpret_cast<int*>(pd + size_t(capacity) * K * Heads);
    auto* packed        = reinterpret_cast<uint4*>(inverse + ((size_t(capacity) * S + 3) & ~size_t{3}));
    const auto* kb      = static_cast<const bf16*>(kv);
    auto* dkv_b         = static_cast<bf16*>(dkv);
    auto* inverse_guard = counters + 1;
    auto* fallback      = counters + 3;
    bf16SparseAttnBwdZeroWorkspace(stream, dkv_float, size_t(S) * D * sizeof(float));
    for (int begin = 0; begin < T; begin += capacity) {
        const int rows    = std::min(capacity, T - begin);
        const auto offset = size_t(begin) * Heads * D;
        const auto* qb    = static_cast<const bf16*>(q) + offset;
        const auto* ob    = static_cast<const bf16*>(out) + offset;
        const auto* db    = static_cast<const bf16*>(dout) + offset;
        auto* dqb         = static_cast<bf16*>(dq) + offset;
        const auto* lb    = lse + size_t(begin) * Heads;
        const auto* ib    = indices + size_t(begin) * K;
        const auto* lens  = lengths + begin;
        bf16SparseAttnBwdZeroWorkspace(stream, inverse_guard, sizeof(int));
        bf16SparseAttnBwdZeroWorkspace(stream, inverse, size_t(rows) * S * sizeof(int));
        hipLaunchKernelGGL(
            saf_glm_flash_inverse, dim3(rows), 256, 0, stream, ib, lens, inverse, inverse_guard, S, scale);
        hipLaunchKernelGGL(saf_tp_finite, dim3(128), 256, 0, stream, kb, S * D, inverse_guard);
        hipLaunchKernelGGL(saf_tp_finite, dim3(128), 256, 0, stream, qb, rows * Heads * D, inverse_guard);
        hipLaunchKernelGGL(saf_tp_finite, dim3(128), 256, 0, stream, db, rows * Heads * D, inverse_guard);

        // The stats probe and both later packing stages reuse this region in stream order.
        const auto addresses = reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(kv) |
                               reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(dout);
        if ((addresses & 15u) == 0) {
            auto* farthest = reinterpret_cast<int*>(packed);
            auto* totals   = farthest + rows;
            bf16SparseAttnBwdZeroWorkspace(stream, totals, 2 * sizeof(int));
            hipLaunchKernelGGL(dsa_h8_stats::count_sparse_keys,
                               dim3(rows),
                               64,
                               0,
                               stream,
                               ib,
                               lens,
                               inverse_guard,
                               farthest,
                               totals,
                               S,
                               K);
            hipLaunchKernelGGL(dsa_h8_stats::prepare_pd,
                               dim3(256),
                               256,
                               0,
                               stream,
                               inverse_guard,
                               totals,
                               fallback,
                               pd,
                               size_t(rows) * K * Heads);
            hipLaunchKernelGGL((dsa_h8_stats::bf16_grouped_stats<D, 8, 16, 4, Heads>),
                               dim3((rows + 15) / 16),
                               512,
                               0,
                               stream,
                               qb,
                               kb,
                               ob,
                               db,
                               lb,
                               sink,
                               inverse,
                               farthest,
                               pd,
                               dsink,
                               fallback,
                               rows,
                               S,
                               K,
                               scale);
            hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel<32,
                                                              8,
                                                              K,
                                                              1,
                                                              5,
                                                              false,
                                                              4,
                                                              false,
                                                              false,
                                                              Heads,
                                                              false,
                                                              5,
                                                              false,
                                                              false,
                                                              false,
                                                              false,
                                                              false>),
                               dim3(rows),
                               256,
                               16 * (D + 24) * sizeof(bf16),
                               stream,
                               qb,
                               kb,
                               ob,
                               db,
                               lb,
                               sink,
                               ib,
                               lens,
                               dkv_float,
                               dsink,
                               pd,
                               dqb,
                               dkv_b,
                               counters,
                               rows,
                               Heads,
                               D,
                               S,
                               K,
                               scale,
                               fallback);
        } else {
            bf16SparseAttnBwdZeroWorkspace(stream, fallback, sizeof(int));
            hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel<32,
                                                              8,
                                                              K,
                                                              1,
                                                              5,
                                                              false,
                                                              4,
                                                              false,
                                                              false,
                                                              Heads,
                                                              false,
                                                              6,
                                                              false,
                                                              false,
                                                              false,
                                                              false,
                                                              false>),
                               dim3(rows),
                               256,
                               16 * (D + 24) * sizeof(bf16),
                               stream,
                               qb,
                               kb,
                               ob,
                               db,
                               lb,
                               sink,
                               ib,
                               lens,
                               dkv_float,
                               dsink,
                               pd,
                               dqb,
                               dkv_b,
                               counters,
                               rows,
                               Heads,
                               D,
                               S,
                               K,
                               scale,
                               fallback);
        }

        constexpr int KeyTile      = hip_dsa_h8_key::kKeys;
        constexpr int QueryGroup   = hip_dsa_h8_key::kQueryGroup;
        constexpr int GroupThreads = hip_dsa_h8_key::kThreads;
        // Pack four heads together for the two-query dKV reduction.
        hipLaunchKernelGGL(hip_dsa_h8_key::pack_q_and_dout,
                           dim3(1024),
                           GroupThreads,
                           0,
                           stream,
                           qb,
                           db,
                           packed,
                           inverse_guard,
                           size_t(rows) * (Heads / 4) * D);
        hipLaunchKernelGGL(hip_dsa_h8_key::grouped_dkv,
                           dim3((S + KeyTile - 1) / KeyTile, (rows + QueryGroup - 1) / QueryGroup),
                           GroupThreads,
                           0,
                           stream,
                           pd,
                           inverse,
                           inverse_guard,
                           packed,
                           dkv_float,
                           rows,
                           S,
                           K);
        hipLaunchKernelGGL((sparse_dkv_cached_kernel<16, 8, D, true, true, false, true, 0, false, true>),
                           dim3(rows),
                           256,
                           (64 * saf_dkv_ldm<16, D> + K * sizeof(int)),
                           stream,
                           qb,
                           db,
                           pd,
                           ib,
                           lens,
                           dkv_float,
                           dkv_b,
                           counters,
                           rows,
                           Heads,
                           K,
                           S,
                           inverse_guard,
                           D);

        // After dKV, reinterpret the same backing as Pool4 K and its row descriptors.
        auto* packed_keys         = reinterpret_cast<uint64_t*>(packed);
        const auto key_packets    = size_t((S + 3) / 4) * D;
        auto* bounds              = reinterpret_cast<int*>(packed_keys + key_packets);
        constexpr int PoolThreads = hip_dsa_pool_dq::kThreads;
        hipLaunchKernelGGL(hip_dsa_pool_dq::classify_rows_with_tail, dim3(rows), 64, 0, stream, ib, lens, bounds, S);
        hipLaunchKernelGGL(hip_dsa_pool_dq::select_tail_fallback, dim3(1), PoolThreads, 0, stream, bounds, rows);
        hipLaunchKernelGGL((hip_dsa_pool_dq::pack_keys<D, true>),
                           dim3((key_packets + PoolThreads - 1) / PoolThreads),
                           PoolThreads,
                           0,
                           stream,
                           kb,
                           packed_keys,
                           S,
                           bounds + rows);
        hipLaunchKernelGGL((hip_dsa_pool_dq::grouped_dq<Heads, D, K>),
                           dim3(rows),
                           PoolThreads,
                           0,
                           stream,
                           packed_keys,
                           ib,
                           bounds,
                           pd,
                           dqb,
                           S);
        hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel<32, 16, K, 4, 5, true, 4, true, true, Heads, false, 5>),
                           dim3(rows, 1, 2),
                           256,
                           8448,
                           stream,
                           qb,
                           kb,
                           ob,
                           db,
                           lb,
                           sink,
                           ib,
                           lens,
                           dkv_float,
                           dsink,
                           pd,
                           dqb,
                           dkv_b,
                           counters,
                           rows,
                           Heads,
                           D,
                           S,
                           K,
                           scale,
                           bounds + rows);
    }
    hipLaunchKernelGGL(sparse_dkv_cast_no_gridwait_kernel, dim3(128), 256, 0, stream, dkv_float, dkv_b, S, D);
    const auto status = hipGetLastError();
    if (status != hipSuccess)
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "GLM Flash H8 backward launch: %s", hipGetErrorString(status));
    return true;
}

template bool launchBf16SparseAttnBwdGlmFlashH8<false>(hipStream_t, const void*, const void*, const void*, const void*,
                                                       const float*, const float*, const int*, const int*, void*,
                                                       float*, float*, void*, int*, void*, int, int, int, int, int, int,
                                                       float);
template bool launchBf16SparseAttnBwdGlmFlashH8<true>(hipStream_t, const void*, const void*, const void*, const void*,
                                                      const float*, const float*, const int*, const int*, void*, float*,
                                                      float*, void*, int*, void*, int, int, int, int, int, int, float);

bool launchBf16SparseAttnBwdCsaLowMemory(hipStream_t stream, const void* q, const void* kv, const void* out,
                                         const void* dout, const float* lse, const float* sink, const int* indices,
                                         const int* lengths, void* dq, float* dkv_float, float* dsink, void* dkv,
                                         int* counters, void* packed, int T, int, int, int, int S, int, float scale) {
    constexpr int H = 64, D = 512, K = 640;
    constexpr std::size_t stats_lds = 16 * (D + 24) * sizeof(bf16) + K * sizeof(int);
    constexpr std::size_t dkv_lds   = 64 * saf_dkv_ldm<H, D> + K * sizeof(int);
    constexpr std::size_t dq_lds    = 8448;
    const auto check                = [] {
        const hipError_t status = hipGetLastError();
        if (status != hipSuccess)
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "low-memory CSA backward launch: %s", hipGetErrorString(status));
    };
    const auto* kb       = static_cast<const bf16*>(kv);
    auto* dkv_b          = static_cast<bf16*>(dkv);
    auto* stats          = static_cast<std::uint32_t*>(packed);
    const int batch_rows = (T + 1) / 2;

    // The accumulation buffer is shared across the two batches. Each batch
    // finishes reading P/dS on this stream before the next producer reuses it.
    bf16SparseAttnBwdZeroWorkspace(stream, dkv_float, std::size_t(S) * D * sizeof(float));
    for (int begin = 0; begin < T; begin += batch_rows) {
        const int rows                 = std::min(batch_rows, T - begin);
        const std::size_t query_offset = std::size_t(begin) * H * D;
        const auto* qb                 = static_cast<const bf16*>(q) + query_offset;
        const auto* ob                 = static_cast<const bf16*>(out) + query_offset;
        const auto* db                 = static_cast<const bf16*>(dout) + query_offset;
        auto* dqb                      = static_cast<bf16*>(dq) + query_offset;
        const auto* lb                 = lse + std::size_t(begin) * H;
        const auto* ib                 = indices + std::size_t(begin) * K;
        const auto* lens               = lengths ? lengths + begin : nullptr;
        hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel<32, 8, K, 1, 5, false, 4, false, false, H>),
                           dim3(rows),
                           256,
                           stats_lds,
                           stream,
                           qb,
                           kb,
                           ob,
                           db,
                           lb,
                           sink,
                           ib,
                           lens,
                           dkv_float,
                           dsink,
                           stats,
                           dqb,
                           dkv_b,
                           counters,
                           rows,
                           H,
                           D,
                           S,
                           K,
                           scale);
        check();
        hipLaunchKernelGGL((sparse_dkv_cached_kernel<H, 4, D, true, true, false, false, 0, false, true>),
                           dim3(rows, 2),
                           256,
                           dkv_lds,
                           stream,
                           qb,
                           db,
                           stats,
                           ib,
                           lens,
                           dkv_float,
                           dkv_b,
                           counters,
                           rows,
                           H,
                           K,
                           S);
        check();
        hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel<32, 16, K, 4, 5, true, 4, true, true>),
                           dim3(rows, 1, 2),
                           256,
                           dq_lds,
                           stream,
                           qb,
                           kb,
                           ob,
                           db,
                           lb,
                           sink,
                           ib,
                           lens,
                           dkv_float,
                           dsink,
                           stats,
                           dqb,
                           dkv_b,
                           counters,
                           rows,
                           H,
                           D,
                           S,
                           K,
                           scale);
        check();
    }
    // dKV stays FP32 until both query batches finish their atomic updates.
    hipLaunchKernelGGL(sparse_dkv_cast_no_gridwait_kernel, dim3(128), 256, 0, stream, dkv_float, dkv_b, S, D);
    check();
    return true;
}

template<bool LowMemory, bool Gfx938>
bool launchBf16SparseAttnBwdGlmFlash(hipStream_t stream, const void* q, const void* kv, const void* out,
                                     const void* dout, const float* lse, const float* sink, const int* indices,
                                     const int* lengths, void* dq, float* dkv_float, float* dsink, void* dkv,
                                     int* counters, void* packed, int T, int H, int, int, int S, int, float scale) {
    constexpr int D = 512, TopK = 2051, Keys = 64, QueryGroup = 32;
    const auto* kb     = static_cast<const bf16*>(kv);
    auto* dkv_b        = static_cast<bf16*>(dkv);
    auto* pd           = static_cast<uint32_t*>(packed);
    auto* guard        = counters + 1;
    const int capacity = LowMemory ? (T + 1) / 2 : T;
    auto* inverse      = reinterpret_cast<int*>(pd + size_t(capacity) * H * TopK);
    auto* qd           = reinterpret_cast<uint4*>(inverse + ((size_t(capacity) * S + 3) & ~size_t{3}));
    bf16SparseAttnBwdZeroWorkspace(stream, dkv_float, size_t(S) * D * sizeof(float));
    const auto run = [&](auto heads) {
        constexpr int Heads       = decltype(heads)::value;
        constexpr int PackedHeads = Heads < 16 ? 16 : Heads;
        for (int begin = 0; begin < T; begin += capacity) {
            const int rows    = std::min(capacity, T - begin);
            const auto offset = size_t(begin) * Heads * D;
            const auto* qb    = static_cast<const bf16*>(q) + offset;
            const auto* ob    = static_cast<const bf16*>(out) + offset;
            const auto* db    = static_cast<const bf16*>(dout) + offset;
            const auto* lb    = lse + size_t(begin) * Heads;
            auto* dq_b        = static_cast<bf16*>(dq) + offset;
            const auto* ib    = indices + size_t(begin) * TopK;
            const auto* lens  = lengths + begin;
            bf16SparseAttnBwdZeroWorkspace(stream, guard, sizeof(int));
            bf16SparseAttnBwdZeroWorkspace(stream, inverse, size_t(rows) * S * sizeof(int));
            hipLaunchKernelGGL(saf_glm_flash_inverse, dim3(rows), 256, 0, stream, ib, lens, inverse, guard, S, scale);
            hipLaunchKernelGGL(saf_tp_finite, dim3(128), 256, 0, stream, kb, S * D, guard);
            hipLaunchKernelGGL((saf_deterministic_pack_qd<true, 1 << 28>),
                               dim3(rows),
                               256,
                               0,
                               stream,
                               qb,
                               db,
                               qd,
                               Heads,
                               D,
                               D,
                               PackedHeads,
                               guard);
            // Stage K through wave registers with an explicit wait before LDS stores.
            // Direct K-to-LDS loads can corrupt P/dS under concurrent backwards.
            constexpr int StatsGuard = Gfx938 ? 0 : 6;
            hipLaunchKernelGGL(
                (sparse_attn_bwd_fused2_kernel<32, 8, TopK, 1, 5, false, 4, false, false, Heads, false, StatsGuard>),
                dim3(rows),
                256,
                16 * (D + 24) * sizeof(bf16),
                stream,
                qb,
                kb,
                ob,
                db,
                lb,
                sink,
                ib,
                lens,
                dkv_float,
                dsink,
                pd,
                dq_b,
                dkv_b,
                counters,
                rows,
                Heads,
                D,
                S,
                TopK,
                scale,
                StatsGuard == 0 ? nullptr : counters + 3);
            hipLaunchKernelGGL((saf_ordered_dkv_wide<TopK, D, PackedHeads, Keys / 16, false, false, 0, Heads, true>),
                               dim3((S + Keys - 1) / Keys, (rows + QueryGroup - 1) / QueryGroup),
                               Keys * 8,
                               Keys * (PackedHeads + 4) * sizeof(uint32_t),
                               stream,
                               pd,
                               inverse,
                               qd,
                               guard,
                               dkv_float,
                               nullptr,
                               rows,
                               S,
                               QueryGroup);
            // Duplicates and nonfinite operands bypass the inverse owner.
            hipLaunchKernelGGL((sparse_dkv_cached_kernel<PackedHeads, 8, D, true, true, false, true, 0, false, true>),
                               dim3(rows),
                               256,
                               (64 * saf_dkv_ldm<PackedHeads, D> + TopK * sizeof(int)),
                               stream,
                               qb,
                               db,
                               pd,
                               ib,
                               lens,
                               dkv_float,
                               dkv_b,
                               counters,
                               rows,
                               Heads,
                               TopK,
                               S,
                               guard,
                               D);
            hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel<32, 16, TopK, 4, 5, true, 4, true, true, Heads>),
                               dim3(rows, 1, 2),
                               256,
                               8448,
                               stream,
                               qb,
                               kb,
                               ob,
                               db,
                               lb,
                               sink,
                               ib,
                               lens,
                               dkv_float,
                               dsink,
                               pd,
                               dq_b,
                               dkv_b,
                               counters,
                               rows,
                               Heads,
                               D,
                               S,
                               TopK,
                               scale);
        }
    };
    if (H == 16)
        run(std::integral_constant<int, 16>{});
    else if (H == 32)
        run(std::integral_constant<int, 32>{});
    else if constexpr (!Gfx938)
        run(std::integral_constant<int, 8>{});
    hipLaunchKernelGGL(sparse_dkv_cast_no_gridwait_kernel, dim3(128), 256, 0, stream, dkv_float, dkv_b, S, D);
    const auto status = hipGetLastError();
    if (status != hipSuccess)
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "GLM Flash backward launch: %s", hipGetErrorString(status));
    return true;
}

template bool launchBf16SparseAttnBwdGlmFlash<false>(hipStream_t, const void*, const void*, const void*, const void*,
                                                     const float*, const float*, const int*, const int*, void*, float*,
                                                     float*, void*, int*, void*, int, int, int, int, int, int, float);
template bool launchBf16SparseAttnBwdGlmFlash<true>(hipStream_t, const void*, const void*, const void*, const void*,
                                                    const float*, const float*, const int*, const int*, void*, float*,
                                                    float*, void*, int*, void*, int, int, int, int, int, int, float);
template bool launchBf16SparseAttnBwdGlmFlash<true, true>(hipStream_t, const void*, const void*, const void*,
                                                          const void*, const float*, const float*, const int*,
                                                          const int*, void*, float*, float*, void*, int*, void*, int,
                                                          int, int, int, int, int, float);

template<class Implementation, int ND, int HEADS, int TOPK, bool COMPACT, bool RAW, bool RAW_K>
bool launchBf16SparseAttnBwd(hipStream_t stream, const void* q, const void* kv, const void* out, const void* dout,
                             const float* lse, const float* sink, const int* indices, const int* lengths, void* dq,
                             float* dkv_float, float* dsink, void* dkv, int* counters, void* packed, int T, int H,
                             int D, int V, int S, int K, float scale) {
    if constexpr (Implementation::kCompactValues && ND == 36 &&
                  (!Implementation::kPadded || Implementation::kCachedLowMemory)) {
        const bool glm_tp = bf16SparseAttnBwdUseGlmTp(T, H, D, V, S, K, lengths != nullptr);
        if constexpr (Implementation::kCachedLowMemory) {
            if (glm_tp && !std::isfinite(scale)) {
                return launch_sparse_attn_bwd_fused<36, 0, true>(stream,
                                                                 q,
                                                                 kv,
                                                                 out,
                                                                 dout,
                                                                 lse,
                                                                 sink,
                                                                 indices,
                                                                 lengths,
                                                                 dq,
                                                                 dkv_float,
                                                                 dsink,
                                                                 dkv,
                                                                 counters,
                                                                 T,
                                                                 H,
                                                                 D,
                                                                 V,
                                                                 S,
                                                                 K,
                                                                 scale);
            }
        }
        if (glm_tp && std::isfinite(scale)) {
            auto* dkv_b               = static_cast<bf16*>(dkv);
            const auto* kb            = static_cast<const bf16*>(kv);
            auto* pd                  = static_cast<uint32_t*>(packed);
            constexpr bool low_memory = Implementation::kCachedLowMemory;
            const int batch_capacity  = low_memory ? (T + 1) / 2 : T;
            // Reuse P/dS, inverse and packed operands on the same stream.
            // The FP32 key accumulator and sink gradients span both batches.
            bf16SparseAttnBwdZeroWorkspace(stream, dkv_float, size_t(S) * D * sizeof(float));
            const auto check_finite = [&](const bf16* values, int count) {
                if (((reinterpret_cast<uintptr_t>(values) | count) & 15u) == 0) {
                    hipLaunchKernelGGL(saf_tp_finite_vector,
                                       dim3(512),
                                       256,
                                       0,
                                       stream,
                                       reinterpret_cast<const uint4*>(values),
                                       count / 8,
                                       counters + 1);
                } else {
                    hipLaunchKernelGGL(saf_tp_finite, dim3(128), 256, 0, stream, values, count, counters + 1);
                }
            };
            const auto run = [&](auto heads, int begin, int rows) {
                constexpr int Heads    = decltype(heads)::value;
                constexpr int HC       = Heads < 16 ? 16 : Heads;
                const auto* qb         = static_cast<const bf16*>(q) + size_t(begin) * Heads * D;
                const auto* ob         = static_cast<const bf16*>(out) + size_t(begin) * Heads * V;
                const auto* db         = static_cast<const bf16*>(dout) + size_t(begin) * Heads * V;
                auto* dq_b             = static_cast<bf16*>(dq) + size_t(begin) * Heads * D;
                const auto* lb         = lse + size_t(begin) * Heads;
                const auto* ib         = indices + size_t(begin) * K;
                const auto* lens       = lengths + begin;
                auto* inverse          = reinterpret_cast<int*>(pd + size_t(rows) * Heads * K);
                auto* qd               = reinterpret_cast<uint4*>(inverse + size_t(rows) * S);
                const bf16* q_stats    = qb;
                const bf16* kv_stats   = kb;
                const bf16* out_stats  = ob;
                const bf16* dout_stats = db;
                const float* lse_stats = lb;
                if constexpr (low_memory) {
                    auto* cursor =
                        reinterpret_cast<unsigned char*>(pd + size_t(batch_capacity) * (Heads * K + S + HC * D));
                    const size_t queries = size_t(rows) * Heads;
                    const auto snapshot  = [&](const void* input, size_t bytes) {
                        auto* destination  = cursor;
                        cursor            += bytes;
                        const auto status  = hipMemcpyAsync(destination, input, bytes, hipMemcpyDeviceToDevice, stream);
                        if (status != hipSuccess) {
                            FTRAIN_THROW(
                                FTRAIN_STATUS_INTERNAL_ERROR, "GLM TP operand snapshot: %s", hipGetErrorString(status));
                        }
                        return destination;
                    };
                    q_stats    = reinterpret_cast<const bf16*>(snapshot(qb, queries * D * sizeof(bf16)));
                    kv_stats   = reinterpret_cast<const bf16*>(snapshot(kb, size_t(S) * D * sizeof(bf16)));
                    out_stats  = reinterpret_cast<const bf16*>(snapshot(ob, queries * V * sizeof(bf16)));
                    dout_stats = reinterpret_cast<const bf16*>(snapshot(db, queries * V * sizeof(bf16)));
                    lse_stats  = reinterpret_cast<const float*>(snapshot(lb, queries * sizeof(float)));
                    bf16SparseAttnBwdZeroWorkspace(stream, counters + 1, sizeof(int));
                }
                bf16SparseAttnBwdZeroWorkspace(stream, inverse, size_t(rows) * S * sizeof(int));
                hipLaunchKernelGGL((stage130_build_inverse<false, 64, 2048>),
                                   dim3(rows),
                                   256,
                                   0,
                                   stream,
                                   ib,
                                   lens,
                                   inverse,
                                   counters + 1,
                                   rows);
                check_finite(qb, rows * Heads * D);
                check_finite(kb, S * D);
                check_finite(db, rows * Heads * V);
                hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel<36,
                                                                  9,
                                                                  2048,
                                                                  1,
                                                                  5,
                                                                  false,
                                                                  4,
                                                                  false,
                                                                  false,
                                                                  Heads,
                                                                  false,
                                                                  0,
                                                                  false,
                                                                  false,
                                                                  false,
                                                                  false,
                                                                  low_memory>),
                                   dim3(rows),
                                   256,
                                   19200,
                                   stream,
                                   q_stats,
                                   kv_stats,
                                   out_stats,
                                   dout_stats,
                                   lse_stats,
                                   sink,
                                   ib,
                                   lens,
                                   dkv_float,
                                   dsink,
                                   pd,
                                   dq_b,
                                   dkv_b,
                                   counters,
                                   rows,
                                   H,
                                   V,
                                   S,
                                   K,
                                   scale);
                hipLaunchKernelGGL((sparse_attn_bwd_fused2_kernel < 36,
                                    16,
                                    2048,
                                    4,
                                    5,
                                    true,
                                    4,
                                    true,
                                    true,
                                    Heads,
                                    false,
                                    low_memory ? 6 : 0 >),
                                   dim3(rows, 1, 3),
                                   256,
                                   8448,
                                   stream,
                                   q_stats,
                                   kv_stats,
                                   out_stats,
                                   dout_stats,
                                   lse_stats,
                                   sink,
                                   ib,
                                   lens,
                                   dkv_float,
                                   dsink,
                                   pd,
                                   dq_b,
                                   dkv_b,
                                   counters,
                                   rows,
                                   H,
                                   D,
                                   S,
                                   K,
                                   scale,
                                   low_memory ? counters + 3 : nullptr);
                hipLaunchKernelGGL(
                    (saf_deterministic_pack_qd<>), dim3(rows), 256, 0, stream, qb, db, qd, H, D, V, HC, nullptr);
                hipLaunchKernelGGL((saf_ordered_dkv_wide<2048, 576, HC, 6, false, false, 0, Heads, true>),
                                   dim3((S + 95) / 96, (rows + 31) / 32),
                                   768,
                                   96 * (HC + 4) * 4,
                                   stream,
                                   pd,
                                   inverse,
                                   qd,
                                   counters + 1,
                                   dkv_float,
                                   nullptr,
                                   rows,
                                   S,
                                   32);
                hipLaunchKernelGGL(
                    (sparse_dkv_cached_kernel<HC, 9, 576, true, true, false, true, 0, false, low_memory>),
                    dim3(rows),
                    256,
                    (64 * saf_dkv_ldm<HC, 576> + 2048 * sizeof(int)),
                    stream,
                    qb,
                    db,
                    pd,
                    ib,
                    lens,
                    dkv_float,
                    dkv_b,
                    counters,
                    rows,
                    H,
                    K,
                    S,
                    counters + 1,
                    V);
            };
            for (int begin = 0; begin < T; begin += batch_capacity) {
                const int rows = std::min(batch_capacity, T - begin);
                if (H == 8)
                    run(std::integral_constant<int, 8>{}, begin, rows);
                else if (H == 16)
                    run(std::integral_constant<int, 16>{}, begin, rows);
                else
                    run(std::integral_constant<int, 32>{}, begin, rows);
            }
            hipLaunchKernelGGL(sparse_dkv_cast_no_gridwait_kernel, dim3(128), 256, 0, stream, dkv_float, dkv_b, S, D);
            const auto status = hipGetLastError();
            if (status != hipSuccess)
                FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "GLM TP backward launch: %s", hipGetErrorString(status));
            return true;
        }
    }
    if constexpr (Implementation::kFused) {
        return launch_sparse_attn_bwd_fused<ND, TOPK, COMPACT>(stream,
                                                               q,
                                                               kv,
                                                               out,
                                                               dout,
                                                               lse,
                                                               sink,
                                                               indices,
                                                               lengths,
                                                               dq,
                                                               dkv_float,
                                                               dsink,
                                                               dkv,
                                                               counters,
                                                               T,
                                                               H,
                                                               D,
                                                               V,
                                                               S,
                                                               K,
                                                               scale);
    } else {
        return launch_sparse_attn_bwd_fused2<Implementation, ND, HEADS, TOPK, RAW, RAW_K>(stream,
                                                                                          q,
                                                                                          kv,
                                                                                          out,
                                                                                          dout,
                                                                                          lse,
                                                                                          sink,
                                                                                          indices,
                                                                                          lengths,
                                                                                          dq,
                                                                                          dkv_float,
                                                                                          dsink,
                                                                                          dkv,
                                                                                          counters,
                                                                                          packed,
                                                                                          T,
                                                                                          H,
                                                                                          D,
                                                                                          V,
                                                                                          S,
                                                                                          K,
                                                                                          scale);
    }
}

// Explicit fixed launch instances used by the C++ configuration code.
#define FTRAIN_INSTANTIATE_LAUNCH(Implementation, ND, HEADS, TOPK, COMPACT, RAW, RAW_K)                             \
    template bool launchBf16SparseAttnBwd<Implementation, ND, HEADS, TOPK, COMPACT, RAW, RAW_K>(hipStream_t stream, \
                                                                                                const void* q,      \
                                                                                                const void* kv,     \
                                                                                                const void* out,    \
                                                                                                const void* dout,   \
                                                                                                const float* lse,   \
                                                                                                const float* sink,  \
                                                                                                const int* indices, \
                                                                                                const int* lengths, \
                                                                                                void* dq,           \
                                                                                                float* dkv_float,   \
                                                                                                float* dsink,       \
                                                                                                void* dkv,          \
                                                                                                int* counters,      \
                                                                                                void* packed,       \
                                                                                                int T,              \
                                                                                                int H,              \
                                                                                                int D,              \
                                                                                                int V,              \
                                                                                                int S,              \
                                                                                                int K,              \
                                                                                                float scale);
#define FTRAIN_INSTANTIATE_LAUNCH_SET_0(Implementation, ND, HEADS, COMPACT, RAW, RAW_K) \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, ND, HEADS, 0, COMPACT, RAW, RAW_K);       \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, ND, HEADS, 1024, COMPACT, RAW, RAW_K);    \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, ND, HEADS, 1152, COMPACT, RAW, RAW_K);    \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, ND, HEADS, 128, COMPACT, RAW, RAW_K);     \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, ND, HEADS, 160, COMPACT, RAW, RAW_K);     \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, ND, HEADS, 2048, COMPACT, RAW, RAW_K);    \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, ND, HEADS, 256, COMPACT, RAW, RAW_K);     \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, ND, HEADS, 512, COMPACT, RAW, RAW_K);     \
    FTRAIN_INSTANTIATE_LAUNCH(Implementation, ND, HEADS, 64, COMPACT, RAW, RAW_K);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwd, 32, 0, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwd, 36, 0, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwd, 36, 0, true, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCached, 32, 0, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCached, 32, 0, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCached, 32, 0, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCached, 32, 0, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCached, 32, 128, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCached, 32, 128, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCached, 32, 128, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCached, 32, 128, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCached, 32, 64, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCached, 32, 64, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCached, 32, 64, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCached, 32, 64, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedCompact, 32, 64, 1152, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedCompact, 32, 64, 1152, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlm, 36, 128, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlm, 36, 128, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlm, 36, 128, 0, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlm, 36, 128, 0, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlm, 36, 16, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlm, 36, 16, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlm, 36, 16, 0, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlm, 36, 16, 0, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlm, 36, 32, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlm, 36, 32, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlm, 36, 32, 0, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlm, 36, 32, 0, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlm, 36, 64, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlm, 36, 64, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlm, 36, 64, 0, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlm, 36, 64, 0, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlm, 36, 8, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlm, 36, 8, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlm, 36, 8, 0, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlm, 36, 8, 0, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmGlobalIndices, 36, 128, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmGlobalIndices, 36, 128, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmGlobalIndices, 36, 128, 0, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmGlobalIndices, 36, 128, 0, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmGlobalIndices, 36, 16, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmGlobalIndices, 36, 16, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmGlobalIndices, 36, 16, 0, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmGlobalIndices, 36, 16, 0, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmGlobalIndices, 36, 32, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmGlobalIndices, 36, 32, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmGlobalIndices, 36, 32, 0, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmGlobalIndices, 36, 32, 0, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmGlobalIndices, 36, 64, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmGlobalIndices, 36, 64, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmGlobalIndices, 36, 64, 0, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmGlobalIndices, 36, 64, 0, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmGlobalIndices, 36, 8, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmGlobalIndices, 36, 8, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmGlobalIndices, 36, 8, 0, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmGlobalIndices, 36, 8, 0, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmLocal, 36, 64, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmLocal, 36, 64, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmLocal, 36, 64, 0, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmLocal, 36, 64, 0, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlmPair, 36, 32, 2048, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlobalIndices, 32, 0, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlobalIndices, 32, 0, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCachedGlobalIndices, 32, 0, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCachedGlobalIndices, 32, 0, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlobalIndices, 32, 128, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlobalIndices, 32, 128, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCachedGlobalIndices, 32, 128, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCachedGlobalIndices, 32, 128, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlobalIndices, 32, 64, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGlobalIndices, 32, 64, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCachedGlobalIndices, 32, 64, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCachedGlobalIndices, 32, 64, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGrouped, 32, 64, 1152, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedGrouped, 32, 64, 1152, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedLocal, 32, 64, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedLocal, 32, 64, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCachedLocal, 32, 64, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCachedLocal, 32, 64, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedLocalAligned, 32, 64, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedLocalAligned, 32, 64, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCachedLocalAligned, 32, 64, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCachedLocalAligned, 32, 64, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedLowMemory, 36, 64, 2048, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedLowMemory, 36, 64, 2051, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedNoPrefetch, 32, 0, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedNoPrefetch, 32, 0, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCachedNoPrefetch, 32, 0, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCachedNoPrefetch, 32, 0, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedNoPrefetch, 32, 128, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedNoPrefetch, 32, 128, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCachedNoPrefetch, 32, 128, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCachedNoPrefetch, 32, 128, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedNoPrefetch, 32, 64, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedNoPrefetch, 32, 64, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCachedNoPrefetch, 32, 64, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCachedNoPrefetch, 32, 64, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedNoPrefetchGlobalIndices, 32, 0, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedNoPrefetchGlobalIndices, 32, 0, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCachedNoPrefetchGlobalIndices, 32, 0, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCachedNoPrefetchGlobalIndices, 32, 0, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedNoPrefetchGlobalIndices, 32, 128, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedNoPrefetchGlobalIndices, 32, 128, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCachedNoPrefetchGlobalIndices, 32, 128, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCachedNoPrefetchGlobalIndices, 32, 128, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedNoPrefetchGlobalIndices, 32, 64, 0, false, false, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedNoPrefetchGlobalIndices, 32, 64, 0, false, false, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCachedNoPrefetchGlobalIndices, 32, 64, false, true, false);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdCachedNoPrefetchGlobalIndices, 32, 64, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedPadded, 36, 64, 2048, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16SparseAttnBwdCachedPadded, 36, 64, 2051, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdPacked, 32, 0, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdPacked, 36, 0, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdPackedSplit, 32, 0, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdPackedSplit, 32, 128, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdPackedSplit, 32, 64, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdPackedSplit, 36, 0, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdPackedSplit, 36, 128, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdPackedSplit, 36, 64, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdRegisterFused, 32, 0, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdRegisterFused, 32, 128, false, true, true);
FTRAIN_INSTANTIATE_LAUNCH_SET_0(Bf16SparseAttnBwdRegisterFused, 32, 64, false, true, true);
#undef FTRAIN_INSTANTIATE_LAUNCH_SET_0
#undef FTRAIN_INSTANTIATE_LAUNCH

}  // namespace dsa
}  // namespace ftrain
