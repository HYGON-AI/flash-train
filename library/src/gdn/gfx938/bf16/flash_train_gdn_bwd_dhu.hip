// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// B2 dhu: serial reverse recursion of the state gradient for the GDN backward
// (FLA: chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64).
//
// Per sequence/head and per value tile of width BV = 64, walks the chunks from the last to the
// first.  With dh the state gradient at the END of chunk n (dht, or 0, for the last chunk) and
// g the chunk-local cumulative log2 gate:
//     dh_store[n] = bf16(dh)
//     dv2[t]      = dv[t] + 2^(g_last - g_t) * (k_t . dh)                  (t in chunk n)
//     dh          = 2^(g_last) dh + scale * sum_t (2^(g_t) q_t)^T do_t - sum_t w_t^T dv2_t
// exactly as FLA, so FLA's q/k/w/do/dv/g can be fed in and dh / dv2 compared directly.  After
// chunk 0 the remaining dh is dh0 (gradient w.r.t. the initial state).
//
// The structure mirrors flash_train_gdn_state_h.hip (the forward serial kernel): every global
// access is a 16-byte vector access, fp32 state in registers (dh^T[v][kk], the mmac D layout of
// the update GEMMs), bf16 copies staged in LDS, two block barriers per chunk, the next chunk's
// loads issued right after the first barrier.  Differences forced by the backward:
//  * Three GEMMs per chunk.  k . dh (contraction over K) runs like state_h's w . h: A = k
//    fragments straight from global (wave owns 16 rows t), B = dh^T rows from LDS.  Its output
//    columns are permuted (B-row permutation) so that a lane ends up with 8 consecutive v of its
//    row t: dv is loaded and dv2 stored as 16-byte pieces directly from/to registers, no LDS
//    staging of dv/dv2 at all.
//  * The two update GEMMs contract over t, so q (scaled by 2^g), w and do must be transposed
//    (t-contiguous fragments).  Wave w owns the state columns kk in [KW*w, KW*(w+1)), hence q^T
//    and w^T for its own columns only: they live in a wave-private LDS region X (no barrier),
//    q^T first, then w^T in the same region.  do^T is shared by all waves (sDT) and, like dh, is
//    staged before the first barrier.
//  * q^T do does not depend on dh(n): it runs between the barriers next to k . dh, and only
//    w^T dv2 (whose A operand is -dv2^T, handed over through sVT) follows the second barrier.
#include "../common/gfx938_device_symbols.h"
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "../common/flash_train_gdn_bwd.h"
#include "../common/gdn_chunk_mmac.h"

namespace {

using gdn_mmac::bf2f;
using gdn_mmac::f2bf;
using gdn_mmac::u16x4;
using gdn_mmac::v4f;
using gdn_mmac::v4s;
typedef unsigned short u16x8 __attribute__((ext_vector_type(8)));

constexpr int kC       = 64;  // chunk length (FLA BT)
constexpr int kBV      = 64;  // value columns per block
constexpr int kNW      = 4;   // waves per block
constexpr int kThreads = 64 * kNW;

// XOR applied to the 16-byte slot index of an sDh row; depends on row & 15 only.  Same problem as sHb in
// flash_train_gdn_state_h.hip: a b128 read is serviced in quad-paired groups of lanes {q, q^5}, and a padded row
// stride cannot make that grouping conflict free while keeping the b64 stage writes conflict free too.  The masks
// were found by exhaustive search over GF(2)-linear row functions against the measured gfx936 bank model
// (SQ_LDS_BANK_CONFLICT closes it exactly) for the three accesses: the stage write (b64, rows tv*16+lo), the dh
// row read-out (b128, consecutive rows) and the GEMM1 B read (b128, rows 8(lo&3)+(lo>>2) (+4)).
// Only the dh_vk = 1 instances (the ones the entry launches) are swizzled: with dh_vk = 0 the K = 128 instance is
// already at 256 VGPR and the extra index math spills it (scratch 8 -> 132 B, 3.9 -> 6.6 ms at S = 32768), so it
// keeps the padded rows (K + 8) and dh_swz is 0 there.
template<int K, bool SW>
__device__ __forceinline__ int dh_swz(int row) {
    if constexpr (!SW)
        return 0;
    else if constexpr (K == 128)
        return ((row >> 3) & 1) | ((row & 1) << 1) | (((row >> 1) & 1) << 2);
    else
        return ((row >> 3) & 1) | (((row >> 1) & 1) << 1) | ((row & 1) << 2);
}

// Block barrier waiting for LDS only (global memory is never read back in the loop).
__device__ __forceinline__ void lds_barrier() {
    asm volatile("" ::: "memory");
    __builtin_amdgcn_s_waitcnt(0xC07F);
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
}

template<int K, bool DH_VK>
__global__ __launch_bounds__(kThreads) void gdn_bwd_dhu_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ dout, const uint16_t* __restrict__ dv, const float* __restrict__ g,
    const float* __restrict__ dht, uint16_t* __restrict__ dh, uint16_t* __restrict__ dv2, float* __restrict__ dh0,
    int S, int H, int HV, int V, float scale) {
    constexpr int KT16 = K / 16;
    constexpr int KW   = K / kNW;  // state columns (kk) owned by a wave
    constexpr int TKW  = KW / 16;  // 16-column tiles per wave
    constexpr int TPW  = 4 * TKW;  // dh^T tiles per wave: 4 v-tiles x TKW
    constexpr int NK8  = KW / 8;   // consecutive t rows per lane of the q / w load (= lanes per row)
    constexpr int XSTR = kC + 4;   // X[kk][t]
    constexpr bool HSW = DH_VK;    // swizzled sDh (see dh_swz)
    constexpr int HSTR =
        HSW ? K : K + 8;  // sDh[v][kk]: swizzled 16B slots without padding, or padded rows (rows stay 16B aligned)
    constexpr int DSTR  = kC + 4;                  // sDT[v][t]
    constexpr int VTSTR = kC + 4;                  // sVT[v][t]
    constexpr int NH8   = K * kBV / 8 / kThreads;  // u16x8 of dh per thread
    static_assert(KW % 16 == 0 && NK8 * 8 == KW && NH8 >= 1, "wave split");

    __shared__ __align__(16) unsigned short sDh[kBV * HSTR];
    __shared__ __align__(16) unsigned short sX[kNW * KW * XSTR];  // wave-private: q^T then w^T
    __shared__ __align__(16) unsigned short sDT[kBV * DSTR];
    __shared__ __align__(16) unsigned short sVT[kBV * VTSTR];
    __shared__ float sG[kC];

    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int lo = lane & 15, hq = lane >> 4, hi4 = hq * 4;
    const int v0  = blockIdx.x * kBV;
    const int bhv = blockIdx.y;
    const int b = bhv / HV, hv = bhv % HV, hk = hv / (HV / H);
    const int NT     = S / kC;
    const int pl     = 4 * (lo & 3) + (lo >> 2);  // mmac row permutation: D column hq+4r <-> index 4hq+r
    const int tw     = wave * 16 + lo;            // GEMM1 row (t) of this lane
    const int hz_lo  = dh_swz<K, HSW>(lo);        // stage write: row & 15 = lo
    const int hz_b0  = dh_swz<K, HSW>(8 * (lo & 3) + (lo >> 2));      // GEMM1 B read, rows 8(lo&3)+(lo>>2)
    const int hz_b1  = dh_swz<K, HSW>(8 * (lo & 3) + (lo >> 2) + 4);  // ... + 4 rows
    const int hz_out = dh_swz<K, HSW>((tid / (K / 8)) & 15);          // dh read-out: row = tid / (K/8) (+16 r)

    // fp32 state: tile i -> (tv = i / TKW, tk = wave*TKW + i % TKW); lane holds
    // dh^T[tv*16+lo][tk*16+4hq+r], r = 0..3.
    v4f hreg[TPW];
#pragma unroll
    for (int i = 0; i < TPW; ++i) {
        const int tv = i / TKW, tk = wave * TKW + i % TKW;
        if (dht == nullptr) {
            hreg[i] = v4f{0.f, 0.f, 0.f, 0.f};
        } else if (DH_VK) {  // dht[bhv][v][kk]
            hreg[i] = *reinterpret_cast<const v4f*>(dht + (static_cast<std::size_t>(bhv) * V + v0 + tv * 16 + lo) * K +
                                                    tk * 16 + 4 * hq);
        } else {  // dht[bhv][kk][v]
#pragma unroll
            for (int r = 0; r < 4; ++r)
                hreg[i][r] = dht[(static_cast<std::size_t>(bhv) * K + tk * 16 + 4 * hq + r) * V + v0 + tv * 16 + lo];
        }
    }

    // ---- addressing: wave-uniform bases + per-lane 32-bit offsets ----
    const std::size_t rowHK  = static_cast<std::size_t>(H) * K;
    const std::size_t rowHVK = static_cast<std::size_t>(HV) * K;
    const std::size_t rowHVV = static_cast<std::size_t>(HV) * V;
    const uint16_t* kB       = k + static_cast<std::size_t>(b) * S * rowHK + static_cast<std::size_t>(hk) * K;
    const uint16_t* qB       = q + static_cast<std::size_t>(b) * S * rowHK + static_cast<std::size_t>(hk) * K;
    const uint16_t* wB       = w + static_cast<std::size_t>(b) * S * rowHVK + static_cast<std::size_t>(hv) * K;
    const uint16_t* doB      = dout + static_cast<std::size_t>(b) * S * rowHVV + static_cast<std::size_t>(hv) * V + v0;
    const uint16_t* dvB      = dv + static_cast<std::size_t>(b) * S * rowHVV + static_cast<std::size_t>(hv) * V + v0;
    uint16_t* dv2B           = dv2 + static_cast<std::size_t>(b) * S * rowHVV + static_cast<std::size_t>(hv) * V + v0;
    const float* gB          = g + static_cast<std::size_t>(b) * S * HV + hv;

    const unsigned offK = static_cast<unsigned>(tw * rowHK + 8 * hq);  // k: GEMM1 A fragments (like w in state_h)
    // q / w: NK8 consecutive lanes take consecutive 16 B of one row (the wave's KW columns); a lane
    // owns NK8 consecutive t rows, so the transposed LDS write packs NK8 t per access.
    const int rt0       = (lane / NK8) * NK8;
    const int xc        = (lane % NK8) * 8;  // column of the piece inside the wave's KW columns
    const unsigned offQ = static_cast<unsigned>(rt0 * rowHK + wave * KW + xc);
    const unsigned offW = static_cast<unsigned>(rt0 * rowHVK + wave * KW + xc);
    // do: 8 lanes per row (128 B), a lane owns 2 consecutive t rows.
    const int dt0 = 2 * (tid / 8), dv8 = (tid % 8) * 8;
    const unsigned offD = static_cast<unsigned>(dt0 * rowHVV + dv8);
    // dv / dv2: a lane owns row tw, 8 consecutive v at 32P + 8hq (P = 0, 1).
    const unsigned offV = static_cast<unsigned>(tw * rowHVV + 8 * hq);

    u16x8
        pa[KT16 / 2];  // k fragments k[tw][32j + 8hq .. +7] (reduction order permuted consistently with the sDh reads)
    u16x8 pq[NK8], pw[NK8], pd[2], pv[2];
    float pg        = 0.0f, pg2[2];
    auto prefetch_a = [&](int n) {  // consumed before the first barrier or right after it
        const int t0       = n * kC;
        const uint16_t* kc = kB + static_cast<std::size_t>(t0) * rowHK;
#pragma unroll
        for (int j = 0; j < KT16 / 2; ++j) pa[j] = *reinterpret_cast<const u16x8*>(kc + offK + 32 * j);
        const uint16_t* qc = qB + static_cast<std::size_t>(t0) * rowHK;
#pragma unroll
        for (int r = 0; r < NK8; ++r)
            pq[r] = *reinterpret_cast<const u16x8*>(qc + offQ + static_cast<unsigned>(r * rowHK));
        const uint16_t* dc = doB + static_cast<std::size_t>(t0) * rowHVV;
#pragma unroll
        for (int r = 0; r < 2; ++r)
            pd[r] = *reinterpret_cast<const u16x8*>(dc + offD + static_cast<unsigned>(r * rowHVV));
        if (tid < kC) pg = gB[static_cast<std::size_t>(t0 + tid) * HV];
        pg2[0] = gB[static_cast<std::size_t>(t0 + dt0) * HV];  // gate of this lane's two do rows
        pg2[1] = gB[static_cast<std::size_t>(t0 + dt0 + 1) * HV];
    };
    auto prefetch_w = [&](int n) {
        const uint16_t* wc = wB + static_cast<std::size_t>(n * kC) * rowHVK;
#pragma unroll
        for (int r = 0; r < NK8; ++r)
            pw[r] = *reinterpret_cast<const u16x8*>(wc + offW + static_cast<unsigned>(r * rowHVK));
    };
    auto prefetch_v = [&](int n) {
        const uint16_t* vc = dvB + static_cast<std::size_t>(n * kC) * rowHVV;
#pragma unroll
        for (int P = 0; P < 2; ++P) pv[P] = *reinterpret_cast<const u16x8*>(vc + offV + 32 * P);
    };
    prefetch_a(NT - 1);
    prefetch_w(NT - 1);
    prefetch_v(NT - 1);

    unsigned short* xw = sX + wave * KW * XSTR;  // this wave's transposed-operand region
    // Transposed write of NK8 t rows x 8 columns held in registers into X[col][t].
    auto write_x = [&](const u16x8* p, const float* sc) {
#pragma unroll
        for (int qq = 0; qq < 8; ++qq) {
            unsigned short* xp = xw + (xc + qq) * XSTR + rt0;
            if constexpr (NK8 == 4) {
                if (sc != nullptr)
                    *reinterpret_cast<u16x4*>(xp) = u16x4{f2bf(bf2f(p[0][qq]) * sc[0]),
                                                          f2bf(bf2f(p[1][qq]) * sc[1]),
                                                          f2bf(bf2f(p[2][qq]) * sc[2]),
                                                          f2bf(bf2f(p[3][qq]) * sc[3])};
                else
                    *reinterpret_cast<u16x4*>(xp) = u16x4{p[0][qq], p[1][qq], p[2][qq], p[3][qq]};
            } else {
                if (sc != nullptr)
                    *reinterpret_cast<unsigned*>(xp) = static_cast<unsigned>(f2bf(bf2f(p[0][qq]) * sc[0])) |
                                                       (static_cast<unsigned>(f2bf(bf2f(p[1][qq]) * sc[1])) << 16);
                else
                    *reinterpret_cast<unsigned*>(xp) =
                        static_cast<unsigned>(p[0][qq]) | (static_cast<unsigned>(p[1][qq]) << 16);
            }
        }
    };

    for (int n = NT - 1; n >= 0; --n) {
        const int t0 = n * kC;

        // ---- stage this chunk: dh bf16, do^T, g -> LDS ----
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int tv = i / TKW, tk = wave * TKW + i % TKW;
            *reinterpret_cast<u16x4*>(
                sDh + (tv * 16 + lo) * HSTR +
                (HSW ? ((((tk * 16 + 4 * hq) >> 3) ^ hz_lo) << 3) + (4 * hq & 7) : tk * 16 + 4 * hq)) =
                u16x4{f2bf(hreg[i][0]), f2bf(hreg[i][1]), f2bf(hreg[i][2]), f2bf(hreg[i][3])};
        }
        {
            // The gate of q^T do is folded into do (half the elements of q): do'_t = 2^(g_t) do_t.
            const float s0 = exp2f(pg2[0]), s1 = exp2f(pg2[1]);
#pragma unroll
            for (int qq = 0; qq < 8; ++qq)
                *reinterpret_cast<unsigned*>(sDT + (dv8 + qq) * DSTR + dt0) =
                    static_cast<unsigned>(f2bf(bf2f(pd[0][qq]) * s0)) |
                    (static_cast<unsigned>(f2bf(bf2f(pd[1][qq]) * s1)) << 16);
        }
        if (tid < kC) sG[tid] = pg;
        u16x8 ca[KT16 / 2];
#pragma unroll
        for (int j = 0; j < KT16 / 2; ++j) ca[j] = pa[j];
        lds_barrier();

        const float g_last = sG[kC - 1];
        const float decay  = exp2f(g_last);

        // ---- q^T into X ----
        write_x(pq, nullptr);
        if (n > 0) prefetch_a(n - 1);

        // ---- dh rows out of sDh: ready since the barrier ----
        {
            if constexpr (DH_VK) {
                uint16_t* hc =
                    dh + ((static_cast<std::size_t>(b) * NT + n) * HV + hv) * V * K + static_cast<std::size_t>(v0) * K;
#pragma unroll
                for (int r = 0; r < NH8; ++r) {
                    const int e = tid + r * kThreads, vr = e / (K / 8), c = (e % (K / 8)) * 8;
                    *reinterpret_cast<u16x8*>(hc + vr * K + c) =
                        *reinterpret_cast<const u16x8*>(sDh + vr * HSTR + (HSW ? (((c >> 3) ^ hz_out) << 3) : c));
                }
            } else {
                uint16_t* hc      = dh + ((static_cast<std::size_t>(b) * NT + n) * HV + hv) * K * V + v0;
                constexpr int UPR = kBV / 8, HKSTEP = kThreads / UPR;
                const int hkk = tid / UPR, uv8 = (tid % UPR) * 8;
#pragma unroll
                for (int r = 0; r < NH8; ++r) {
                    const int kk = hkk + r * HKSTEP;
                    u16x8 x;
#pragma unroll
                    for (int qq = 0; qq < 8; ++qq)
                        x[qq] = sDh[(uv8 + qq) * HSTR +
                                    (HSW ? ((((kk >> 3) ^ dh_swz<K, HSW>(uv8 + qq)) << 3) | (kk & 7)) : kk)];
                    *reinterpret_cast<u16x8*>(hc + static_cast<unsigned>(kk * V) + uv8) = x;
                }
            }
        }

        // ---- dh = 2^(g_last) dh + scale q'^T do   (independent of dh(n): off the chain) ----
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int tv = i / TKW, tkl = i % TKW;
            const unsigned short* ap = sDT + (tv * 16 + lo) * DSTR + hi4;
            const unsigned short* bp = xw + (tkl * 16 + pl) * XSTR + hi4;
            v4f acc                  = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k0 = 0; k0 < kC; k0 += 16)
                acc = __builtin_amdgcn_mmac_f32_16x16x16bf16(
                    *reinterpret_cast<const v4s*>(ap + k0), *reinterpret_cast<const v4s*>(bp + k0), acc);
#pragma unroll
            for (int r = 0; r < 4; ++r) hreg[i][r] = hreg[i][r] * decay + acc[r] * scale;
        }

        // ---- w^T into X (q^T is dead) ----
        write_x(pw, nullptr);
        if (n > 0) prefetch_w(n - 1);

        // ---- GEMM1: dv2[t][v] = dv + 2^(g_last-g_t) sum_kk k[t][kk] dh^T[v][kk] ----
        {
            const float dec = exp2f(g_last - sG[tw]);
            uint16_t* oc    = dv2B + static_cast<std::size_t>(t0) * rowHVV + offV;
#pragma unroll
            for (int P = 0; P < 2; ++P) {
                // acc0[i] <-> v = 32P + 8hq + i, acc1[i] <-> v = 32P + 8hq + 4 + i: B lane lo = hq + 4i
                // loads row 32P + 8hq + i (resp. +4) of sDh.
                const unsigned short* b0 = sDh + (32 * P + 8 * (lo & 3) + (lo >> 2)) * HSTR + (HSW ? 0 : 8 * hq);
                const unsigned short* b1 = b0 + 4 * HSTR;
                v4f acc0 = {0.f, 0.f, 0.f, 0.f}, acc1 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int jj = 0; jj < KT16 / 2; ++jj) {
                    const u16x8 bb0 =
                        *reinterpret_cast<const u16x8*>(b0 + (HSW ? (((hq + 4 * jj) ^ hz_b0) << 3) : 32 * jj));
                    const u16x8 bb1 =
                        *reinterpret_cast<const u16x8*>(b1 + (HSW ? (((hq + 4 * jj) ^ hz_b1) << 3) : 32 * jj));
                    const v4s alo = __builtin_bit_cast(v4s, __builtin_shufflevector(ca[jj], ca[jj], 0, 1, 2, 3));
                    const v4s ahi = __builtin_bit_cast(v4s, __builtin_shufflevector(ca[jj], ca[jj], 4, 5, 6, 7));
                    acc0          = __builtin_amdgcn_mmac_f32_16x16x16bf16(
                        alo, __builtin_bit_cast(v4s, __builtin_shufflevector(bb0, bb0, 0, 1, 2, 3)), acc0);
                    acc1 = __builtin_amdgcn_mmac_f32_16x16x16bf16(
                        alo, __builtin_bit_cast(v4s, __builtin_shufflevector(bb1, bb1, 0, 1, 2, 3)), acc1);
                    acc0 = __builtin_amdgcn_mmac_f32_16x16x16bf16(
                        ahi, __builtin_bit_cast(v4s, __builtin_shufflevector(bb0, bb0, 4, 5, 6, 7)), acc0);
                    acc1 = __builtin_amdgcn_mmac_f32_16x16x16bf16(
                        ahi, __builtin_bit_cast(v4s, __builtin_shufflevector(bb1, bb1, 4, 5, 6, 7)), acc1);
                }
                u16x8 o;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float x                           = bf2f(pv[P][e]) + dec * (e < 4 ? acc0[e] : acc1[e - 4]);
                    const unsigned short ob                 = f2bf(x);
                    o[e]                                    = ob;
                    sVT[(32 * P + 8 * hq + e) * VTSTR + tw] = static_cast<unsigned short>(ob ^ 0x8000u);  // -dv2
                }
                *reinterpret_cast<u16x8*>(oc + 32 * P) = o;
            }
        }
        if (n > 0) prefetch_v(n - 1);

        lds_barrier();

        // ---- dh -= w^T dv2 ----
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int tv = i / TKW, tkl = i % TKW;
            const unsigned short* ap = sVT + (tv * 16 + lo) * VTSTR + hi4;
            const unsigned short* bp = xw + (tkl * 16 + pl) * XSTR + hi4;
            v4f acc                  = hreg[i];
#pragma unroll
            for (int k0 = 0; k0 < kC; k0 += 16)
                acc = __builtin_amdgcn_mmac_f32_16x16x16bf16(
                    *reinterpret_cast<const v4s*>(ap + k0), *reinterpret_cast<const v4s*>(bp + k0), acc);
            hreg[i] = acc;
        }
    }

    if (dh0 != nullptr) {
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int tv = i / TKW, tk = wave * TKW + i % TKW;
            if constexpr (DH_VK) {  // dh0[bhv][v][kk]
                *reinterpret_cast<v4f*>(dh0 + (static_cast<std::size_t>(bhv) * V + v0 + tv * 16 + lo) * K + tk * 16 +
                                        4 * hq) = hreg[i];
            } else {  // dh0[bhv][kk][v]
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    dh0[(static_cast<std::size_t>(bhv) * K + tk * 16 + 4 * hq + r) * V + v0 + tv * 16 + lo] =
                        hreg[i][r];
            }
        }
    }
}

template<int K, bool DH_VK>
int launch(const FlashTrainGDNBwdDhuArgs& a, hipStream_t st) {
    dim3 grid(a.V / kBV, a.B * a.HV);
    hipLaunchKernelGGL((gdn_bwd_dhu_kernel<K, DH_VK>),
                       grid,
                       dim3(kThreads),
                       0,
                       st,
                       a.q,
                       a.k,
                       a.w,
                       a.do_,
                       a.dv_local,
                       a.gc,
                       a.dht,
                       a.dh,
                       a.dv2,
                       a.dh0,
                       a.S,
                       a.H,
                       a.HV,
                       a.V,
                       a.scale);
    return hipGetLastError() == hipSuccess ? 0 : 5;
}

}  // namespace

extern "C" int flash_train_gdn_bwd_dhu_bf16(const FlashTrainGDNBwdDhuArgs* a, void* stream) {
    if (a == nullptr || a->q == nullptr || a->k == nullptr || a->w == nullptr || a->do_ == nullptr ||
        a->dv_local == nullptr || a->gc == nullptr || a->dh == nullptr || a->dv2 == nullptr)
        return 1;
    if (a->B <= 0 || a->S <= 0 || a->H <= 0 || a->HV <= 0 || a->V <= 0 || a->HV % a->H != 0 || a->S % kC != 0 || a->V % kBV != 0) return 2;
    hipStream_t st = static_cast<hipStream_t>(stream);
    if (a->K == 128) return a->dh_vk ? launch<128, true>(*a, st) : launch<128, false>(*a, st);
    if (a->K == 64) return a->dh_vk ? launch<64, true>(*a, st) : launch<64, false>(*a, st);
    return 2;
}
