// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>

#include <hip/hip_runtime.h>

#include "flash_train/error.hpp"
#include "flash_train/gdn/detail.hpp"
#include "flash_train/gdn/gdn2_backward.hpp"
#include "flash_train/gdn/gdn2_backward/generic_gdn2_backward.hpp"
#include "flash_train/gdn/generic_tile.hpp"

namespace ftrain {
namespace gdn {

namespace {

constexpr unsigned kColumns      = generic::kColumns;
constexpr std::uint64_t kMaxGrid = 65535;

// One step of the forward for the block's columns: the state decayed per channel, then corrected towards
// what the write gate lets of v, by the key against the erased key's prediction.
template<unsigned Rows>
__device__ void advance(float (&state)[Rows][kColumns], std::uint64_t t, std::uint64_t column,
                        const GenericGdn2BackwardCall& call, const generic::OperandOffsets& offsets,
                        generic::ColumnSums& sums) {
    const unsigned tid = threadIdx.x;
    float k[Rows], erased[Rows], v[kColumns], write[kColumns];
    for (unsigned r = 0; r < Rows; ++r) {
        const std::uint64_t row  = tid + generic::kThreads * r;
        const std::uint64_t gate = offsets.c_base + t * offsets.c_step + row;
        const bool live          = row < call.key;
        const float decay        = expf(live ? generic::loadElement(call.g, gate, call.types[3]) : 0.0f);
        k[r] = live ? generic::loadElement(call.k, offsets.q_base + t * offsets.q_step + row, call.types[1]) : 0.0f;
        erased[r] = k[r] * (live ? generic::loadElement(call.b, gate, call.types[4]) : 0.0f);
        for (unsigned c = 0; c < kColumns; ++c) { state[r][c] *= decay; }
    }
    for (unsigned c = 0; c < kColumns; ++c) {
        const std::uint64_t index = offsets.v_base + t * offsets.v_step + column + c;
        const bool live           = column + c < call.value;
        v[c]                      = live ? generic::loadElement(call.v, index, call.types[2]) : 0.0f;
        write[c]                  = live ? generic::loadElement(call.w, index, call.types[5]) : 0.0f;
    }
    float prediction[kColumns];
    for (unsigned c = 0; c < kColumns; ++c) { prediction[c] = 0.0f; }
    for (unsigned r = 0; r < Rows; ++r) {
        for (unsigned c = 0; c < kColumns; ++c) { prediction[c] += erased[r] * state[r][c]; }
    }
    generic::columnSums(prediction, sums);
    for (unsigned r = 0; r < Rows; ++r) {
        for (unsigned c = 0; c < kColumns; ++c) { state[r][c] += k[r] * (write[c] * v[c] - prediction[c]); }
    }
}

// A block per (b, hv) and four columns: the forward once more with every stride-th state kept, then the
// sequence backwards with the gradient of the state, each step's state replayed from the kept one before it.
template<unsigned Rows>
__global__ void genericGdn2BackwardKernel(GenericGdn2BackwardCall call) {
    __shared__ generic::ColumnSums sums;
    const unsigned tid = threadIdx.x;
    for (std::uint64_t bh = blockIdx.x; bh < call.batch * call.value_heads; bh += gridDim.x) {
        const generic::OperandOffsets offsets =
            generic::operandOffsets(bh, call.sequence, call.heads, call.value_heads, call.key, call.value);
        for (std::uint64_t tile = blockIdx.y; tile < call.tiles; tile += gridDim.y) {
            const std::uint64_t column = tile * kColumns;
            const std::uint64_t slot   = bh * call.tiles + tile;
            float* const kept          = call.states + slot * call.chunks * call.key * kColumns;
            float state[Rows][kColumns];
            for (unsigned r = 0; r < Rows; ++r) {
                for (unsigned c = 0; c < kColumns; ++c) { state[r][c] = 0.0f; }
            }
            for (std::uint64_t t = 0; t < call.sequence; ++t) {
                if (t % call.stride == 0) {
                    const std::uint64_t chunk = t / call.stride;
                    for (unsigned r = 0; r < Rows; ++r) {
                        const std::uint64_t row = tid + generic::kThreads * r;
                        if (row < call.key) {
                            for (unsigned c = 0; c < kColumns; ++c) {
                                kept[(chunk * call.key + row) * kColumns + c] = state[r][c];
                            }
                        }
                    }
                }
                advance(state, t, column, call, offsets, sums);
            }
            // The gradient of the state, zero before the last step: GDN2 has no state ports.
            float gradient[Rows][kColumns];
            for (unsigned r = 0; r < Rows; ++r) {
                for (unsigned c = 0; c < kColumns; ++c) { gradient[r][c] = 0.0f; }
            }
            for (std::uint64_t t = call.sequence; t-- > 0;) {
                // The state before the step: the kept one at its chunk's start, replayed to the step.
                const std::uint64_t start = t - t % call.stride;
                for (unsigned r = 0; r < Rows; ++r) {
                    const std::uint64_t row = tid + generic::kThreads * r;
                    if (row < call.key) {
                        for (unsigned c = 0; c < kColumns; ++c) {
                            state[r][c] = kept[((start / call.stride) * call.key + row) * kColumns + c];
                        }
                    }
                }
                for (std::uint64_t u = start; u < t; ++u) { advance(state, u, column, call, offsets, sums); }

                // The step's forward quantities: the decayed state and what the erased key predicts of it.
                float k[Rows], erase[Rows], decayed_key[Rows], decay[Rows], q[Rows], v[kColumns], write[kColumns],
                    d[kColumns];
                for (unsigned r = 0; r < Rows; ++r) {
                    const std::uint64_t row  = tid + generic::kThreads * r;
                    const std::uint64_t gate = offsets.c_base + t * offsets.c_step + row;
                    const std::uint64_t key  = offsets.q_base + t * offsets.q_step + row;
                    const bool live          = row < call.key;
                    decay[r]                 = expf(live ? generic::loadElement(call.g, gate, call.types[3]) : 0.0f);
                    k[r]                     = live ? generic::loadElement(call.k, key, call.types[1]) : 0.0f;
                    erase[r]                 = live ? generic::loadElement(call.b, gate, call.types[4]) : 0.0f;
                    decayed_key[r]           = k[r] * erase[r];
                    q[r]                     = live ? generic::loadElement(call.q, key, call.types[0]) : 0.0f;
                }
                for (unsigned c = 0; c < kColumns; ++c) {
                    const std::uint64_t index = offsets.v_base + t * offsets.v_step + column + c;
                    const bool live           = column + c < call.value;
                    v[c]                      = live ? generic::loadElement(call.v, index, call.types[2]) : 0.0f;
                    write[c]                  = live ? generic::loadElement(call.w, index, call.types[5]) : 0.0f;
                    d[c] = live ? generic::loadElement(call.grad_output, index, call.types[6]) : 0.0f;
                }
                float decayed[Rows][kColumns], prediction[kColumns];
                for (unsigned c = 0; c < kColumns; ++c) { prediction[c] = 0.0f; }
                for (unsigned r = 0; r < Rows; ++r) {
                    for (unsigned c = 0; c < kColumns; ++c) {
                        decayed[r][c]  = state[r][c] * decay[r];
                        prediction[c] += decayed_key[r] * decayed[r][c];
                    }
                }
                generic::columnSums(prediction, sums);
                // The gradient into the state after the step: what the output takes, plus what the later
                // steps take; its column sums against the key give dv and dw and the prediction's share.
                float into[Rows][kColumns], kd[kColumns];
                for (unsigned c = 0; c < kColumns; ++c) { kd[c] = 0.0f; }
                for (unsigned r = 0; r < Rows; ++r) {
                    for (unsigned c = 0; c < kColumns; ++c) {
                        into[r][c]  = gradient[r][c] + call.scale * q[r] * d[c];
                        kd[c]      += k[r] * into[r][c];
                    }
                }
                generic::columnSums(kd, sums);
                for (unsigned r = 0; r < Rows; ++r) {
                    const std::uint64_t row = tid + generic::kThreads * r;
                    if (row >= call.key) { continue; }
                    const std::uint64_t base = (slot * call.sequence + t) * call.key + row;
                    float sum_q = 0.0f, sum_k = 0.0f, sum_g = 0.0f, sum_b = 0.0f;
                    for (unsigned c = 0; c < kColumns; ++c) {
                        const float target  = write[c] * v[c] - prediction[c];
                        sum_q              += d[c] * (decayed[r][c] + k[r] * target);
                        sum_k              += into[r][c] * target - erase[r] * kd[c] * decayed[r][c];
                        // Each decay's derivative is its own decayed row.
                        sum_g += (into[r][c] - decayed_key[r] * kd[c]) * decayed[r][c];
                        sum_b -= k[r] * kd[c] * decayed[r][c];
                    }
                    call.dq_partial[base] = call.scale * sum_q;
                    call.dk_partial[base] = sum_k;
                    call.dg_partial[base] = sum_g;
                    call.db_partial[base] = sum_b;
                }
                for (unsigned c = 0; c < kColumns; ++c) {
                    if (column + c < call.value) {
                        const std::uint64_t index = offsets.v_base + t * offsets.v_step + column + c;
                        generic::storeElement(call.dv, index, call.types[9], write[c] * kd[c]);
                        generic::storeElement(call.dw, index, call.types[12], v[c] * kd[c]);
                    }
                }
                for (unsigned r = 0; r < Rows; ++r) {
                    for (unsigned c = 0; c < kColumns; ++c) {
                        gradient[r][c] = decay[r] * (into[r][c] - decayed_key[r] * kd[c]);
                    }
                }
            }
        }
    }
}

// A block per (b, hv) and token: dq and dk, which every head of v sharing q's head adds to, summed over those
// heads of v and the tiles by the first of them; dg and db, each head of v's own, over the tiles.
__global__ void genericGdn2BackwardSumKernel(GenericGdn2BackwardCall call) {
    const unsigned tid        = threadIdx.x;
    const std::uint64_t group = call.value_heads / call.heads;
    for (std::uint64_t bh = blockIdx.x; bh < call.batch * call.value_heads; bh += gridDim.x) {
        const generic::OperandOffsets offsets =
            generic::operandOffsets(bh, call.sequence, call.heads, call.value_heads, call.key, call.value);
        const std::uint64_t b = bh / call.value_heads, hv = bh % call.value_heads;
        for (std::uint64_t t = blockIdx.y; t < call.sequence; t += gridDim.y) {
            if (hv == hv / group * group) {
                for (std::uint64_t row = tid; row < call.key; row += generic::kThreads) {
                    float sum_q = 0.0f, sum_k = 0.0f;
                    for (std::uint64_t member = hv; member < hv + group; ++member) {
                        for (std::uint64_t tile = 0; tile < call.tiles; ++tile) {
                            const std::uint64_t base =
                                (((b * call.value_heads + member) * call.tiles + tile) * call.sequence + t) * call.key +
                                row;
                            sum_q += call.dq_partial[base];
                            sum_k += call.dk_partial[base];
                        }
                    }
                    const std::uint64_t key = offsets.q_base + t * offsets.q_step + row;
                    generic::storeElement(call.dq, key, call.types[7], sum_q);
                    generic::storeElement(call.dk, key, call.types[8], sum_k);
                }
            }
            for (std::uint64_t row = tid; row < call.key; row += generic::kThreads) {
                float sum_g = 0.0f, sum_b = 0.0f;
                for (std::uint64_t tile = 0; tile < call.tiles; ++tile) {
                    const std::uint64_t base  = ((bh * call.tiles + tile) * call.sequence + t) * call.key + row;
                    sum_g                    += call.dg_partial[base];
                    sum_b                    += call.db_partial[base];
                }
                const std::uint64_t gate = offsets.c_base + t * offsets.c_step + row;
                generic::storeElement(call.dg, gate, call.types[10], sum_g);
                generic::storeElement(call.db, gate, call.types[11], sum_b);
            }
        }
    }
}

template<unsigned Rows>
void launchRows(const GenericGdn2BackwardCall& call, hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(std::min(call.batch * call.value_heads, kMaxGrid)),
                    static_cast<unsigned>(std::min(call.tiles, kMaxGrid)));
    genericGdn2BackwardKernel<Rows><<<grid, generic::kThreads, 0, stream>>>(call);
}

void launch(const GenericGdn2BackwardCall& call, hipStream_t stream) {
    switch (call.rows) {
        case 1: launchRows<1>(call, stream); break;
        case 2: launchRows<2>(call, stream); break;
        case 4: launchRows<4>(call, stream); break;
        case 8: launchRows<8>(call, stream); break;
        case 16: launchRows<16>(call, stream); break;
        case 32: launchRows<32>(call, stream); break;
        default: launchRows<64>(call, stream); break;
    }
    const dim3 sum_grid(static_cast<unsigned>(std::min(call.batch * call.value_heads, kMaxGrid)),
                        static_cast<unsigned>(std::min(call.sequence, kMaxGrid)));
    genericGdn2BackwardSumKernel<<<sum_grid, generic::kThreads, 0, stream>>>(call);
    FTRAIN_CHECK_HIP(hipGetLastError);
}

}  // namespace

bool GenericGdn2Backward::isApplicable(const Gdn2BackwardProblem& problem) {
    return generic::portsLoadable(problem) && problem.getK() <= generic::kThreads * generic::kMaxRows;
}

GenericGdn2Backward::GenericGdn2Backward(const Gdn2BackwardProblem& problem) {
    call_.q           = problem.getMemory(0);
    call_.k           = problem.getMemory(1);
    call_.v           = problem.getMemory(2);
    call_.g           = problem.getMemory(3);
    call_.b           = problem.getMemory(4);
    call_.w           = problem.getMemory(5);
    call_.grad_output = problem.getMemory(6);
    call_.dq          = problem.getMemory(7);
    call_.dk          = problem.getMemory(8);
    call_.dv          = problem.getMemory(9);
    call_.dg          = problem.getMemory(10);
    call_.db          = problem.getMemory(11);
    call_.dw          = problem.getMemory(12);
    for (std::size_t index = 0; index < 13; ++index) { call_.types[index] = problem.getDataType(index); }
    call_.batch                = problem.getB();
    call_.sequence             = problem.getS();
    call_.heads                = problem.getH();
    call_.value_heads          = problem.getHV();
    call_.key                  = problem.getK();
    call_.value                = problem.getV();
    call_.rows                 = generic::rowsPerThread(problem.getK());
    call_.scale                = problem.getScale();
    call_.tiles                = (call_.value + kColumns - 1) / kColumns;
    call_.stride               = generic::stateStride(generic::product(
        {call_.batch, call_.value_heads, call_.tiles, call_.sequence, call_.key, kColumns, sizeof(float)}));
    call_.chunks               = (call_.sequence + call_.stride - 1) / call_.stride;
    const std::uint64_t states = generic::product(
        {call_.batch, call_.value_heads, call_.tiles, call_.chunks, call_.key, kColumns, sizeof(float)});
    const std::uint64_t partials =
        generic::product({call_.batch, call_.value_heads, call_.tiles, call_.sequence, 4 * call_.key, sizeof(float)});
    workspace_bytes_ = states + partials + sizeof(float) * 4;
}

void GenericGdn2Backward::execute(void* workspace, uint64_t, hipStream_t stream) const {
    GenericGdn2BackwardCall call = call_;
    float* base                  = static_cast<float*>(detail::alignTo16(workspace));
    call.states                  = base;
    const std::uint64_t row_partials =
        generic::product({call.batch, call.value_heads, call.tiles, call.sequence, call.key});
    float* const first = call.states + call.batch * call.value_heads * call.tiles * call.chunks * call.key * kColumns;
    call.dq_partial    = first;
    call.dk_partial    = call.dq_partial + row_partials;
    call.dg_partial    = call.dk_partial + row_partials;
    call.db_partial    = call.dg_partial + row_partials;
    launch(call, stream);
}

}  // namespace gdn
}  // namespace ftrain
