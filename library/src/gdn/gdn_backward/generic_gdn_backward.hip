// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>

#include <hip/hip_runtime.h>

#include "flash_train/error.hpp"
#include "flash_train/gdn/detail.hpp"
#include "flash_train/gdn/gdn_backward.hpp"
#include "flash_train/gdn/gdn_backward/generic_gdn_backward.hpp"
#include "flash_train/gdn/generic_tile.hpp"

namespace ftrain {
namespace gdn {

namespace {

constexpr unsigned kColumns      = generic::kColumns;
constexpr std::uint64_t kMaxGrid = 65535;

// One step of the forward for the block's columns: the state decayed, then corrected towards v by beta.
template<unsigned Rows>
__device__ void advance(float (&state)[Rows][kColumns], std::uint64_t t, std::uint64_t column,
                        const GenericGdnBackwardCall& call, const generic::OperandOffsets& offsets,
                        generic::ColumnSums& sums) {
    const unsigned tid = threadIdx.x;
    const float decay  = expf(generic::loadElement(call.g, offsets.g_base + t * offsets.g_step, call.types[3]));
    const float beta   = generic::loadElement(call.beta, offsets.g_base + t * offsets.g_step, call.types[4]);
    float k[Rows], v[kColumns];
    for (unsigned r = 0; r < Rows; ++r) {
        const std::uint64_t row = tid + generic::kThreads * r;
        k[r] = row < call.key ? generic::loadElement(call.k, offsets.q_base + t * offsets.q_step + row, call.types[1])
                              : 0.0f;
    }
    for (unsigned c = 0; c < kColumns; ++c) {
        v[c] = column + c < call.value
                   ? generic::loadElement(call.v, offsets.v_base + t * offsets.v_step + column + c, call.types[2])
                   : 0.0f;
    }
    float prediction[kColumns];
    for (unsigned c = 0; c < kColumns; ++c) { prediction[c] = 0.0f; }
    for (unsigned r = 0; r < Rows; ++r) {
        for (unsigned c = 0; c < kColumns; ++c) {
            state[r][c]   *= decay;
            prediction[c] += k[r] * state[r][c];
        }
    }
    generic::columnSums(prediction, sums);
    for (unsigned r = 0; r < Rows; ++r) {
        for (unsigned c = 0; c < kColumns; ++c) { state[r][c] += beta * k[r] * (v[c] - prediction[c]); }
    }
}

// A block per (b, hv) and four columns: the forward once more with every stride-th state kept, then the
// sequence backwards with the gradient of the state, each step's state replayed from the kept one before it.
template<unsigned Rows>
__global__ void genericGdnBackwardKernel(GenericGdnBackwardCall call) {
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
                const std::uint64_t row = tid + generic::kThreads * r;
                for (unsigned c = 0; c < kColumns; ++c) {
                    state[r][c] = call.h0 != nullptr && row < call.key && column + c < call.value
                                      ? call.h0[offsets.state + row * call.value + column + c]
                                      : 0.0f;
                }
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
            // The gradient of the state: what the final state takes when the call asks for it.
            float gradient[Rows][kColumns];
            for (unsigned r = 0; r < Rows; ++r) {
                const std::uint64_t row = tid + generic::kThreads * r;
                for (unsigned c = 0; c < kColumns; ++c) {
                    gradient[r][c] = call.dht != nullptr && row < call.key && column + c < call.value
                                         ? call.dht[offsets.state + row * call.value + column + c]
                                         : 0.0f;
                }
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

                // The step's forward quantities: the decayed state and what it predicts of v.
                const float decay =
                    expf(generic::loadElement(call.g, offsets.g_base + t * offsets.g_step, call.types[3]));
                const float beta = generic::loadElement(call.beta, offsets.g_base + t * offsets.g_step, call.types[4]);
                float k[Rows], q[Rows], v[kColumns], d[kColumns];
                for (unsigned r = 0; r < Rows; ++r) {
                    const std::uint64_t row = tid + generic::kThreads * r;
                    k[r]                    = row < call.key
                                                  ? generic::loadElement(call.k, offsets.q_base + t * offsets.q_step + row, call.types[1])
                                                  : 0.0f;
                    q[r]                    = row < call.key
                                                  ? generic::loadElement(call.q, offsets.q_base + t * offsets.q_step + row, call.types[0])
                                                  : 0.0f;
                }
                for (unsigned c = 0; c < kColumns; ++c) {
                    const std::uint64_t index = offsets.v_base + t * offsets.v_step + column + c;
                    v[c] = column + c < call.value ? generic::loadElement(call.v, index, call.types[2]) : 0.0f;
                    d[c] =
                        column + c < call.value ? generic::loadElement(call.grad_output, index, call.types[5]) : 0.0f;
                }
                float decayed[Rows][kColumns], prediction[kColumns];
                for (unsigned c = 0; c < kColumns; ++c) { prediction[c] = 0.0f; }
                for (unsigned r = 0; r < Rows; ++r) {
                    for (unsigned c = 0; c < kColumns; ++c) {
                        decayed[r][c]  = state[r][c] * decay;
                        prediction[c] += k[r] * decayed[r][c];
                    }
                }
                generic::columnSums(prediction, sums);
                // The gradient into the state after the step: what the output takes, plus what the later
                // steps take; its column sums against k give dv, dbeta and the correction's share.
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
                    float sum_q = 0.0f, sum_k = 0.0f;
                    for (unsigned c = 0; c < kColumns; ++c) {
                        sum_q += d[c] * (decayed[r][c] + beta * k[r] * (v[c] - prediction[c]));
                        sum_k += beta * (into[r][c] * (v[c] - prediction[c]) - kd[c] * decayed[r][c]);
                    }
                    call.dq_partial[base] = call.scale * sum_q;
                    call.dk_partial[base] = sum_k;
                }
                float sum_beta = 0.0f, dg = 0.0f;
                for (unsigned c = 0; c < kColumns; ++c) {
                    sum_beta += kd[c] * (v[c] - prediction[c]);
                    if (column + c < call.value) {
                        generic::storeElement(
                            call.dv, offsets.v_base + t * offsets.v_step + column + c, call.types[10], beta * kd[c]);
                    }
                }
                // dg sums against the decayed state, which is the decay's derivative.
                for (unsigned r = 0; r < Rows; ++r) {
                    for (unsigned c = 0; c < kColumns; ++c) {
                        dg             += (into[r][c] - beta * k[r] * kd[c]) * decayed[r][c];
                        gradient[r][c]  = decay * (into[r][c] - beta * k[r] * kd[c]);
                    }
                }
                float one[1] = {dg};
                generic::columnSums(one, sums);
                if (tid == 0) {
                    call.dbeta_partial[slot * call.sequence + t] = sum_beta;
                    call.dg_partial[slot * call.sequence + t]    = one[0];
                }
            }
            if (call.dh0 != nullptr) {
                for (unsigned r = 0; r < Rows; ++r) {
                    const std::uint64_t row = tid + generic::kThreads * r;
                    for (unsigned c = 0; c < kColumns; ++c) {
                        if (row < call.key && column + c < call.value) {
                            call.dh0[offsets.state + row * call.value + column + c] = gradient[r][c];
                        }
                    }
                }
            }
        }
    }
}

// A block per (b, hv) and token: dq and dk, which every head of v sharing q's head adds to, summed over those
// heads of v and the tiles by the first of them; dg and dbeta, each head of v's own, over the tiles.
__global__ void genericGdnBackwardSumKernel(GenericGdnBackwardCall call) {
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
                    const std::uint64_t index = offsets.q_base + t * offsets.q_step + row;
                    generic::storeElement(call.dq, index, call.types[8], sum_q);
                    generic::storeElement(call.dk, index, call.types[9], sum_k);
                }
            }
            if (tid == 0) {
                float sum_beta = 0.0f, sum_g = 0.0f;
                for (std::uint64_t tile = 0; tile < call.tiles; ++tile) {
                    const std::uint64_t base  = (bh * call.tiles + tile) * call.sequence + t;
                    sum_beta                 += call.dbeta_partial[base];
                    sum_g                    += call.dg_partial[base];
                }
                const std::uint64_t index = offsets.g_base + t * offsets.g_step;
                generic::storeElement(call.dg, index, call.types[11], sum_g);
                generic::storeElement(call.dbeta, index, call.types[12], sum_beta);
            }
        }
    }
}

template<unsigned Rows>
void launchRows(const GenericGdnBackwardCall& call, hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(std::min(call.batch * call.value_heads, kMaxGrid)),
                    static_cast<unsigned>(std::min(call.tiles, kMaxGrid)));
    genericGdnBackwardKernel<Rows><<<grid, generic::kThreads, 0, stream>>>(call);
}

void launch(const GenericGdnBackwardCall& call, hipStream_t stream) {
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
    genericGdnBackwardSumKernel<<<sum_grid, generic::kThreads, 0, stream>>>(call);
    FTRAIN_CHECK_HIP(hipGetLastError);
}

}  // namespace

bool GenericGdnBackward::isApplicable(const GdnBackwardProblem& problem) {
    return generic::portsLoadable(problem) && problem.getK() <= generic::kThreads * generic::kMaxRows;
}

GenericGdnBackward::GenericGdnBackward(const GdnBackwardProblem& problem) {
    call_.q           = problem.getMemory(0);
    call_.k           = problem.getMemory(1);
    call_.v           = problem.getMemory(2);
    call_.g           = problem.getMemory(3);
    call_.beta        = problem.getMemory(4);
    call_.grad_output = problem.getMemory(5);
    call_.h0          = problem.hasState(6) ? static_cast<const float*>(problem.getMemory(6)) : nullptr;
    call_.dht         = problem.hasState(7) ? static_cast<const float*>(problem.getMemory(7)) : nullptr;
    call_.dq          = problem.getMemory(8);
    call_.dk          = problem.getMemory(9);
    call_.dv          = problem.getMemory(10);
    call_.dg          = static_cast<float*>(problem.getMemory(11));
    call_.dbeta       = static_cast<float*>(problem.getMemory(12));
    call_.dh0         = problem.hasState(13) ? static_cast<float*>(problem.getMemory(13)) : nullptr;
    for (std::size_t index = 0; index < 14; ++index) { call_.types[index] = problem.getDataType(index); }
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
    const std::uint64_t partials = generic::product(
        {call_.batch, call_.value_heads, call_.tiles, call_.sequence, 2 * call_.key + 2, sizeof(float)});
    workspace_bytes_ = states + partials + sizeof(float) * 4;
}

void GenericGdnBackward::execute(void* workspace, uint64_t, hipStream_t stream) const {
    GenericGdnBackwardCall call = call_;
    float* base                 = static_cast<float*>(detail::alignTo16(workspace));
    call.states                 = base;
    const std::uint64_t row_partials =
        generic::product({call.batch, call.value_heads, call.tiles, call.sequence, call.key});
    call.dq_partial    = call.states + call.batch * call.value_heads * call.tiles * call.chunks * call.key * kColumns;
    call.dk_partial    = call.dq_partial + row_partials;
    call.dbeta_partial = call.dk_partial + row_partials;
    call.dg_partial    = call.dbeta_partial + call.batch * call.value_heads * call.tiles * call.sequence;
    launch(call, stream);
}

}  // namespace gdn
}  // namespace ftrain
