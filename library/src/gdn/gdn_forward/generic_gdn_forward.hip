// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>

#include <hip/hip_runtime.h>

#include "flash_train/error.hpp"
#include "flash_train/gdn/gdn_forward.hpp"
#include "flash_train/gdn/gdn_forward/generic_gdn_forward.hpp"
#include "flash_train/gdn/generic_tile.hpp"

namespace ftrain {
namespace gdn {

namespace {

constexpr unsigned kColumns      = generic::kColumns;
constexpr std::uint64_t kMaxGrid = 65535;

// A block per (b, hv) and four columns of the state: the state from h0 or zero, each step's decay, prediction,
// correction and output, the end written to ht when the call asks for it.
template<unsigned Rows>
__global__ void genericGdnForwardKernel(GenericGdnForwardCall call) {
    __shared__ generic::ColumnSums sums;
    const unsigned tid        = threadIdx.x;
    const std::uint64_t tiles = (call.value + kColumns - 1) / kColumns;
    for (std::uint64_t bh = blockIdx.x; bh < call.batch * call.value_heads; bh += gridDim.x) {
        const generic::OperandOffsets offsets =
            generic::operandOffsets(bh, call.sequence, call.heads, call.value_heads, call.key, call.value);
        for (std::uint64_t tile = blockIdx.y; tile < tiles; tile += gridDim.y) {
            const std::uint64_t column = tile * kColumns;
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
                const float decay =
                    expf(generic::loadElement(call.g, offsets.g_base + t * offsets.g_step, call.types[3]));
                const float beta = generic::loadElement(call.beta, offsets.g_base + t * offsets.g_step, call.types[4]);
                float k[Rows], q[Rows], v[kColumns];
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
                    v[c] = column + c < call.value
                               ? generic::loadElement(
                                     call.v, offsets.v_base + t * offsets.v_step + column + c, call.types[2])
                               : 0.0f;
                }
                // The decayed state predicts v: each column the dot of k with it.
                float prediction[kColumns];
                for (unsigned c = 0; c < kColumns; ++c) { prediction[c] = 0.0f; }
                for (unsigned r = 0; r < Rows; ++r) {
                    for (unsigned c = 0; c < kColumns; ++c) {
                        state[r][c]   *= decay;
                        prediction[c] += k[r] * state[r][c];
                    }
                }
                generic::columnSums(prediction, sums);
                // The correction towards v, then the output: each column the dot of q with the state.
                float output[kColumns];
                for (unsigned c = 0; c < kColumns; ++c) { output[c] = 0.0f; }
                for (unsigned r = 0; r < Rows; ++r) {
                    for (unsigned c = 0; c < kColumns; ++c) {
                        state[r][c] += beta * k[r] * (v[c] - prediction[c]);
                        output[c]   += q[r] * state[r][c];
                    }
                }
                generic::columnSums(output, sums);
                if (tid == 0) {
                    for (unsigned c = 0; c < kColumns; ++c) {
                        if (column + c < call.value) {
                            generic::storeElement(call.out,
                                                  offsets.v_base + t * offsets.v_step + column + c,
                                                  call.types[6],
                                                  call.scale * output[c]);
                        }
                    }
                }
            }
            if (call.ht != nullptr) {
                for (unsigned r = 0; r < Rows; ++r) {
                    const std::uint64_t row = tid + generic::kThreads * r;
                    for (unsigned c = 0; c < kColumns; ++c) {
                        if (row < call.key && column + c < call.value) {
                            call.ht[offsets.state + row * call.value + column + c] = state[r][c];
                        }
                    }
                }
            }
        }
    }
}

template<unsigned Rows>
void launchRows(const GenericGdnForwardCall& call, hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(std::min(call.batch * call.value_heads, kMaxGrid)),
                    static_cast<unsigned>(std::min((call.value + kColumns - 1) / kColumns, kMaxGrid)));
    genericGdnForwardKernel<Rows><<<grid, generic::kThreads, 0, stream>>>(call);
}

void launch(const GenericGdnForwardCall& call, hipStream_t stream) {
    switch (call.rows) {
        case 1: launchRows<1>(call, stream); break;
        case 2: launchRows<2>(call, stream); break;
        case 4: launchRows<4>(call, stream); break;
        case 8: launchRows<8>(call, stream); break;
        case 16: launchRows<16>(call, stream); break;
        case 32: launchRows<32>(call, stream); break;
        default: launchRows<64>(call, stream); break;
    }
    FTRAIN_CHECK_HIP(hipGetLastError);
}

}  // namespace

bool GenericGdnForward::isApplicable(const GdnForwardProblem& problem) {
    return generic::portsLoadable(problem) && problem.getK() <= generic::kThreads * generic::kMaxRows;
}

GenericGdnForward::GenericGdnForward(const GdnForwardProblem& problem) {
    call_.q    = problem.getMemory(0);
    call_.k    = problem.getMemory(1);
    call_.v    = problem.getMemory(2);
    call_.g    = problem.getMemory(3);
    call_.beta = problem.getMemory(4);
    call_.h0   = problem.hasState(5) ? static_cast<const float*>(problem.getMemory(5)) : nullptr;
    call_.out  = problem.getMemory(6);
    call_.ht   = problem.hasState(7) ? static_cast<float*>(problem.getMemory(7)) : nullptr;
    for (std::size_t index = 0; index < 8; ++index) { call_.types[index] = problem.getDataType(index); }
    call_.batch       = problem.getB();
    call_.sequence    = problem.getS();
    call_.heads       = problem.getH();
    call_.value_heads = problem.getHV();
    call_.key         = problem.getK();
    call_.value       = problem.getV();
    call_.rows        = generic::rowsPerThread(problem.getK());
    call_.scale       = problem.getScale();
}

void GenericGdnForward::execute(void*, uint64_t, hipStream_t stream) const { launch(call_, stream); }

}  // namespace gdn
}  // namespace ftrain
