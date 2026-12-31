// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Chunked/WY GDN forward.  Shares the shape struct fields with
// FlashTrainGDNShape but is declared independently so the chunked engine can be
// built and tested without linking the recurrent kernels.
typedef struct FlashTrainGDNChunkShape {
    int B;
    int S;
    int H;
    int HV;
    int K;
    int V;
    int chunk_size;  // 0 selects the default (32)
} FlashTrainGDNChunkShape;

enum FlashTrainGDNChunkStatus {
    FLASH_TRAIN_GDN_CHUNK_SUCCESS                = 0,
    FLASH_TRAIN_GDN_CHUNK_INVALID_POINTER        = 1,
    FLASH_TRAIN_GDN_CHUNK_UNSUPPORTED_CONTRACT   = 2,
    FLASH_TRAIN_GDN_CHUNK_INSUFFICIENT_WORKSPACE = 4,
    FLASH_TRAIN_GDN_CHUNK_HIP_ERROR              = 5,
};

enum FlashTrainGDNChunkForwardRoute {
    FLASH_TRAIN_GDN_CHUNK_ROUTE_NONE  = 0,
    FLASH_TRAIN_GDN_CHUNK_ROUTE_FUSED = 1,
};

// Returns 1 when the fused engine covers this shape, 0 otherwise.
int flash_train_gdn_chunk_supported(FlashTrainGDNChunkShape shape);

int flash_train_gdn_chunk_fp32_forward_launch(const float* q, const float* k, const float* v, const float* g,
                                              const float* beta, const float* initial_state, float* output,
                                              float* final_state, float* chunk_states, FlashTrainGDNChunkShape shape,
                                              float scale, void* stream);

int flash_train_gdn_chunk_bf16_forward_launch(const uint16_t* q, const uint16_t* k, const uint16_t* v, const float* g,
                                              const float* beta, const float* initial_state, uint16_t* output,
                                              float* final_state, float* chunk_states, FlashTrainGDNChunkShape shape,
                                              float scale, void* stream);

#ifdef __cplusplus
}
#endif
