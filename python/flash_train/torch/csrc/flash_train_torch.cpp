// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/flash_train.h"

#include <array>
#include <climits>
#include <cmath>
#include <ATen/hip/EmptyTensor.h>
#include <ATen/hip/HIPContextLight.h>
#include <ATen/MemoryOverlap.h>
#include <torch/extension.h>
#include <pybind11/stl.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <c10/hip/HIPStream.h>

#include <cstdint>
#include <functional>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <initializer_list>
#include <optional>
#include <utility>
#include <vector>

#include "kda_bridge.h"

namespace flash_train_torch {

// Defined in flash_train_torch_capi.cpp. Plain pointer and integer types keep
// Torch's CUDA-compat headers separate from the HIP runtime headers.
std::uint8_t numericTypeCodeFp32();
std::uint8_t numericTypeCodeFp16();
std::uint8_t numericTypeCodeBf16();
std::uint8_t numericTypeCodeInt32();

unsigned char callSparseIndexerPredict(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                       std::uint8_t q_type, const void* k_data, const std::int64_t* k_dims,
                                       std::uint8_t k_rank, std::uint8_t k_type, const void* w_data,
                                       const std::int64_t* w_dims, std::uint8_t w_rank, std::uint8_t w_type,
                                       const void* topk_indices_data, const std::int64_t* topk_indices_dims,
                                       std::uint8_t topk_indices_rank, const void* predict_data,
                                       const std::int64_t* predict_dims, std::uint8_t predict_rank, double sm_scale,
                                       bool topk_indices_global, void* workspace, std::uint64_t workspace_bytes,
                                       void* stream, std::uint8_t compute_type);

unsigned char querySparseIndexerPredict(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                        std::uint8_t q_type, const void* k_data, const std::int64_t* k_dims,
                                        std::uint8_t k_rank, std::uint8_t k_type, const void* w_data,
                                        const std::int64_t* w_dims, std::uint8_t w_rank, std::uint8_t w_type,
                                        const void* topk_indices_data, const std::int64_t* topk_indices_dims,
                                        std::uint8_t topk_indices_rank, const void* predict_data,
                                        const std::int64_t* predict_dims, std::uint8_t predict_rank, double sm_scale,
                                        bool topk_indices_global, std::uint64_t* workspace_bytes,
                                        std::uint8_t compute_type);

unsigned char callIndexerFwd(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank, std::uint8_t q_type,
                             const void* k_data, const std::int64_t* k_dims, std::uint8_t k_rank, std::uint8_t k_type,
                             const void* w_data, const std::int64_t* w_dims, std::uint8_t w_rank, std::uint8_t w_type,
                             const void* scores_data, const std::int64_t* scores_dims, std::uint8_t scores_rank,
                             int64_t ratio, double sm_scale, void* workspace, std::uint64_t workspace_bytes,
                             void* stream, std::uint8_t compute_type);

unsigned char queryIndexerFwd(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank, std::uint8_t q_type,
                              const void* k_data, const std::int64_t* k_dims, std::uint8_t k_rank, std::uint8_t k_type,
                              const void* w_data, const std::int64_t* w_dims, std::uint8_t w_rank, std::uint8_t w_type,
                              const void* scores_data, const std::int64_t* scores_dims, std::uint8_t scores_rank,
                              int64_t ratio, double sm_scale, std::uint64_t* workspace_bytes,
                              std::uint8_t compute_type);

unsigned char callIndexerFwdThd(
    const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank, std::uint8_t q_type, const void* k_data,
    const std::int64_t* k_dims, std::uint8_t k_rank, std::uint8_t k_type, const void* w_data,
    const std::int64_t* w_dims, std::uint8_t w_rank, std::uint8_t w_type, const void* cu_seqlens_q_data,
    const std::int64_t* cu_seqlens_q_dims, std::uint8_t cu_seqlens_q_rank, const void* cu_seqlens_kv_data,
    const std::int64_t* cu_seqlens_kv_dims, std::uint8_t cu_seqlens_kv_rank, const void* q_causal_offsets_data,
    const std::int64_t* q_causal_offsets_dims, std::uint8_t q_causal_offsets_rank, const void* scores_data,
    const std::int64_t* scores_dims, std::uint8_t scores_rank, int64_t ratio, double sm_scale, int64_t max_seqlen_kv,
    void* workspace, std::uint64_t workspace_bytes, void* stream, std::uint8_t compute_type);

unsigned char queryIndexerFwdThd(
    const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank, std::uint8_t q_type, const void* k_data,
    const std::int64_t* k_dims, std::uint8_t k_rank, std::uint8_t k_type, const void* w_data,
    const std::int64_t* w_dims, std::uint8_t w_rank, std::uint8_t w_type, const void* cu_seqlens_q_data,
    const std::int64_t* cu_seqlens_q_dims, std::uint8_t cu_seqlens_q_rank, const void* cu_seqlens_kv_data,
    const std::int64_t* cu_seqlens_kv_dims, std::uint8_t cu_seqlens_kv_rank, const void* q_causal_offsets_data,
    const std::int64_t* q_causal_offsets_dims, std::uint8_t q_causal_offsets_rank, const void* scores_data,
    const std::int64_t* scores_dims, std::uint8_t scores_rank, int64_t ratio, double sm_scale, int64_t max_seqlen_kv,
    std::uint64_t* workspace_bytes, std::uint8_t compute_type);

unsigned char callDenseIndexerScore(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                    std::uint8_t q_type, const void* k_data, const std::int64_t* k_dims,
                                    std::uint8_t k_rank, std::uint8_t k_type, const void* w_data,
                                    const std::int64_t* w_dims, std::uint8_t w_rank, std::uint8_t w_type,
                                    const void* out_data, const std::int64_t* out_dims, std::uint8_t out_rank,
                                    const void* denom_data, const std::int64_t* denom_dims, std::uint8_t denom_rank,
                                    int64_t ratio, double sm_scale, void* workspace, std::uint64_t workspace_bytes,
                                    void* stream, std::uint8_t compute_type);

unsigned char queryDenseIndexerScore(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                     std::uint8_t q_type, const void* k_data, const std::int64_t* k_dims,
                                     std::uint8_t k_rank, std::uint8_t k_type, const void* w_data,
                                     const std::int64_t* w_dims, std::uint8_t w_rank, std::uint8_t w_type,
                                     const void* out_data, const std::int64_t* out_dims, std::uint8_t out_rank,
                                     const void* denom_data, const std::int64_t* denom_dims, std::uint8_t denom_rank,
                                     int64_t ratio, double sm_scale, std::uint64_t* workspace_bytes,
                                     std::uint8_t compute_type);

unsigned char callDenseIndexerScoreThd(
    const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank, std::uint8_t q_type, const void* k_data,
    const std::int64_t* k_dims, std::uint8_t k_rank, std::uint8_t k_type, const void* w_data,
    const std::int64_t* w_dims, std::uint8_t w_rank, std::uint8_t w_type, const void* cu_seqlens_q_data,
    const std::int64_t* cu_seqlens_q_dims, std::uint8_t cu_seqlens_q_rank, const void* cu_seqlens_kv_data,
    const std::int64_t* cu_seqlens_kv_dims, std::uint8_t cu_seqlens_kv_rank, const void* q_causal_offsets_data,
    const std::int64_t* q_causal_offsets_dims, std::uint8_t q_causal_offsets_rank, const void* out_data,
    const std::int64_t* out_dims, std::uint8_t out_rank, const void* denom_data, const std::int64_t* denom_dims,
    std::uint8_t denom_rank, int64_t ratio, double sm_scale, int64_t max_seqlen_kv, void* workspace,
    std::uint64_t workspace_bytes, void* stream, std::uint8_t compute_type);

unsigned char queryDenseIndexerScoreThd(
    const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank, std::uint8_t q_type, const void* k_data,
    const std::int64_t* k_dims, std::uint8_t k_rank, std::uint8_t k_type, const void* w_data,
    const std::int64_t* w_dims, std::uint8_t w_rank, std::uint8_t w_type, const void* cu_seqlens_q_data,
    const std::int64_t* cu_seqlens_q_dims, std::uint8_t cu_seqlens_q_rank, const void* cu_seqlens_kv_data,
    const std::int64_t* cu_seqlens_kv_dims, std::uint8_t cu_seqlens_kv_rank, const void* q_causal_offsets_data,
    const std::int64_t* q_causal_offsets_dims, std::uint8_t q_causal_offsets_rank, const void* out_data,
    const std::int64_t* out_dims, std::uint8_t out_rank, const void* denom_data, const std::int64_t* denom_dims,
    std::uint8_t denom_rank, int64_t ratio, double sm_scale, int64_t max_seqlen_kv, std::uint64_t* workspace_bytes,
    std::uint8_t compute_type);

unsigned char callSparseAttnFwd(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                std::uint8_t q_type, const void* kv_data, const std::int64_t* kv_dims,
                                std::uint8_t kv_rank, std::uint8_t kv_type, const void* attn_sink_data,
                                const std::int64_t* attn_sink_dims, std::uint8_t attn_sink_rank,
                                const void* topk_indices_data, const std::int64_t* topk_indices_dims,
                                std::uint8_t topk_indices_rank, const void* topk_length_data,
                                const std::int64_t* topk_length_dims, std::uint8_t topk_length_rank,
                                const void* out_data, const std::int64_t* out_dims, std::uint8_t out_rank,
                                std::uint8_t out_type, const void* lse_data, const std::int64_t* lse_dims,
                                std::uint8_t lse_rank, double softmax_scale, void* workspace,
                                std::uint64_t workspace_bytes, void* stream, std::uint8_t compute_type);

unsigned char querySparseAttnFwd(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                 std::uint8_t q_type, const void* kv_data, const std::int64_t* kv_dims,
                                 std::uint8_t kv_rank, std::uint8_t kv_type, const void* attn_sink_data,
                                 const std::int64_t* attn_sink_dims, std::uint8_t attn_sink_rank,
                                 const void* topk_indices_data, const std::int64_t* topk_indices_dims,
                                 std::uint8_t topk_indices_rank, const void* topk_length_data,
                                 const std::int64_t* topk_length_dims, std::uint8_t topk_length_rank,
                                 const void* out_data, const std::int64_t* out_dims, std::uint8_t out_rank,
                                 std::uint8_t out_type, const void* lse_data, const std::int64_t* lse_dims,
                                 std::uint8_t lse_rank, double softmax_scale, std::uint64_t* workspace_bytes,
                                 std::uint8_t compute_type);

unsigned char callSparseAttnFwdIndexer(
    const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank, std::uint8_t q_type, const void* kv_data,
    const std::int64_t* kv_dims, std::uint8_t kv_rank, std::uint8_t kv_type, const void* attn_sink_data,
    const std::int64_t* attn_sink_dims, std::uint8_t attn_sink_rank, const void* topk_indices_data,
    const std::int64_t* topk_indices_dims, std::uint8_t topk_indices_rank, const void* topk_length_data,
    const std::int64_t* topk_length_dims, std::uint8_t topk_length_rank, const void* out_data,
    const std::int64_t* out_dims, std::uint8_t out_rank, std::uint8_t out_type, const void* max_logits_data,
    const std::int64_t* max_logits_dims, std::uint8_t max_logits_rank, const void* lse_data,
    const std::int64_t* lse_dims, std::uint8_t lse_rank, const void* lse_indexer_data,
    const std::int64_t* lse_indexer_dims, std::uint8_t lse_indexer_rank, double softmax_scale, int64_t indexer_topk,
    void* workspace, std::uint64_t workspace_bytes, void* stream, std::uint8_t compute_type);

unsigned char querySparseAttnFwdIndexer(
    const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank, std::uint8_t q_type, const void* kv_data,
    const std::int64_t* kv_dims, std::uint8_t kv_rank, std::uint8_t kv_type, const void* attn_sink_data,
    const std::int64_t* attn_sink_dims, std::uint8_t attn_sink_rank, const void* topk_indices_data,
    const std::int64_t* topk_indices_dims, std::uint8_t topk_indices_rank, const void* topk_length_data,
    const std::int64_t* topk_length_dims, std::uint8_t topk_length_rank, const void* out_data,
    const std::int64_t* out_dims, std::uint8_t out_rank, std::uint8_t out_type, const void* max_logits_data,
    const std::int64_t* max_logits_dims, std::uint8_t max_logits_rank, const void* lse_data,
    const std::int64_t* lse_dims, std::uint8_t lse_rank, const void* lse_indexer_data,
    const std::int64_t* lse_indexer_dims, std::uint8_t lse_indexer_rank, double softmax_scale, int64_t indexer_topk,
    std::uint64_t* workspace_bytes, std::uint8_t compute_type);

unsigned char callSparseAttnBwd(
    const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank, std::uint8_t q_type, const void* kv_data,
    const std::int64_t* kv_dims, std::uint8_t kv_rank, std::uint8_t kv_type, const void* out_data,
    const std::int64_t* out_dims, std::uint8_t out_rank, std::uint8_t out_type, const void* dout_data,
    const std::int64_t* dout_dims, std::uint8_t dout_rank, std::uint8_t dout_type, const void* lse_data,
    const std::int64_t* lse_dims, std::uint8_t lse_rank, const void* attn_sink_data, const std::int64_t* attn_sink_dims,
    std::uint8_t attn_sink_rank, const void* topk_indices_data, const std::int64_t* topk_indices_dims,
    std::uint8_t topk_indices_rank, const void* topk_length_data, const std::int64_t* topk_length_dims,
    std::uint8_t topk_length_rank, const void* dq_data, const std::int64_t* dq_dims, std::uint8_t dq_rank,
    std::uint8_t dq_type, const void* dkv_data, const std::int64_t* dkv_dims, std::uint8_t dkv_rank,
    std::uint8_t dkv_type, const void* dsink_data, const std::int64_t* dsink_dims, std::uint8_t dsink_rank,
    double softmax_scale, void* workspace, std::uint64_t workspace_bytes, void* stream, std::uint8_t compute_type);

unsigned char querySparseAttnBwd(
    const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank, std::uint8_t q_type, const void* kv_data,
    const std::int64_t* kv_dims, std::uint8_t kv_rank, std::uint8_t kv_type, const void* out_data,
    const std::int64_t* out_dims, std::uint8_t out_rank, std::uint8_t out_type, const void* dout_data,
    const std::int64_t* dout_dims, std::uint8_t dout_rank, std::uint8_t dout_type, const void* lse_data,
    const std::int64_t* lse_dims, std::uint8_t lse_rank, const void* attn_sink_data, const std::int64_t* attn_sink_dims,
    std::uint8_t attn_sink_rank, const void* topk_indices_data, const std::int64_t* topk_indices_dims,
    std::uint8_t topk_indices_rank, const void* topk_length_data, const std::int64_t* topk_length_dims,
    std::uint8_t topk_length_rank, const void* dq_data, const std::int64_t* dq_dims, std::uint8_t dq_rank,
    std::uint8_t dq_type, const void* dkv_data, const std::int64_t* dkv_dims, std::uint8_t dkv_rank,
    std::uint8_t dkv_type, const void* dsink_data, const std::int64_t* dsink_dims, std::uint8_t dsink_rank,
    double softmax_scale, std::uint64_t* workspace_bytes, std::uint8_t compute_type);

unsigned char callDenseAttnScore(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                 std::uint8_t q_type, const void* k_data, const std::int64_t* k_dims,
                                 std::uint8_t k_rank, std::uint8_t k_type, const void* lse_data,
                                 const std::int64_t* lse_dims, std::uint8_t lse_rank, const void* out_data,
                                 const std::int64_t* out_dims, std::uint8_t out_rank, const void* denom_data,
                                 const std::int64_t* denom_dims, std::uint8_t denom_rank, int64_t ratio,
                                 double softmax_scale, void* workspace, std::uint64_t workspace_bytes, void* stream,
                                 std::uint8_t compute_type);

unsigned char queryDenseAttnScore(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                  std::uint8_t q_type, const void* k_data, const std::int64_t* k_dims,
                                  std::uint8_t k_rank, std::uint8_t k_type, const void* lse_data,
                                  const std::int64_t* lse_dims, std::uint8_t lse_rank, const void* out_data,
                                  const std::int64_t* out_dims, std::uint8_t out_rank, const void* denom_data,
                                  const std::int64_t* denom_dims, std::uint8_t denom_rank, int64_t ratio,
                                  double softmax_scale, std::uint64_t* workspace_bytes, std::uint8_t compute_type);

unsigned char callDenseAttnScoreThd(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                    std::uint8_t q_type, const void* k_data, const std::int64_t* k_dims,
                                    std::uint8_t k_rank, std::uint8_t k_type, const void* lse_data,
                                    const std::int64_t* lse_dims, std::uint8_t lse_rank, const void* cu_seqlens_q_data,
                                    const std::int64_t* cu_seqlens_q_dims, std::uint8_t cu_seqlens_q_rank,
                                    const void* cu_seqlens_kv_data, const std::int64_t* cu_seqlens_kv_dims,
                                    std::uint8_t cu_seqlens_kv_rank, const void* q_causal_offsets_data,
                                    const std::int64_t* q_causal_offsets_dims, std::uint8_t q_causal_offsets_rank,
                                    const void* out_data, const std::int64_t* out_dims, std::uint8_t out_rank,
                                    const void* denom_data, const std::int64_t* denom_dims, std::uint8_t denom_rank,
                                    int64_t ratio, double softmax_scale, int64_t max_seqlen_kv, void* workspace,
                                    std::uint64_t workspace_bytes, void* stream, std::uint8_t compute_type);

unsigned char queryDenseAttnScoreThd(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                     std::uint8_t q_type, const void* k_data, const std::int64_t* k_dims,
                                     std::uint8_t k_rank, std::uint8_t k_type, const void* lse_data,
                                     const std::int64_t* lse_dims, std::uint8_t lse_rank, const void* cu_seqlens_q_data,
                                     const std::int64_t* cu_seqlens_q_dims, std::uint8_t cu_seqlens_q_rank,
                                     const void* cu_seqlens_kv_data, const std::int64_t* cu_seqlens_kv_dims,
                                     std::uint8_t cu_seqlens_kv_rank, const void* q_causal_offsets_data,
                                     const std::int64_t* q_causal_offsets_dims, std::uint8_t q_causal_offsets_rank,
                                     const void* out_data, const std::int64_t* out_dims, std::uint8_t out_rank,
                                     const void* denom_data, const std::int64_t* denom_dims, std::uint8_t denom_rank,
                                     int64_t ratio, double softmax_scale, int64_t max_seqlen_kv,
                                     std::uint64_t* workspace_bytes, std::uint8_t compute_type);

unsigned char callSparseAttnTarget(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                   std::uint8_t q_type, const void* k_data, const std::int64_t* k_dims,
                                   std::uint8_t k_rank, std::uint8_t k_type, const void* lse_data,
                                   const std::int64_t* lse_dims, std::uint8_t lse_rank, const void* topk_indices_data,
                                   const std::int64_t* topk_indices_dims, std::uint8_t topk_indices_rank,
                                   const void* target_data, const std::int64_t* target_dims, std::uint8_t target_rank,
                                   double softmax_scale, bool topk_indices_global, void* workspace,
                                   std::uint64_t workspace_bytes, void* stream, std::uint8_t compute_type);

unsigned char querySparseAttnTarget(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                    std::uint8_t q_type, const void* k_data, const std::int64_t* k_dims,
                                    std::uint8_t k_rank, std::uint8_t k_type, const void* lse_data,
                                    const std::int64_t* lse_dims, std::uint8_t lse_rank, const void* topk_indices_data,
                                    const std::int64_t* topk_indices_dims, std::uint8_t topk_indices_rank,
                                    const void* target_data, const std::int64_t* target_dims, std::uint8_t target_rank,
                                    double softmax_scale, bool topk_indices_global, std::uint64_t* workspace_bytes,
                                    std::uint8_t compute_type);

unsigned char callFp32IndexerTopK(const void* input_values_data, const std::int64_t* input_values_dims,
                                  std::uint8_t input_values_rank, const void* seq_lens_data,
                                  const std::int64_t* seq_lens_dims, std::uint8_t seq_lens_rank,
                                  const void* out_indices_data, const std::int64_t* out_indices_dims,
                                  std::uint8_t out_indices_rank, const void* out_values_data,
                                  const std::int64_t* out_values_dims, std::uint8_t out_values_rank, int64_t top_k,
                                  int64_t next_n, bool order_values, void* workspace, std::uint64_t workspace_bytes, void* stream);

unsigned char callFp32IndexerTopKThd(const void* input_values_data, const std::int64_t* input_values_dims,
                                     std::uint8_t input_values_rank, const void* cu_seqlens_q_data,
                                     const std::int64_t* cu_seqlens_q_dims, std::uint8_t cu_seqlens_q_rank,
                                     const void* cu_seqlens_kv_data, const std::int64_t* cu_seqlens_kv_dims,
                                     std::uint8_t cu_seqlens_kv_rank, const void* q_causal_offsets_data,
                                     const std::int64_t* q_causal_offsets_dims, std::uint8_t q_causal_offsets_rank,
                                     const void* out_indices_data, const std::int64_t* out_indices_dims,
                                     std::uint8_t out_indices_rank, const void* out_values_data,
                                     const std::int64_t* out_values_dims, std::uint8_t out_values_rank, int64_t ratio,
                                     int64_t top_k, bool order_values, void* workspace,
                                     std::uint64_t workspace_bytes, void* stream);

unsigned char callInt32Compactify(const void* indices_data, const std::int64_t* indices_dims, std::uint8_t indices_rank,
                                  const void* output_data, const std::int64_t* output_dims, std::uint8_t output_rank,
                                  const void* topk_length_data, const std::int64_t* topk_length_dims,
                                  std::uint8_t topk_length_rank, void* stream);

unsigned char callIndexerBwdSparse(
    const void* index_q_data, const std::int64_t* index_q_dims, std::uint8_t index_q_rank, std::uint8_t index_q_type,
    const void* weights_data, const std::int64_t* weights_dims, std::uint8_t weights_rank, std::uint8_t weights_type,
    const void* index_k_data, const std::int64_t* index_k_dims, std::uint8_t index_k_rank, std::uint8_t index_k_type,
    const void* attn_score_data, const std::int64_t* attn_score_dims, std::uint8_t attn_score_rank,
    const void* index_score_data, const std::int64_t* index_score_dims, std::uint8_t index_score_rank,
    const void* topk_indices_data, const std::int64_t* topk_indices_dims, std::uint8_t topk_indices_rank,
    const void* grad_attn_score_data, const std::int64_t* grad_attn_score_dims, std::uint8_t grad_attn_score_rank,
    const void* dq_data, const std::int64_t* dq_dims, std::uint8_t dq_rank, std::uint8_t dq_type, const void* dw_data,
    const std::int64_t* dw_dims, std::uint8_t dw_rank, std::uint8_t dw_type, const void* dk_data,
    const std::int64_t* dk_dims, std::uint8_t dk_rank, std::uint8_t dk_type, double sm_scale, double loss_coeff,
    double grad_loss, bool topk_indices_global, void* workspace, std::uint64_t workspace_bytes, void* stream,
    const void* grad_loss_data, std::uint8_t compute_type);

unsigned char queryIndexerBwdSparse(
    const void* index_q_data, const std::int64_t* index_q_dims, std::uint8_t index_q_rank, std::uint8_t index_q_type,
    const void* weights_data, const std::int64_t* weights_dims, std::uint8_t weights_rank, std::uint8_t weights_type,
    const void* index_k_data, const std::int64_t* index_k_dims, std::uint8_t index_k_rank, std::uint8_t index_k_type,
    const void* attn_score_data, const std::int64_t* attn_score_dims, std::uint8_t attn_score_rank,
    const void* index_score_data, const std::int64_t* index_score_dims, std::uint8_t index_score_rank,
    const void* topk_indices_data, const std::int64_t* topk_indices_dims, std::uint8_t topk_indices_rank,
    const void* grad_attn_score_data, const std::int64_t* grad_attn_score_dims, std::uint8_t grad_attn_score_rank,
    const void* dq_data, const std::int64_t* dq_dims, std::uint8_t dq_rank, std::uint8_t dq_type, const void* dw_data,
    const std::int64_t* dw_dims, std::uint8_t dw_rank, std::uint8_t dw_type, const void* dk_data,
    const std::int64_t* dk_dims, std::uint8_t dk_rank, std::uint8_t dk_type, double sm_scale, double loss_coeff,
    double grad_loss, bool topk_indices_global, std::uint64_t* workspace_bytes, const void* grad_loss_data,
    std::uint8_t compute_type);

unsigned char callIndexerBwdDense(
    const void* index_q_data, const std::int64_t* index_q_dims, std::uint8_t index_q_rank, std::uint8_t index_q_type,
    const void* weights_data, const std::int64_t* weights_dims, std::uint8_t weights_rank, std::uint8_t weights_type,
    const void* index_k_data, const std::int64_t* index_k_dims, std::uint8_t index_k_rank, std::uint8_t index_k_type,
    const void* attn_score_data, const std::int64_t* attn_score_dims, std::uint8_t attn_score_rank,
    const void* attn_l1norm_data, const std::int64_t* attn_l1norm_dims, std::uint8_t attn_l1norm_rank,
    const void* index_score_data, const std::int64_t* index_score_dims, std::uint8_t index_score_rank,
    const void* index_lse_data, const std::int64_t* index_lse_dims, std::uint8_t index_lse_rank,
    const void* grad_index_score_data, const std::int64_t* grad_index_score_dims, std::uint8_t grad_index_score_rank,
    const void* dq_data, const std::int64_t* dq_dims, std::uint8_t dq_rank, std::uint8_t dq_type, const void* dw_data,
    const std::int64_t* dw_dims, std::uint8_t dw_rank, std::uint8_t dw_type, const void* dk_data,
    const std::int64_t* dk_dims, std::uint8_t dk_rank, std::uint8_t dk_type, double sm_scale, double loss_coeff,
    double grad_loss, const void* grad_loss_device, int64_t ratio, void* workspace, std::uint64_t workspace_bytes, void* stream,
    std::uint8_t compute_type);

unsigned char queryIndexerBwdDense(
    const void* index_q_data, const std::int64_t* index_q_dims, std::uint8_t index_q_rank, std::uint8_t index_q_type,
    const void* weights_data, const std::int64_t* weights_dims, std::uint8_t weights_rank, std::uint8_t weights_type,
    const void* index_k_data, const std::int64_t* index_k_dims, std::uint8_t index_k_rank, std::uint8_t index_k_type,
    const void* attn_score_data, const std::int64_t* attn_score_dims, std::uint8_t attn_score_rank,
    const void* attn_l1norm_data, const std::int64_t* attn_l1norm_dims, std::uint8_t attn_l1norm_rank,
    const void* index_score_data, const std::int64_t* index_score_dims, std::uint8_t index_score_rank,
    const void* index_lse_data, const std::int64_t* index_lse_dims, std::uint8_t index_lse_rank,
    const void* grad_index_score_data, const std::int64_t* grad_index_score_dims, std::uint8_t grad_index_score_rank,
    const void* dq_data, const std::int64_t* dq_dims, std::uint8_t dq_rank, std::uint8_t dq_type, const void* dw_data,
    const std::int64_t* dw_dims, std::uint8_t dw_rank, std::uint8_t dw_type, const void* dk_data,
    const std::int64_t* dk_dims, std::uint8_t dk_rank, std::uint8_t dk_type, double sm_scale, double loss_coeff,
    double grad_loss, const void* grad_loss_device, int64_t ratio, std::uint64_t* workspace_bytes, std::uint8_t compute_type);

unsigned char callIndexerBwdDenseThd(
    const void* index_q_data, const std::int64_t* index_q_dims, std::uint8_t index_q_rank, std::uint8_t index_q_type,
    const void* weights_data, const std::int64_t* weights_dims, std::uint8_t weights_rank, std::uint8_t weights_type,
    const void* index_k_data, const std::int64_t* index_k_dims, std::uint8_t index_k_rank, std::uint8_t index_k_type,
    const void* attn_score_data, const std::int64_t* attn_score_dims, std::uint8_t attn_score_rank,
    const void* attn_l1norm_data, const std::int64_t* attn_l1norm_dims, std::uint8_t attn_l1norm_rank,
    const void* index_score_data, const std::int64_t* index_score_dims, std::uint8_t index_score_rank,
    const void* index_lse_data, const std::int64_t* index_lse_dims, std::uint8_t index_lse_rank,
    const void* cu_seqlens_q_data, const std::int64_t* cu_seqlens_q_dims, std::uint8_t cu_seqlens_q_rank,
    const void* cu_seqlens_k_data, const std::int64_t* cu_seqlens_k_dims, std::uint8_t cu_seqlens_k_rank,
    const void* q_causal_offsets_data, const std::int64_t* q_causal_offsets_dims, std::uint8_t q_causal_offsets_rank,
    const void* grad_index_score_data, const std::int64_t* grad_index_score_dims, std::uint8_t grad_index_score_rank,
    const void* dq_data, const std::int64_t* dq_dims, std::uint8_t dq_rank, std::uint8_t dq_type, const void* dw_data,
    const std::int64_t* dw_dims, std::uint8_t dw_rank, std::uint8_t dw_type, const void* dk_data,
    const std::int64_t* dk_dims, std::uint8_t dk_rank, std::uint8_t dk_type, double sm_scale, double loss_coeff,
    double grad_loss, const void* grad_loss_device, int64_t ratio, void* workspace, std::uint64_t workspace_bytes, void* stream,
    std::uint8_t compute_type);

unsigned char queryIndexerBwdDenseThd(
    const void* index_q_data, const std::int64_t* index_q_dims, std::uint8_t index_q_rank, std::uint8_t index_q_type,
    const void* weights_data, const std::int64_t* weights_dims, std::uint8_t weights_rank, std::uint8_t weights_type,
    const void* index_k_data, const std::int64_t* index_k_dims, std::uint8_t index_k_rank, std::uint8_t index_k_type,
    const void* attn_score_data, const std::int64_t* attn_score_dims, std::uint8_t attn_score_rank,
    const void* attn_l1norm_data, const std::int64_t* attn_l1norm_dims, std::uint8_t attn_l1norm_rank,
    const void* index_score_data, const std::int64_t* index_score_dims, std::uint8_t index_score_rank,
    const void* index_lse_data, const std::int64_t* index_lse_dims, std::uint8_t index_lse_rank,
    const void* cu_seqlens_q_data, const std::int64_t* cu_seqlens_q_dims, std::uint8_t cu_seqlens_q_rank,
    const void* cu_seqlens_k_data, const std::int64_t* cu_seqlens_k_dims, std::uint8_t cu_seqlens_k_rank,
    const void* q_causal_offsets_data, const std::int64_t* q_causal_offsets_dims, std::uint8_t q_causal_offsets_rank,
    const void* grad_index_score_data, const std::int64_t* grad_index_score_dims, std::uint8_t grad_index_score_rank,
    const void* dq_data, const std::int64_t* dq_dims, std::uint8_t dq_rank, std::uint8_t dq_type, const void* dw_data,
    const std::int64_t* dw_dims, std::uint8_t dw_rank, std::uint8_t dw_type, const void* dk_data,
    const std::int64_t* dk_dims, std::uint8_t dk_rank, std::uint8_t dk_type, double sm_scale, double loss_coeff,
    double grad_loss, const void* grad_loss_device, int64_t ratio, std::uint64_t* workspace_bytes, std::uint8_t compute_type);

unsigned char callBf16CSACompressorFwd(const void* kv_data, const std::int64_t* kv_dims, std::uint8_t kv_rank,
                                       const void* score_data, const std::int64_t* score_dims, std::uint8_t score_rank,
                                       const void* ape_data, const std::int64_t* ape_dims, std::uint8_t ape_rank,
                                       const void* cu_seqlens_data, const std::int64_t* cu_seqlens_dims,
                                       std::uint8_t cu_seqlens_rank, const void* cu_seqlens_comp_data,
                                       const std::int64_t* cu_seqlens_comp_dims, std::uint8_t cu_seqlens_comp_rank,
                                       const void* compressed_data, const std::int64_t* compressed_dims,
                                       std::uint8_t compressed_rank, int64_t ratio, int64_t head_dim, int64_t coff,
                                       int64_t total_comp, void* stream);

unsigned char callBf16CSACompressorBwd(
    const void* kv_data, const std::int64_t* kv_dims, std::uint8_t kv_rank, const void* score_data,
    const std::int64_t* score_dims, std::uint8_t score_rank, const void* ape_data, const std::int64_t* ape_dims,
    std::uint8_t ape_rank, const void* cu_seqlens_data, const std::int64_t* cu_seqlens_dims,
    std::uint8_t cu_seqlens_rank, const void* cu_seqlens_comp_data, const std::int64_t* cu_seqlens_comp_dims,
    std::uint8_t cu_seqlens_comp_rank, const void* grad_compressed_data, const std::int64_t* grad_compressed_dims,
    std::uint8_t grad_compressed_rank, const void* grad_kv_data, const std::int64_t* grad_kv_dims,
    std::uint8_t grad_kv_rank, const void* grad_score_data, const std::int64_t* grad_score_dims,
    std::uint8_t grad_score_rank, const void* grad_ape_data, const std::int64_t* grad_ape_dims,
    std::uint8_t grad_ape_rank, int64_t ratio, int64_t head_dim, int64_t coff, void* workspace, std::uint64_t bytes, void* stream,
    std::uint64_t* query_bytes);

unsigned char callSinkhornFwd(const void* logits_data, const std::int64_t* logits_dims, std::uint8_t logits_rank,
                              std::uint8_t logits_type, const void* output_data, const std::int64_t* output_dims,
                              std::uint8_t output_rank, std::uint8_t output_type, const void* m_init_data,
                              const std::int64_t* m_init_dims, std::uint8_t m_init_rank, int64_t num_iterations,
                              double eps, void* stream, std::uint8_t compute_type);

unsigned char callSinkhornBwd(const void* grad_output_data, const std::int64_t* grad_output_dims,
                              std::uint8_t grad_output_rank, std::uint8_t grad_output_type, const void* m_init_data,
                              const std::int64_t* m_init_dims, std::uint8_t m_init_rank, const void* grad_logits_data,
                              const std::int64_t* grad_logits_dims, std::uint8_t grad_logits_rank,
                              std::uint8_t grad_logits_type, int64_t num_iterations, double eps, void* stream,
                              std::uint8_t compute_type);

unsigned char callHAggregateFwd(const void* x_data, const std::int64_t* x_dims, std::uint8_t x_rank,
                                std::uint8_t x_type, const void* h_pre_data, const std::int64_t* h_pre_dims,
                                std::uint8_t h_pre_rank, std::uint8_t h_pre_type, const void* aggregated_data,
                                const std::int64_t* aggregated_dims, std::uint8_t aggregated_rank,
                                std::uint8_t aggregated_type, void* stream, std::uint8_t compute_type);

unsigned char callHAggregateBwd(const void* grad_aggregated_data, const std::int64_t* grad_aggregated_dims,
                                std::uint8_t grad_aggregated_rank, std::uint8_t grad_aggregated_type,
                                const void* x_data, const std::int64_t* x_dims, std::uint8_t x_rank,
                                std::uint8_t x_type, const void* h_pre_data, const std::int64_t* h_pre_dims,
                                std::uint8_t h_pre_rank, std::uint8_t h_pre_type,
                                const void* grad_x_data, const std::int64_t* grad_x_dims,
                                std::uint8_t grad_x_rank, std::uint8_t grad_x_type, const void* grad_h_pre_data,
                                const std::int64_t* grad_h_pre_dims, std::uint8_t grad_h_pre_rank, void* stream, std::uint8_t compute_type,
    const std::function<void*(std::uint64_t)>& allocate_workspace);

unsigned char callHPostBdaFwd(const void* h_res_data, const std::int64_t* h_res_dims, std::uint8_t h_res_rank,
                              std::uint8_t h_res_type, const void* residual_data, const std::int64_t* residual_dims,
                              std::uint8_t residual_rank, std::uint8_t residual_type, const void* h_post_data,
                              const std::int64_t* h_post_dims, std::uint8_t h_post_rank, std::uint8_t h_post_type,
                              const void* x_data, const std::int64_t* x_dims, std::uint8_t x_rank, std::uint8_t x_type,
                              const void* bias_data, const std::int64_t* bias_dims, std::uint8_t bias_rank,
                              const void* output_data, const std::int64_t* output_dims, std::uint8_t output_rank,
                              std::uint8_t output_type, void* stream, std::uint8_t compute_type);

unsigned char callHPostBdaBwd(
    const void* grad_output_data, const std::int64_t* grad_output_dims, std::uint8_t grad_output_rank,
    std::uint8_t grad_output_type, const void* residual_data, const std::int64_t* residual_dims,
    std::uint8_t residual_rank, std::uint8_t residual_type, const void* x_data, const std::int64_t* x_dims,
    std::uint8_t x_rank, std::uint8_t x_type, const void* bias_data, const std::int64_t* bias_dims,
    std::uint8_t bias_rank, const void* h_res_data, const std::int64_t* h_res_dims, std::uint8_t h_res_rank,
    std::uint8_t h_res_type, const void* h_post_data, const std::int64_t* h_post_dims, std::uint8_t h_post_rank,
    std::uint8_t h_post_type, const void* grad_residual_data, const std::int64_t* grad_residual_dims,
    std::uint8_t grad_residual_rank, std::uint8_t grad_residual_type, const void* grad_x_data,
    const std::int64_t* grad_x_dims, std::uint8_t grad_x_rank, std::uint8_t grad_x_type, const void* grad_h_res_data,
    const std::int64_t* grad_h_res_dims, std::uint8_t grad_h_res_rank, std::uint8_t grad_h_res_type,
    const void* grad_h_post_data, const std::int64_t* grad_h_post_dims, std::uint8_t grad_h_post_rank,
    std::uint8_t grad_h_post_type, const void* grad_bias_data, const std::int64_t* grad_bias_dims,
    std::uint8_t grad_bias_rank, std::uint8_t grad_bias_type, void* stream, std::uint8_t compute_type,
    const std::function<void*(std::uint64_t)>& allocate_workspace);

unsigned char callProjRmsFwd(const void* x_data, const std::int64_t* x_dims, std::uint8_t x_rank, std::uint8_t x_type,
                              const void* weight_data, const std::int64_t* weight_dims, std::uint8_t weight_rank,
                              std::uint8_t weight_type, const void* proj_data, const std::int64_t* proj_dims,
                              std::uint8_t proj_rank, std::uint8_t proj_type, const void* r_data,
                              const std::int64_t* r_dims, std::uint8_t r_rank, std::uint8_t r_type, double eps,
                              void* stream, std::uint8_t compute_type,
    const std::function<void*(std::uint64_t)>& allocate_workspace);

unsigned char callProjRmsBwd(const void* grad_proj_data, const std::int64_t* grad_proj_dims,
                             std::uint8_t grad_proj_rank, std::uint8_t grad_proj_type, const void* grad_r_data,
                             const std::int64_t* grad_r_dims, std::uint8_t grad_r_rank, std::uint8_t grad_r_type,
                             const void* x_data, const std::int64_t* x_dims, std::uint8_t x_rank, std::uint8_t x_type,
                             const void* weight_data, const std::int64_t* weight_dims, std::uint8_t weight_rank,
                             std::uint8_t weight_type, const void* r_data, const std::int64_t* r_dims,
                             std::uint8_t r_rank, std::uint8_t r_type, const void* grad_x_data,
                             const std::int64_t* grad_x_dims, std::uint8_t grad_x_rank, std::uint8_t grad_x_type,
                             const void* grad_weight_data, const std::int64_t* grad_weight_dims,
                             std::uint8_t grad_weight_rank, std::uint8_t grad_weight_type, double eps, void* stream,
                             std::uint8_t compute_type);

unsigned char callProjRmsComputeHFwd(
    const void* x_data, const std::int64_t* x_dims, std::uint8_t x_rank, std::uint8_t x_type, const void* weight_data,
    const std::int64_t* weight_dims, std::uint8_t weight_rank, std::uint8_t weight_type, const void* alpha_pre_data,
    const std::int64_t* alpha_pre_dims, std::uint8_t alpha_pre_rank, const void* alpha_post_data,
    const std::int64_t* alpha_post_dims, std::uint8_t alpha_post_rank, const void* alpha_res_data,
    const std::int64_t* alpha_res_dims, std::uint8_t alpha_res_rank, const void* bias_data,
    const std::int64_t* bias_dims, std::uint8_t bias_rank, const void* h_pre_data, const std::int64_t* h_pre_dims,
    std::uint8_t h_pre_rank, std::uint8_t h_pre_type, const void* h_post_data, const std::int64_t* h_post_dims,
    std::uint8_t h_post_rank, std::uint8_t h_post_type, const void* h_res_data, const std::int64_t* h_res_dims,
    std::uint8_t h_res_rank, std::uint8_t h_res_type, const void* r_data, const std::int64_t* r_dims,
    std::uint8_t r_rank, std::uint8_t r_type, const void* proj_data, const std::int64_t* proj_dims,
    std::uint8_t proj_rank, std::uint8_t proj_type, int64_t n, double eps, double compute_h_eps,
    void* stream, std::uint8_t compute_type,
    const std::function<void*(std::uint64_t)>& allocate_workspace);

unsigned char callProjRmsComputeHBwd(
    const void* grad_h_pre_data, const std::int64_t* grad_h_pre_dims, std::uint8_t grad_h_pre_rank,
    std::uint8_t grad_h_pre_type, const void* grad_h_post_data, const std::int64_t* grad_h_post_dims,
    std::uint8_t grad_h_post_rank, std::uint8_t grad_h_post_type, const void* grad_h_res_data,
    const std::int64_t* grad_h_res_dims, std::uint8_t grad_h_res_rank, std::uint8_t grad_h_res_type,
    const void* grad_r_data, const std::int64_t* grad_r_dims, std::uint8_t grad_r_rank, std::uint8_t grad_r_type,
    const void* h_pre_data, const std::int64_t* h_pre_dims, std::uint8_t h_pre_rank, std::uint8_t h_pre_type,
    const void* h_post_data, const std::int64_t* h_post_dims, std::uint8_t h_post_rank, std::uint8_t h_post_type,
    const void* proj_data, const std::int64_t* proj_dims, std::uint8_t proj_rank, std::uint8_t proj_type,
    const void* r_ch_data, const std::int64_t* r_ch_dims, std::uint8_t r_ch_rank, std::uint8_t r_ch_type,
    const void* x_data, const std::int64_t* x_dims, std::uint8_t x_rank, std::uint8_t x_type, const void* weight_data,
    const std::int64_t* weight_dims, std::uint8_t weight_rank, std::uint8_t weight_type, const void* alpha_pre_data,
    const std::int64_t* alpha_pre_dims, std::uint8_t alpha_pre_rank, const void* alpha_post_data,
    const std::int64_t* alpha_post_dims, std::uint8_t alpha_post_rank, const void* alpha_res_data,
    const std::int64_t* alpha_res_dims, std::uint8_t alpha_res_rank, const void* grad_x_data,
    const std::int64_t* grad_x_dims, std::uint8_t grad_x_rank, std::uint8_t grad_x_type, const void* grad_weight_data,
    const std::int64_t* grad_weight_dims, std::uint8_t grad_weight_rank, std::uint8_t grad_weight_type,
    const void* grad_alpha_data, const std::int64_t* grad_alpha_dims, std::uint8_t grad_alpha_rank,
    const void* grad_bias_data, const std::int64_t* grad_bias_dims, std::uint8_t grad_bias_rank, int64_t n, double eps,
    double compute_h_eps, void* stream, std::uint8_t compute_type,
    const std::function<void*(std::uint64_t)>& allocate_workspace);

// Defined in flash_train_torch_capi.cpp. The bridge keeps this torch-facing
// translation unit free of the library's HIP-flavored headers: the HCU
// torch build pulls DTK's CUDA-compat headers, which clash with the HIP
// runtime headers inside one translation unit. Plain pointer and integer
// types only.
unsigned char callFp32Gemm(const void* a, const std::int64_t* a_dims, const void* b, const std::int64_t* b_dims,
                           const void* c, const std::int64_t* c_dims, void* d, const std::int64_t* d_dims,
                           const void* alpha, const void* beta, void* stream);

}  // namespace flash_train_torch

namespace {
using namespace flash_train_torch;

// Local Torch helpers for tensor views, dtype mapping, workspace allocation,
// and status reporting.

inline std::uint8_t numericTypeCode(const at::Tensor& tensor) {
    switch (tensor.scalar_type()) {
        case at::kFloat: return numericTypeCodeFp32();
        case at::kHalf: return numericTypeCodeFp16();
        case at::kBFloat16: return numericTypeCodeBf16();
        case at::kInt: return numericTypeCodeInt32();
        default: TORCH_CHECK(false, "flash_train.torch: unsupported tensor dtype ", tensor.scalar_type());
    }
    return numericTypeCodeFp32();
}

inline void checkDeviceTensor(const at::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be a device tensor");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

// The HCU torch wheel's C++ stream headers cannot be included together
// with this TU's world (its CUDA-compat and HIP runtime headers clash), so
// ask torch itself for the current stream. The bound callable is cached
// and intentionally never destroyed.
void* currentStream() {
    static const py::object* const current_stream =
        new py::object(py::module_::import("torch").attr("cuda").attr("current_stream"));
    return reinterpret_cast<void*>(py::cast<std::uintptr_t>((*current_stream)().attr("cuda_stream")));
}

void* currentHipStream() {
    return c10::hip::getCurrentHIPStream().stream();
}

void checkMatrix(const at::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be a device tensor");
    TORCH_CHECK(tensor.scalar_type() == at::kFloat, name, " must be FP32");
    TORCH_CHECK(tensor.dim() == 2, name, " must be rank two");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

// Native implementations use a uniform floating dtype. Mixed storage uses FP32
// computation; operators without a mixed implementation require uniform storage.
std::uint8_t computeTypeCode(std::initializer_list<at::ScalarType> types, bool allow_mixed = true) {
    const auto first = *types.begin();
    bool uniform     = true;
    for (const auto type : types) {
        TORCH_CHECK(type == at::kFloat || type == at::kHalf || type == at::kBFloat16,
                    "flash_train.torch: unsupported floating tensor dtype ", type);
        uniform = uniform && type == first;
    }
    TORCH_CHECK(allow_mixed || uniform, "flash_train.torch: unsupported mixed tensor dtypes");
    if (uniform && first == at::kBFloat16) { return numericTypeCodeBf16(); }
    if (uniform && first == at::kHalf) { return numericTypeCodeFp16(); }
    return numericTypeCodeFp32();
}

at::Tensor gemm(const at::Tensor& a, const at::Tensor& b, const std::optional<at::Tensor>& c, double alpha,
                double beta) {
    checkMatrix(a, "a");
    checkMatrix(b, "b");
    TORCH_CHECK(a.size(1) == b.size(0), "a's reduction depth must equal b's rows");
    if (c.has_value()) {
        checkMatrix(*c, "c");
        TORCH_CHECK(c->size(0) == a.size(0) && c->size(1) == b.size(1), "c must be shaped m-by-n");
    }

    at::Tensor d = torch::empty({a.size(0), b.size(1)}, a.options());

    const std::int64_t a_dims[2]  = {a.size(0), a.size(1)};
    const std::int64_t b_dims[2]  = {b.size(0), b.size(1)};
    const std::int64_t cd_dims[2] = {a.size(0), b.size(1)};

    float alpha_value = static_cast<float>(alpha);
    float beta_value  = static_cast<float>(beta);

    void* stream = currentStream();
    // FTRAIN_STATUS_SUCCESS is 0; any other code is a failure.
    const unsigned char status = flash_train_torch::callFp32Gemm(
        a.data_ptr(), a_dims, b.data_ptr(), b_dims, c.has_value() ? c->data_ptr() : nullptr, cd_dims, d.data_ptr(),
        cd_dims, &alpha_value, &beta_value, stream);
    TORCH_CHECK(status == 0, "ftrainGemm failed with status ", static_cast<unsigned int>(status));
    return d;
}

std::vector<at::Tensor> compactify(const at::Tensor& indices) {
    checkDeviceTensor(indices, "indices");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(indices.device().type()).getDevice() ==
                                                        indices.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(indices.device()));
    TORCH_CHECK(indices.dim() == 2, "compactify expects (n_rows,topk) int32 indices");
    at::Tensor output           = torch::empty_like(indices);
    at::Tensor length           = torch::empty({indices.size(0)}, indices.options().dtype(at::kInt));
    const auto indices_dims     = indices.sizes().vec();
    const auto output_dims      = output.sizes().vec();
    const auto topk_length_dims = length.sizes().vec();
    const unsigned char status  = [&]() -> unsigned char {
        if ((indices).scalar_type() == at::kInt && (output).scalar_type() == at::kInt &&
            (length).scalar_type() == at::kInt) {
            return callInt32Compactify(
                indices.data_ptr(), indices_dims.data(), static_cast<std::uint8_t>(indices_dims.size()),
                output.data_ptr(), output_dims.data(), static_cast<std::uint8_t>(output_dims.size()), length.data_ptr(),
                topk_length_dims.data(), static_cast<std::uint8_t>(topk_length_dims.size()), currentHipStream());
        }
        TORCH_CHECK(false,
                    "flash_train.torch call failed with status UNSUPPORTED: unsupported tensor dtype combination");
        return 0;
    }();
    TORCH_CHECK(status == 0, "flash_train.torch.compactify failed with status ", static_cast<unsigned int>(status));
    return {output, length};
}

std::vector<at::Tensor> csaCompressorBwd(const at::Tensor& kv, const at::Tensor& score, const at::Tensor& ape,
                                         const at::Tensor& cu_seqlens, const at::Tensor& cu_seqlens_comp,
                                         const at::Tensor& grad_compressed, std::int64_t ratio, std::int64_t head_dim,
                                         std::int64_t coff) {
    checkDeviceTensor(kv, "kv");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(kv.device().type()).getDevice() ==
                                                        kv.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(kv.device()));
    checkDeviceTensor(score, "score");
    checkDeviceTensor(ape, "ape");
    checkDeviceTensor(cu_seqlens, "cu_seqlens");
    checkDeviceTensor(cu_seqlens_comp, "cu_seqlens_comp");
    checkDeviceTensor(grad_compressed, "grad_compressed");
    TORCH_CHECK(kv.dim() == 2 && score.dim() == 2 && grad_compressed.dim() == 2,
                "csa_compressor_bwd expects kv/score (total_tokens, coff*head_dim) and grad (total_comp, head_dim)");
    at::Tensor grad_kv              = torch::empty_like(kv);
    at::Tensor grad_score           = torch::empty_like(score);
    at::Tensor grad_ape             = torch::empty_like(ape);
    const auto kv_dims              = kv.sizes().vec();
    const auto score_dims           = score.sizes().vec();
    const auto ape_dims             = ape.sizes().vec();
    const auto cu_seqlens_dims      = cu_seqlens.sizes().vec();
    const auto cu_seqlens_comp_dims = cu_seqlens_comp.sizes().vec();
    const auto grad_compressed_dims = grad_compressed.sizes().vec();
    const auto grad_kv_dims         = grad_kv.sizes().vec();
    const auto grad_score_dims      = grad_score.sizes().vec();
    const auto grad_ape_dims        = grad_ape.sizes().vec();
    const unsigned char status      = [&]() -> unsigned char {
        if ((kv).scalar_type() == at::kBFloat16 && (score).scalar_type() == at::kBFloat16 &&
            (ape).scalar_type() == at::kFloat && (cu_seqlens).scalar_type() == at::kInt &&
            (cu_seqlens_comp).scalar_type() == at::kInt && (grad_compressed).scalar_type() == at::kBFloat16 &&
            (grad_kv).scalar_type() == at::kBFloat16 && (grad_score).scalar_type() == at::kBFloat16 &&
            (grad_ape).scalar_type() == at::kFloat) {
            const auto invoke = [&](void* workspace, std::uint64_t bytes, std::uint64_t* query_bytes) {
                return callBf16CSACompressorBwd(
                    kv.data_ptr(), kv_dims.data(), static_cast<std::uint8_t>(kv_dims.size()), score.data_ptr(),
                    score_dims.data(), static_cast<std::uint8_t>(score_dims.size()), ape.data_ptr(), ape_dims.data(),
                    static_cast<std::uint8_t>(ape_dims.size()), cu_seqlens.data_ptr(), cu_seqlens_dims.data(),
                    static_cast<std::uint8_t>(cu_seqlens_dims.size()), cu_seqlens_comp.data_ptr(),
                    cu_seqlens_comp_dims.data(), static_cast<std::uint8_t>(cu_seqlens_comp_dims.size()),
                    grad_compressed.data_ptr(), grad_compressed_dims.data(),
                    static_cast<std::uint8_t>(grad_compressed_dims.size()), grad_kv.data_ptr(), grad_kv_dims.data(),
                    static_cast<std::uint8_t>(grad_kv_dims.size()), grad_score.data_ptr(), grad_score_dims.data(),
                    static_cast<std::uint8_t>(grad_score_dims.size()), grad_ape.data_ptr(), grad_ape_dims.data(),
                    static_cast<std::uint8_t>(grad_ape_dims.size()), ratio, head_dim, coff, workspace, bytes,
                    currentHipStream(), query_bytes);
            };
            const char* mode = std::getenv("USE_DETERMINISTIC");
            if (mode == nullptr || std::strcmp(mode, "1") != 0) return invoke(nullptr, 0, nullptr);

            std::uint64_t bytes = 0;
            const auto query = invoke(nullptr, 0, &bytes);
            if (query != 0) return query;
            TORCH_CHECK(bytes <= std::uint64_t(std::numeric_limits<std::int64_t>::max()),
                        "CSA workspace exceeds the Tensor size range");
            const auto workspace = torch::empty({static_cast<std::int64_t>(bytes)}, grad_ape.options().dtype(at::kByte));
            return invoke(workspace.data_ptr(), bytes, nullptr);
        }
        TORCH_CHECK(false,
                    "flash_train.torch call failed with status UNSUPPORTED: unsupported tensor dtype combination");
        return 0;
    }();
    TORCH_CHECK(status == 0, "flash_train.torch.csa_compressor_bwd failed with status ",
                static_cast<unsigned int>(status));
    return {grad_kv, grad_score, grad_ape};
}

FTrainStorageView thdStorage(const at::Tensor& tensor, const c10::Device& device) {
    if (!tensor.defined()) {
        static constexpr int64_t empty = 0;
        return {nullptr, &empty, nullptr, 1, FTRAIN_NUMERIC_TYPE_UINT8, FTRAIN_INDEX_TYPE_CONTINUOUS, false};
    }
    TORCH_CHECK(tensor.layout() == at::kStrided && !tensor.is_nested(), "THD layout requires strided tensors");
    checkDeviceTensor(tensor, "THD layout operand");
    TORCH_CHECK(tensor.device() == device, "THD layout operands must share a device");
    FTrainNumericType dtype;
    switch (tensor.scalar_type()) {
        case at::kLong: dtype = FTRAIN_NUMERIC_TYPE_INT64; break;
        case at::kInt: dtype = FTRAIN_NUMERIC_TYPE_INT32; break;
        case at::kBool: dtype = FTRAIN_NUMERIC_TYPE_UINT8; break;
        default: dtype = numericTypeCode(tensor); break;
    }
    return {tensor.data_ptr(), tensor.sizes().data(), nullptr, static_cast<std::uint8_t>(tensor.dim()),
            dtype, FTRAIN_INDEX_TYPE_CONTINUOUS, false};
}

FTrainStorageView thdScalar(const std::int64_t& value) {
    return {const_cast<std::int64_t*>(&value), nullptr, nullptr, 0, FTRAIN_NUMERIC_TYPE_INT64,
            FTRAIN_INDEX_TYPE_CONTINUOUS, true};
}

FTrainStorageView thdScalar(const std::uint8_t& value) {
    return {const_cast<std::uint8_t*>(&value), nullptr, nullptr, 0, FTRAIN_NUMERIC_TYPE_UINT8,
            FTRAIN_INDEX_TYPE_CONTINUOUS, true};
}

at::Tensor thdPrefix(const at::Tensor& prefix, const c10::Device& device, at::ScalarType type,
                     at::ArrayRef<at::Tensor> outputs = {}) {
    checkDeviceTensor(prefix, "THD prefix");
    TORCH_CHECK(prefix.device() == device &&
                    (prefix.scalar_type() == at::kInt || prefix.scalar_type() == at::kLong),
                "THD prefixes must use int32 or int64 and share the operands' device");
    if (prefix.scalar_type() != type) {
        for (const auto& output : outputs) {
            if (output.defined()) { at::assert_no_overlap(output, prefix); }
        }
    }
    return prefix.to(type);
}

void callThdRankRows(const at::Tensor& cu, const at::Tensor& compressed, const at::Tensor& rank_rows,
                    int64_t rows, int cp_size, int ratio, int d_comp, int capacity) {
    const auto device = cu.device();
    const auto status = ftrainThdCompressorRankRow(
                       thdStorage(cu, device), thdStorage(compressed, device), thdStorage(rank_rows, device),
                       thdScalar(rows), thdScalar(std::int64_t{cp_size}), thdScalar(std::int64_t{ratio}),
                       thdScalar(std::int64_t{d_comp}), thdScalar(std::int64_t{capacity}),
                       static_cast<FTrainStream>(currentHipStream()));
    TORCH_CHECK(status == FTRAIN_STATUS_SUCCESS, "compressor rank-row mapping: ", ftrainGetLastMessage());
}

py::object thdCompactForward(const at::Tensor& hidden, const at::Tensor& halo, const at::Tensor& cu,
                             const std::optional<std::array<at::Tensor, 6>>& outputs, int64_t start,
                             int ratio, int d_comp, int capacity, std::optional<at::Tensor> rank_rows, int cp_size) {
    const std::array<at::Tensor, 6> empty{};
    const auto& out = outputs ? *outputs : empty;
    checkDeviceTensor(hidden, "hidden");
    TORCH_CHECK(hidden.dim() > 0 && halo.dim() > 0, "compressor inputs must have a row dimension");
    const auto device = hidden.device();
    const auto compact_rows = int64_t(capacity) * ratio;
    const auto rows = hidden.size(0);
    TORCH_CHECK(capacity > 0 && ratio > 0 && compact_rows <= INT_MAX && start >= 0 &&
                    rows <= INT_MAX && start <= INT_MAX - rows, "invalid compressor output geometry");
    if (cp_size || rank_rows || !outputs) {
        TORCH_CHECK(cp_size > 0 && cp_size <= INT_MAX / capacity && rows <= INT_MAX / cp_size &&
                        start + rows <= rows * cp_size && (!outputs || rank_rows),
                    "invalid compressor CP output geometry");
    }
    const auto seq_major_rows = rows * cp_size / ratio;
    if (rank_rows) {
        TORCH_CHECK(rank_rows->scalar_type() == at::kInt && rank_rows->sizes() == at::IntArrayRef(seq_major_rows),
                    "invalid compressor rank-row output");
    }
    if (outputs) {
        TORCH_CHECK(out[0].dim() > 0 && out[0].size(0) == compact_rows, "invalid compact output capacity");
    }
    const c10::DeviceGuard guard(device);
    const auto prefix = thdPrefix(cu, device, at::kInt, out);
    auto shape = hidden.sizes().vec();
    shape[0] = compact_rows;
    const auto ints = cu.options().dtype(at::kInt);
    const auto [compact, groups, positions, local_cu, local_comp, global_comp] =
        outputs ? out : std::array{at::empty(shape, hidden.options()), at::empty({capacity}, ints),
                                   at::empty({capacity}, ints), at::empty(cu.sizes(), ints),
                                   at::empty(cu.sizes(), ints), at::empty(cu.sizes(), ints)};
    if (!outputs) rank_rows = at::empty({seq_major_rows}, ints);
    if (outputs && rank_rows) {
        static_cast<void>(thdStorage(*rank_rows, device));
        for (const auto* operand : {&hidden, &halo, &cu, &compact, &groups, &positions,
                                    &local_cu, &local_comp, &global_comp}) {
            at::assert_no_overlap(*rank_rows, *operand);
        }
    }
    const auto status = ftrainThdCompressorCompactFwd(
                       thdStorage(hidden, device), thdStorage(halo, device), thdStorage(prefix, device), thdStorage(compact, device),
                       thdStorage(groups, device), thdStorage(positions, device), thdStorage(local_cu, device), thdStorage(local_comp, device),
                       thdStorage(global_comp, device), thdScalar(start), thdScalar(std::int64_t{ratio}), thdScalar(std::int64_t{d_comp}), static_cast<FTrainStream>(currentHipStream()));
    TORCH_CHECK(status == FTRAIN_STATUS_SUCCESS, "compressor input compaction: ", ftrainGetLastMessage());
    if (rank_rows) callThdRankRows(prefix, global_comp, *rank_rows, rows, cp_size, ratio, d_comp, capacity);
    if (outputs) return py::none();
    return py::make_tuple(compact, groups, positions, local_cu, local_comp, global_comp, *rank_rows);
}

void thdRankRows(const at::Tensor& cu, const at::Tensor& compressed, const at::Tensor& rank_rows,
                 int64_t rows, int cp_size, int ratio, int d_comp, int capacity) {
    checkDeviceTensor(cu, "THD prefix");
    const c10::DeviceGuard guard(cu.device());
    callThdRankRows(thdPrefix(cu, cu.device(), at::kInt, rank_rows), compressed, rank_rows,
                    rows, cp_size, ratio, d_comp, capacity);
}

py::object thdCompactBackward(const at::Tensor& grad, const at::Tensor& cu,
                              const std::optional<std::array<at::Tensor, 2>>& outputs,
                              int64_t start, int64_t rows, int64_t halo_rows, int ratio, int d_comp) {
    checkDeviceTensor(grad, "grad_compact");
    TORCH_CHECK(grad.dim() > 0 && rows >= 0 && rows <= INT_MAX && halo_rows >= 0 && halo_rows <= INT_MAX,
                "invalid compressor gradient shape");
    const auto device = grad.device();
    const c10::DeviceGuard guard(device);
    at::Tensor local, halo;
    if (outputs) {
        const auto& [provided_local, provided_halo] = *outputs;
        TORCH_CHECK(provided_local.dim() > 0 && provided_halo.dim() > 0 &&
                        provided_local.size(0) == rows && provided_halo.size(0) == halo_rows,
                    "invalid compressor gradient output capacity");
        local = provided_local;
        halo = provided_halo;
    } else {
        auto shape = grad.sizes().vec();
        shape[0] = rows;
        local = at::empty(shape, grad.options());
        shape[0] = halo_rows;
        halo = at::empty(shape, grad.options());
    }
    const auto prefix = thdPrefix(cu, device, at::kInt,
                                 outputs ? at::ArrayRef<at::Tensor>(*outputs) : at::ArrayRef<at::Tensor>{});
    const auto status = ftrainThdCompressorCompactBwd(
                       thdStorage(grad, device), thdStorage(prefix, device), thdStorage(local, device), thdStorage(halo, device),
                       thdScalar(start), thdScalar(std::int64_t{ratio}), thdScalar(std::int64_t{d_comp}), static_cast<FTrainStream>(currentHipStream()));
    TORCH_CHECK(status == FTRAIN_STATUS_SUCCESS, "compressor input compaction backward: ", ftrainGetLastMessage());
    if (outputs) return py::none();
    return py::make_tuple(local, halo);
}

at::Tensor csaCompressorFwd(const at::Tensor& kv, const at::Tensor& score, const at::Tensor& ape,
                            const at::Tensor& cu_seqlens, const at::Tensor& cu_seqlens_comp, std::int64_t ratio,
                            std::int64_t head_dim, std::int64_t coff, std::int64_t total_comp) {
    checkDeviceTensor(kv, "kv");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(kv.device().type()).getDevice() ==
                                                        kv.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(kv.device()));
    checkDeviceTensor(score, "score");
    checkDeviceTensor(ape, "ape");
    checkDeviceTensor(cu_seqlens, "cu_seqlens");
    checkDeviceTensor(cu_seqlens_comp, "cu_seqlens_comp");
    TORCH_CHECK(kv.dim() == 2 && score.dim() == 2 && ape.dim() == 2,
                "csa_compressor_fwd expects kv/score (total_tokens, coff*head_dim) and ape (ratio, coff*head_dim)");
    at::Tensor compressed           = torch::empty({total_comp, head_dim}, kv.options());
    const auto kv_dims              = kv.sizes();
    const auto score_dims           = score.sizes();
    const auto ape_dims             = ape.sizes();
    const auto cu_seqlens_dims      = cu_seqlens.sizes();
    const auto cu_seqlens_comp_dims = cu_seqlens_comp.sizes();
    const auto compressed_dims      = compressed.sizes();
    const void* compressed_data     = total_comp != 0 ? compressed.data_ptr() : nullptr;
    const unsigned char status  = [&]() -> unsigned char {
        if ((kv).scalar_type() == at::kBFloat16 && (score).scalar_type() == at::kBFloat16 &&
            (ape).scalar_type() == at::kFloat && (cu_seqlens).scalar_type() == at::kInt &&
            (cu_seqlens_comp).scalar_type() == at::kInt && compressed.scalar_type() == at::kBFloat16) {
            return callBf16CSACompressorFwd(
                kv.data_ptr(), kv_dims.data(), static_cast<std::uint8_t>(kv_dims.size()), score.data_ptr(),
                score_dims.data(), static_cast<std::uint8_t>(score_dims.size()), ape.data_ptr(), ape_dims.data(),
                static_cast<std::uint8_t>(ape_dims.size()), cu_seqlens.data_ptr(), cu_seqlens_dims.data(),
                static_cast<std::uint8_t>(cu_seqlens_dims.size()), cu_seqlens_comp.data_ptr(),
                cu_seqlens_comp_dims.data(), static_cast<std::uint8_t>(cu_seqlens_comp_dims.size()), compressed_data,
                compressed_dims.data(), static_cast<std::uint8_t>(compressed_dims.size()), ratio, head_dim, coff,
                total_comp, currentHipStream());
        }
        TORCH_CHECK(false,
                    "flash_train.torch call failed with status UNSUPPORTED: unsupported tensor dtype combination");
        return 0;
    }();
    TORCH_CHECK(status == 0, "flash_train.torch.csa_compressor_fwd failed with status ",
                static_cast<unsigned int>(status));
    return compressed;
}

// For buffers that the kernel initializes before any read.
static at::Tensor allocatePrivateKernelBuffer(at::IntArrayRef shape, const at::TensorOptions& options) {
    return at::Tensor(at::detail::empty_cuda(shape, options));
}

std::vector<at::Tensor> denseAttnScore(const at::Tensor& q, const at::Tensor& k, const at::Tensor& lse,
                                       std::int64_t ratio, double softmax_scale) {
    checkDeviceTensor(q, "q");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(q.device().type()).getDevice() == q.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(q.device()));
    checkDeviceTensor(k, "k");
    checkDeviceTensor(lse, "lse");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && lse.dim() == 3,
                "dense_attn_score expects q (B,Sq,Hq,D), k (B,Sk,1,D), lse (B,Sq,Hq)");
    at::Tensor out         = allocatePrivateKernelBuffer({q.size(0), q.size(1), k.size(1)}, q.options().dtype(at::kFloat));
    at::Tensor denom       = allocatePrivateKernelBuffer({q.size(0), q.size(1)}, q.options().dtype(at::kFloat));
    const auto q_dims      = q.sizes().vec();
    const auto k_dims      = k.sizes().vec();
    const auto lse_dims    = lse.sizes().vec();
    const auto out_dims    = out.sizes().vec();
    const auto denom_dims  = denom.sizes().vec();
    std::uint64_t required = 0;
    TORCH_CHECK(
        (lse).scalar_type() == at::kFloat && (out).scalar_type() == at::kFloat && (denom).scalar_type() == at::kFloat,
        "flash_train.torch: unsupported tensor dtype combination");
    const std::uint8_t compute_type  = computeTypeCode({q.scalar_type(), k.scalar_type()});
    const unsigned char query_status = queryDenseAttnScore(
        q.data_ptr(), q_dims.data(), static_cast<std::uint8_t>(q_dims.size()), numericTypeCode(q), k.data_ptr(),
        k_dims.data(), static_cast<std::uint8_t>(k_dims.size()), numericTypeCode(k), lse.data_ptr(), lse_dims.data(),
        static_cast<std::uint8_t>(lse_dims.size()), out.data_ptr(), out_dims.data(),
        static_cast<std::uint8_t>(out_dims.size()), denom.data_ptr(), denom_dims.data(),
        static_cast<std::uint8_t>(denom_dims.size()), ratio, softmax_scale, &required, compute_type);
    TORCH_CHECK(query_status == 0, "flash_train.torch workspace query failed with status ",
                static_cast<unsigned int>(query_status));
    const at::Tensor workspace = torch::empty({static_cast<std::int64_t>(required)}, q.options().dtype(at::kByte));
    const unsigned char status =
        callDenseAttnScore(q.data_ptr(), q_dims.data(), static_cast<std::uint8_t>(q_dims.size()), numericTypeCode(q),
                           k.data_ptr(), k_dims.data(), static_cast<std::uint8_t>(k_dims.size()), numericTypeCode(k),
                           lse.data_ptr(), lse_dims.data(), static_cast<std::uint8_t>(lse_dims.size()), out.data_ptr(),
                           out_dims.data(), static_cast<std::uint8_t>(out_dims.size()), denom.data_ptr(),
                           denom_dims.data(), static_cast<std::uint8_t>(denom_dims.size()), ratio, softmax_scale,
                           (required == 0 ? nullptr : workspace.data_ptr()), required, currentHipStream(), compute_type);
    TORCH_CHECK(status == 0, "flash_train.torch.dense_attn_score failed with status ",
                static_cast<unsigned int>(status));
    return {out, denom};
}

std::vector<at::Tensor> denseAttnScoreThd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& lse,
                                          const at::Tensor& cu_seqlens_q, const at::Tensor& cu_seqlens_kv,
                                          std::int64_t ratio, double softmax_scale, std::int64_t max_seqlen_kv,
                                          const std::optional<at::Tensor>& q_causal_offsets) {
    checkDeviceTensor(q, "q");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(q.device().type()).getDevice() == q.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(q.device()));
    checkDeviceTensor(k, "k");
    checkDeviceTensor(lse, "lse");
    checkDeviceTensor(cu_seqlens_q, "cu_seqlens_q");
    checkDeviceTensor(cu_seqlens_kv, "cu_seqlens_kv");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && lse.dim() == 2 && max_seqlen_kv > 0,
                "dense_attn_score_thd expects packed q/k/lse and max_seqlen_kv > 0");
    if (q_causal_offsets.has_value()) { checkDeviceTensor(*q_causal_offsets, "q_causal_offsets"); }
    at::Tensor out                    = allocatePrivateKernelBuffer({q.size(0), max_seqlen_kv}, q.options().dtype(at::kFloat));
    at::Tensor denom                  = allocatePrivateKernelBuffer({q.size(0)}, q.options().dtype(at::kFloat));
    const auto q_dims                 = q.sizes().vec();
    const auto k_dims                 = k.sizes().vec();
    const auto lse_dims               = lse.sizes().vec();
    const auto cu_seqlens_q_dims      = cu_seqlens_q.sizes().vec();
    const auto cu_seqlens_kv_dims     = cu_seqlens_kv.sizes().vec();
    const auto q_causal_offsets_dims  = (q_causal_offsets.has_value())
                                            ? (*q_causal_offsets).sizes().vec()
                                            : std::vector<std::int64_t>{cu_seqlens_q.size(0) - 1};
    const void* q_causal_offsets_data = (q_causal_offsets.has_value()) ? (*q_causal_offsets).data_ptr() : nullptr;
    const auto q_causal_offsets_type  = (q_causal_offsets.has_value()) ? (*q_causal_offsets).scalar_type() : at::kInt;
    const auto out_dims               = out.sizes().vec();
    const auto denom_dims             = denom.sizes().vec();
    std::uint64_t required            = 0;
    TORCH_CHECK((lse).scalar_type() == at::kFloat && (cu_seqlens_q).scalar_type() == at::kInt &&
                    (cu_seqlens_kv).scalar_type() == at::kInt && q_causal_offsets_type == at::kInt &&
                    (out).scalar_type() == at::kFloat && (denom).scalar_type() == at::kFloat,
                "flash_train.torch: unsupported tensor dtype combination");
    const std::uint8_t compute_type  = computeTypeCode({q.scalar_type(), k.scalar_type()});
    const unsigned char query_status = queryDenseAttnScoreThd(
        q.data_ptr(), q_dims.data(), static_cast<std::uint8_t>(q_dims.size()), numericTypeCode(q), k.data_ptr(),
        k_dims.data(), static_cast<std::uint8_t>(k_dims.size()), numericTypeCode(k), lse.data_ptr(), lse_dims.data(),
        static_cast<std::uint8_t>(lse_dims.size()), cu_seqlens_q.data_ptr(), cu_seqlens_q_dims.data(),
        static_cast<std::uint8_t>(cu_seqlens_q_dims.size()), cu_seqlens_kv.data_ptr(), cu_seqlens_kv_dims.data(),
        static_cast<std::uint8_t>(cu_seqlens_kv_dims.size()), q_causal_offsets_data, q_causal_offsets_dims.data(),
        static_cast<std::uint8_t>(q_causal_offsets_dims.size()), out.data_ptr(), out_dims.data(),
        static_cast<std::uint8_t>(out_dims.size()), denom.data_ptr(), denom_dims.data(),
        static_cast<std::uint8_t>(denom_dims.size()), ratio, softmax_scale, max_seqlen_kv, &required, compute_type);
    TORCH_CHECK(query_status == 0, "flash_train.torch workspace query failed with status ",
                static_cast<unsigned int>(query_status));
    const at::Tensor workspace = torch::empty({static_cast<std::int64_t>(required)}, q.options().dtype(at::kByte));
    const unsigned char status = callDenseAttnScoreThd(
        q.data_ptr(), q_dims.data(), static_cast<std::uint8_t>(q_dims.size()), numericTypeCode(q), k.data_ptr(),
        k_dims.data(), static_cast<std::uint8_t>(k_dims.size()), numericTypeCode(k), lse.data_ptr(), lse_dims.data(),
        static_cast<std::uint8_t>(lse_dims.size()), cu_seqlens_q.data_ptr(), cu_seqlens_q_dims.data(),
        static_cast<std::uint8_t>(cu_seqlens_q_dims.size()), cu_seqlens_kv.data_ptr(), cu_seqlens_kv_dims.data(),
        static_cast<std::uint8_t>(cu_seqlens_kv_dims.size()), q_causal_offsets_data, q_causal_offsets_dims.data(),
        static_cast<std::uint8_t>(q_causal_offsets_dims.size()), out.data_ptr(), out_dims.data(),
        static_cast<std::uint8_t>(out_dims.size()), denom.data_ptr(), denom_dims.data(),
        static_cast<std::uint8_t>(denom_dims.size()), ratio, softmax_scale, max_seqlen_kv,
        (required == 0 ? nullptr : workspace.data_ptr()), required, currentHipStream(), compute_type);
    TORCH_CHECK(status == 0, "flash_train.torch.dense_attn_score_thd failed with status ",
                static_cast<unsigned int>(status));
    return {out, denom};
}

std::vector<at::Tensor> denseIndexerScore(const at::Tensor& q, const at::Tensor& k, const at::Tensor& w,
                                          std::int64_t ratio, double sm_scale) {
    checkDeviceTensor(q, "q");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(q.device().type()).getDevice() == q.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(q.device()));
    checkDeviceTensor(k, "k");
    checkDeviceTensor(w, "w");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && w.dim() == 3,
                "dense_indexer_score expects q (B,Sq,Hq,D), k (B,Sk,1,D), w (B,Sq,Hq)");
    at::Tensor out         = allocatePrivateKernelBuffer({q.size(0), q.size(1), k.size(1)}, q.options().dtype(at::kFloat));
    at::Tensor denom       = allocatePrivateKernelBuffer({q.size(0), q.size(1)}, q.options().dtype(at::kFloat));
    const auto q_dims      = q.sizes().vec();
    const auto k_dims      = k.sizes().vec();
    const auto w_dims      = w.sizes().vec();
    const auto out_dims    = out.sizes().vec();
    const auto denom_dims  = denom.sizes().vec();
    std::uint64_t required = 0;
    TORCH_CHECK((out).scalar_type() == at::kFloat && (denom).scalar_type() == at::kFloat,
                "flash_train.torch: unsupported tensor dtype combination");
    const std::uint8_t compute_type  = computeTypeCode({q.scalar_type(), k.scalar_type(), w.scalar_type()});
    const unsigned char query_status = queryDenseIndexerScore(
        q.data_ptr(), q_dims.data(), static_cast<std::uint8_t>(q_dims.size()), numericTypeCode(q), k.data_ptr(),
        k_dims.data(), static_cast<std::uint8_t>(k_dims.size()), numericTypeCode(k), w.data_ptr(), w_dims.data(),
        static_cast<std::uint8_t>(w_dims.size()), numericTypeCode(w), out.data_ptr(), out_dims.data(),
        static_cast<std::uint8_t>(out_dims.size()), denom.data_ptr(), denom_dims.data(),
        static_cast<std::uint8_t>(denom_dims.size()), ratio, sm_scale, &required, compute_type);
    TORCH_CHECK(query_status == 0, "flash_train.torch workspace query failed with status ",
                static_cast<unsigned int>(query_status));
    const at::Tensor workspace = torch::empty({static_cast<std::int64_t>(required)}, q.options().dtype(at::kByte));
    const unsigned char status = callDenseIndexerScore(
        q.data_ptr(), q_dims.data(), static_cast<std::uint8_t>(q_dims.size()), numericTypeCode(q), k.data_ptr(),
        k_dims.data(), static_cast<std::uint8_t>(k_dims.size()), numericTypeCode(k), w.data_ptr(), w_dims.data(),
        static_cast<std::uint8_t>(w_dims.size()), numericTypeCode(w), out.data_ptr(), out_dims.data(),
        static_cast<std::uint8_t>(out_dims.size()), denom.data_ptr(), denom_dims.data(),
        static_cast<std::uint8_t>(denom_dims.size()), ratio, sm_scale, (required == 0 ? nullptr : workspace.data_ptr()),
        required, currentHipStream(), compute_type);
    TORCH_CHECK(status == 0, "flash_train.torch.dense_indexer_score failed with status ",
                static_cast<unsigned int>(status));
    return {out, denom};
}

std::vector<at::Tensor> denseIndexerScoreThd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& w,
                                             const at::Tensor& cu_seqlens_q, const at::Tensor& cu_seqlens_kv,
                                             std::int64_t ratio, double sm_scale, std::int64_t max_seqlen_kv,
                                             const std::optional<at::Tensor>& q_causal_offsets) {
    checkDeviceTensor(q, "q");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(q.device().type()).getDevice() == q.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(q.device()));
    checkDeviceTensor(k, "k");
    checkDeviceTensor(w, "w");
    checkDeviceTensor(cu_seqlens_q, "cu_seqlens_q");
    checkDeviceTensor(cu_seqlens_kv, "cu_seqlens_kv");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && w.dim() == 2 && max_seqlen_kv > 0,
                "dense_indexer_score_thd expects packed q/k/w and max_seqlen_kv > 0");
    if (q_causal_offsets.has_value()) { checkDeviceTensor(*q_causal_offsets, "q_causal_offsets"); }

    at::Tensor out                    = allocatePrivateKernelBuffer({q.size(0), max_seqlen_kv}, q.options().dtype(at::kFloat));
    at::Tensor denom                  = allocatePrivateKernelBuffer({q.size(0)}, q.options().dtype(at::kFloat));
    const auto q_dims                 = q.sizes().vec();
    const auto k_dims                 = k.sizes().vec();
    const auto w_dims                 = w.sizes().vec();
    const auto cu_seqlens_q_dims      = cu_seqlens_q.sizes().vec();
    const auto cu_seqlens_kv_dims     = cu_seqlens_kv.sizes().vec();
    const auto q_causal_offsets_dims  = (q_causal_offsets.has_value())
                                            ? (*q_causal_offsets).sizes().vec()
                                            : std::vector<std::int64_t>{cu_seqlens_q.size(0) - 1};
    const void* q_causal_offsets_data = (q_causal_offsets.has_value()) ? (*q_causal_offsets).data_ptr() : nullptr;
    const auto q_causal_offsets_type  = (q_causal_offsets.has_value()) ? (*q_causal_offsets).scalar_type() : at::kInt;
    const auto out_dims               = out.sizes().vec();
    const auto denom_dims             = denom.sizes().vec();
    std::uint64_t required            = 0;
    TORCH_CHECK((cu_seqlens_q).scalar_type() == at::kInt && (cu_seqlens_kv).scalar_type() == at::kInt &&
                    q_causal_offsets_type == at::kInt && (out).scalar_type() == at::kFloat &&
                    (denom).scalar_type() == at::kFloat,
                "flash_train.torch: unsupported tensor dtype combination");
    const std::uint8_t compute_type  = computeTypeCode({q.scalar_type(), k.scalar_type(), w.scalar_type()});
    const unsigned char query_status = queryDenseIndexerScoreThd(
        q.data_ptr(), q_dims.data(), static_cast<std::uint8_t>(q_dims.size()), numericTypeCode(q), k.data_ptr(),
        k_dims.data(), static_cast<std::uint8_t>(k_dims.size()), numericTypeCode(k), w.data_ptr(), w_dims.data(),
        static_cast<std::uint8_t>(w_dims.size()), numericTypeCode(w), cu_seqlens_q.data_ptr(), cu_seqlens_q_dims.data(),
        static_cast<std::uint8_t>(cu_seqlens_q_dims.size()), cu_seqlens_kv.data_ptr(), cu_seqlens_kv_dims.data(),
        static_cast<std::uint8_t>(cu_seqlens_kv_dims.size()), q_causal_offsets_data, q_causal_offsets_dims.data(),
        static_cast<std::uint8_t>(q_causal_offsets_dims.size()), out.data_ptr(), out_dims.data(),
        static_cast<std::uint8_t>(out_dims.size()), denom.data_ptr(), denom_dims.data(),
        static_cast<std::uint8_t>(denom_dims.size()), ratio, sm_scale, max_seqlen_kv, &required, compute_type);
    TORCH_CHECK(query_status == 0, "flash_train.torch workspace query failed with status ",
                static_cast<unsigned int>(query_status));
    const at::Tensor workspace = torch::empty({static_cast<std::int64_t>(required)}, q.options().dtype(at::kByte));
    const unsigned char status = callDenseIndexerScoreThd(
        q.data_ptr(), q_dims.data(), static_cast<std::uint8_t>(q_dims.size()), numericTypeCode(q), k.data_ptr(),
        k_dims.data(), static_cast<std::uint8_t>(k_dims.size()), numericTypeCode(k), w.data_ptr(), w_dims.data(),
        static_cast<std::uint8_t>(w_dims.size()), numericTypeCode(w), cu_seqlens_q.data_ptr(), cu_seqlens_q_dims.data(),
        static_cast<std::uint8_t>(cu_seqlens_q_dims.size()), cu_seqlens_kv.data_ptr(), cu_seqlens_kv_dims.data(),
        static_cast<std::uint8_t>(cu_seqlens_kv_dims.size()), q_causal_offsets_data, q_causal_offsets_dims.data(),
        static_cast<std::uint8_t>(q_causal_offsets_dims.size()), out.data_ptr(), out_dims.data(),
        static_cast<std::uint8_t>(out_dims.size()), denom.data_ptr(), denom_dims.data(),
        static_cast<std::uint8_t>(denom_dims.size()), ratio, sm_scale, max_seqlen_kv,
        (required == 0 ? nullptr : workspace.data_ptr()), required, currentHipStream(), compute_type);
    TORCH_CHECK(status == 0, "flash_train.torch.dense_indexer_score_thd failed with status ",
                static_cast<unsigned int>(status));
    return {out, denom};
}

std::vector<at::Tensor> hAggregateBwd(const at::Tensor& grad_aggregated, const at::Tensor& x, const at::Tensor& h_pre) {
    checkDeviceTensor(grad_aggregated, "grad_aggregated");
    checkDeviceTensor(x, "x");
    checkDeviceTensor(h_pre, "h_pre");
    TORCH_CHECK(x.dim() == 4 && h_pre.dim() == 3 && grad_aggregated.dim() == 3,
                "h_aggregate_bwd expects grad (S,B,C), x (S,B,N,C), h_pre (S,B,N)");
    const auto device = grad_aggregated.device();
    TORCH_CHECK(x.device() == device && h_pre.device() == device, "all operands must be on the same device");
    const auto dtype = x.scalar_type();
    TORCH_CHECK(h_pre.scalar_type() == at::kFloat ||
                    (h_pre.scalar_type() == dtype && (dtype == at::kBFloat16 || dtype == at::kHalf)),
                "flash_train.torch: unsupported tensor dtype combination");
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(device.type()).getDevice() == device
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(device));
    at::Tensor grad_x               = allocatePrivateKernelBuffer(x.sizes(), x.options());
    at::Tensor grad_h               = allocatePrivateKernelBuffer(h_pre.sizes(), h_pre.options());
    const auto grad_aggregated_dims = grad_aggregated.sizes();
    const auto x_dims = x.sizes();
    const auto h_pre_dims = h_pre.sizes();
    TORCH_CHECK(grad_x.device() == grad_aggregated.device(), "all operands must be on the same device");
    const auto grad_x_dims = grad_x.sizes();
    TORCH_CHECK(grad_h.device() == grad_aggregated.device(), "all operands must be on the same device");
    const auto grad_h_pre_dims = grad_h.sizes();
    const std::uint8_t compute_type = numericTypeCodeFp32();
    at::Tensor workspace;
    const auto status = callHAggregateBwd(
            grad_aggregated.data_ptr(), grad_aggregated_dims.data(), static_cast<std::uint8_t>(grad_aggregated_dims.size()),
            numericTypeCode(grad_aggregated), x.data_ptr(), x_dims.data(), static_cast<std::uint8_t>(x_dims.size()),
            numericTypeCode(x), h_pre.data_ptr(), h_pre_dims.data(), static_cast<std::uint8_t>(h_pre_dims.size()), numericTypeCode(h_pre),
            grad_x.data_ptr(), grad_x_dims.data(), static_cast<std::uint8_t>(grad_x_dims.size()), numericTypeCode(grad_x),
            grad_h.data_ptr(), grad_h_pre_dims.data(), static_cast<std::uint8_t>(grad_h_pre_dims.size()),
            currentHipStream(), compute_type, [&](std::uint64_t bytes) {
                workspace = allocatePrivateKernelBuffer({static_cast<std::int64_t>(bytes)}, x.options().dtype(at::kByte));
                return workspace.data_ptr();
            });
    TORCH_CHECK(status == 0, "flash_train.torch.h_aggregate_bwd failed with status ",
                static_cast<unsigned int>(status));
    return {grad_x, grad_h};
}

at::Tensor hAggregateFwd(const at::Tensor& x, const at::Tensor& h_pre,
                         const std::optional<at::Tensor>& out) {
    checkDeviceTensor(x, "x");
    checkDeviceTensor(h_pre, "h_pre");
    TORCH_CHECK(x.dim() == 4 && h_pre.dim() == 3, "h_aggregate_fwd expects x (S,B,N,C) and h_pre (S,B,N)");
    const auto device = x.device();
    TORCH_CHECK(h_pre.device() == device, "all operands must be on the same device");
    const bool bf16_mapping = x.scalar_type() == at::kBFloat16 && h_pre.scalar_type() == at::kBFloat16;
    TORCH_CHECK(h_pre.scalar_type() == at::kFloat || bf16_mapping,
                "flash_train.torch: unsupported tensor dtype combination");
    const std::array<std::int64_t, 3> shape{x.size(0), x.size(1), x.size(3)};
    if (out) {
        TORCH_CHECK(out->sizes() == at::IntArrayRef(shape), "out must have shape (S,B,C)");
        TORCH_CHECK(out->scalar_type() == x.scalar_type() && out->device() == x.device(),
                    "out dtype and device must match x");
        TORCH_CHECK(out->is_contiguous() && !out->requires_grad(),
                    "out must be contiguous and detached");
        at::assert_no_overlap(*out, x);
        at::assert_no_overlap(*out, h_pre);
    }
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(device.type()).getDevice() == device
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(device));
    const at::Tensor aggregated = out ? *out : allocatePrivateKernelBuffer(shape, x.options());
    at::Tensor widened_mapping;
    if (bf16_mapping) {
        const char* arch = at::cuda::getDeviceProperties(x.get_device())->gcnArchName;
        if (std::strncmp(arch, "gfx938", 6) != 0 || (arch[6] != '\0' && arch[6] != ':')) {
            widened_mapping = h_pre.to(at::kFloat);
        }
    }
    const auto& mapping = widened_mapping.defined() ? widened_mapping : h_pre;
    const auto x_dims     = x.sizes();
    const auto h_pre_dims = mapping.sizes();
    TORCH_CHECK(aggregated.device() == x.device(), "all operands must be on the same device");
    const auto aggregated_dims = aggregated.sizes();
    const std::uint8_t compute_type = numericTypeCodeFp32();
    const unsigned char status      = callHAggregateFwd(
        x.data_ptr(), x_dims.data(), static_cast<std::uint8_t>(x_dims.size()), numericTypeCode(x), mapping.data_ptr(),
        h_pre_dims.data(), static_cast<std::uint8_t>(h_pre_dims.size()), numericTypeCode(mapping),
        aggregated.data_ptr(), aggregated_dims.data(),
        static_cast<std::uint8_t>(aggregated_dims.size()), numericTypeCode(aggregated), currentHipStream(), compute_type);
    TORCH_CHECK(status == 0, "flash_train.torch.h_aggregate_fwd failed with status ",
                static_cast<unsigned int>(status));
    return aggregated;
}

std::vector<at::Tensor> hPostBdaBwd(const at::Tensor& grad_output, const at::Tensor& residual, const at::Tensor& x,
                                    const at::Tensor& h_res, const at::Tensor& h_post,
                                    const std::optional<at::Tensor>& bias, bool want_bias_gradient, bool bias_from_stored_x) {
    checkDeviceTensor(grad_output, "grad_output");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(grad_output.device().type()).getDevice() ==
                                                        grad_output.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(grad_output.device()));
    checkDeviceTensor(residual, "residual");
    checkDeviceTensor(x, "x");
    checkDeviceTensor(h_res, "h_res");
    checkDeviceTensor(h_post, "h_post");
    if (bias.has_value()) { checkDeviceTensor(*bias, "bias"); }
    TORCH_CHECK(
        h_res.dim() == 4 && residual.dim() == 4 && h_post.dim() == 3 && x.dim() == 3,
        "h_post_bda_bwd expects grad (S,B,N,C), residual (S,B,N,C), x (S,B,C), h_res (S,B,N,N), " "h_post (S,B,N)");
    const std::int64_t channels = residual.size(3);
    at::Tensor grad_residual    = allocatePrivateKernelBuffer(residual.sizes(), residual.options());
    at::Tensor grad_x           = allocatePrivateKernelBuffer(x.sizes(), x.options());
    at::Tensor grad_h_res       = allocatePrivateKernelBuffer(h_res.sizes(), h_res.options());
    at::Tensor grad_h_post      = allocatePrivateKernelBuffer(h_post.sizes(), h_post.options());
    const bool stored_bias = bias_from_stored_x && bias.has_value();
    const bool reduce_bias = want_bias_gradient || stored_bias;
    const at::Tensor grad_bias = reduce_bias
        ? allocatePrivateKernelBuffer({channels}, residual.options().dtype(stored_bias ? x.scalar_type() : at::kFloat))
        : at::Tensor{};
    const auto grad_output_dims = grad_output.sizes();
    TORCH_CHECK(residual.device() == grad_output.device(), "all operands must be on the same device");
    const auto residual_dims = residual.sizes();
    TORCH_CHECK(x.device() == grad_output.device(), "all operands must be on the same device");
    const auto x_dims = x.sizes();
    if (bias.has_value()) {
        TORCH_CHECK((*bias).device() == grad_output.device(), "all operands must be on the same device");
    }
    const auto bias_dims  = (bias.has_value()) ? bias->sizes() : at::IntArrayRef(channels);
    const void* bias_data = (bias.has_value()) ? (*bias).data_ptr() : nullptr;
    const auto bias_type  = (bias.has_value()) ? (*bias).scalar_type() : at::kFloat;
    TORCH_CHECK(h_res.device() == grad_output.device(), "all operands must be on the same device");
    const auto h_res_dims = h_res.sizes();
    TORCH_CHECK(h_post.device() == grad_output.device(), "all operands must be on the same device");
    const auto h_post_dims = h_post.sizes();
    const auto grad_residual_dims = grad_residual.sizes();
    const auto grad_x_dims = grad_x.sizes();
    const auto grad_h_res_dims = grad_h_res.sizes();
    const auto grad_h_post_dims = grad_h_post.sizes();
    const auto grad_bias_dims  = (reduce_bias) ? grad_bias.sizes() : at::IntArrayRef(channels);
    const void* grad_bias_data = (reduce_bias) ? grad_bias.data_ptr() : nullptr;
    const auto grad_bias_type  = reduce_bias ? numericTypeCode(grad_bias) : numericTypeCodeFp32();
    TORCH_CHECK(bias_type == at::kFloat,
                "flash_train.torch: unsupported tensor dtype combination");
    const std::uint8_t compute_type =
        computeTypeCode({grad_output.scalar_type(), residual.scalar_type(), x.scalar_type()}, false);
    at::Tensor workspace;
    const auto status = callHPostBdaBwd(
            grad_output.data_ptr(), grad_output_dims.data(), static_cast<std::uint8_t>(grad_output_dims.size()),
            numericTypeCode(grad_output), residual.data_ptr(), residual_dims.data(),
            static_cast<std::uint8_t>(residual_dims.size()), numericTypeCode(residual), x.data_ptr(), x_dims.data(),
            static_cast<std::uint8_t>(x_dims.size()), numericTypeCode(x), bias_data, bias_dims.data(),
            static_cast<std::uint8_t>(bias_dims.size()), h_res.data_ptr(), h_res_dims.data(),
            static_cast<std::uint8_t>(h_res_dims.size()), numericTypeCode(h_res), h_post.data_ptr(), h_post_dims.data(),
            static_cast<std::uint8_t>(h_post_dims.size()), numericTypeCode(h_post), grad_residual.data_ptr(),
            grad_residual_dims.data(), static_cast<std::uint8_t>(grad_residual_dims.size()), numericTypeCode(grad_residual),
            grad_x.data_ptr(), grad_x_dims.data(), static_cast<std::uint8_t>(grad_x_dims.size()), numericTypeCode(grad_x),
            grad_h_res.data_ptr(), grad_h_res_dims.data(), static_cast<std::uint8_t>(grad_h_res_dims.size()),
            numericTypeCode(grad_h_res), grad_h_post.data_ptr(), grad_h_post_dims.data(),
            static_cast<std::uint8_t>(grad_h_post_dims.size()), numericTypeCode(grad_h_post), grad_bias_data,
            grad_bias_dims.data(), static_cast<std::uint8_t>(grad_bias_dims.size()), grad_bias_type,
            currentHipStream(), compute_type, [&](std::uint64_t bytes) {
                workspace = allocatePrivateKernelBuffer({static_cast<std::int64_t>(bytes)}, x.options().dtype(at::kByte));
                return workspace.data_ptr();
            });
    TORCH_CHECK(status == 0, "flash_train.torch.h_post_bda_bwd failed with status ", static_cast<unsigned int>(status));
    return {grad_residual, grad_x, grad_h_res, grad_h_post, grad_bias};
}

at::Tensor hPostBdaFwd(const at::Tensor& h_res, const at::Tensor& residual, const at::Tensor& h_post,
                       const at::Tensor& x, const std::optional<at::Tensor>& bias) {
    checkDeviceTensor(h_res, "h_res");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(h_res.device().type()).getDevice() ==
                                                        h_res.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(h_res.device()));
    checkDeviceTensor(residual, "residual");
    checkDeviceTensor(h_post, "h_post");
    checkDeviceTensor(x, "x");
    if (bias.has_value()) { checkDeviceTensor(*bias, "bias"); }
    TORCH_CHECK(h_res.dim() == 4 && residual.dim() == 4 && h_post.dim() == 3 && x.dim() == 3,
                "h_post_bda_fwd expects h_res (S,B,N,N), residual (S,B,N,C), h_post (S,B,N), x (S,B,C)");
    at::Tensor output     = allocatePrivateKernelBuffer(residual.sizes(), residual.options());
    const auto h_res_dims = h_res.sizes();
    TORCH_CHECK(residual.device() == h_res.device(), "all operands must be on the same device");
    const auto residual_dims = residual.sizes();
    TORCH_CHECK(h_post.device() == h_res.device(), "all operands must be on the same device");
    const auto h_post_dims = h_post.sizes();
    TORCH_CHECK(x.device() == h_res.device(), "all operands must be on the same device");
    const auto x_dims = x.sizes();
    if (bias.has_value()) {
        TORCH_CHECK((*bias).device() == h_res.device(), "all operands must be on the same device");
    }
    const auto channels   = residual.size(3);
    const auto bias_dims  = bias ? bias->sizes() : at::IntArrayRef(channels);
    const void* bias_data = (bias.has_value()) ? (*bias).data_ptr() : nullptr;
    const auto bias_type  = (bias.has_value()) ? (*bias).scalar_type() : at::kFloat;
    TORCH_CHECK(output.device() == h_res.device(), "all operands must be on the same device");
    const auto output_dims = output.sizes();
    TORCH_CHECK(bias_type == at::kFloat, "flash_train.torch: unsupported tensor dtype combination");
    const std::uint8_t compute_type =
        computeTypeCode({residual.scalar_type(), x.scalar_type(), output.scalar_type()}, false);
    const unsigned char status = callHPostBdaFwd(
        h_res.data_ptr(), h_res_dims.data(), static_cast<std::uint8_t>(h_res_dims.size()), numericTypeCode(h_res),
        residual.data_ptr(), residual_dims.data(), static_cast<std::uint8_t>(residual_dims.size()),
        numericTypeCode(residual), h_post.data_ptr(), h_post_dims.data(), static_cast<std::uint8_t>(h_post_dims.size()),
        numericTypeCode(h_post), x.data_ptr(), x_dims.data(), static_cast<std::uint8_t>(x_dims.size()),
        numericTypeCode(x), bias_data, bias_dims.data(), static_cast<std::uint8_t>(bias_dims.size()), output.data_ptr(),
        output_dims.data(), static_cast<std::uint8_t>(output_dims.size()), numericTypeCode(output), currentHipStream(),
        compute_type);
    TORCH_CHECK(status == 0, "flash_train.torch.h_post_bda_fwd failed with status ", static_cast<unsigned int>(status));
    return output;
}

// Read CPU scalars now and pass FP32 device scalars through to the HIP producer.
std::pair<double, at::Tensor> denseGradLoss(const py::object& value, const at::Tensor& query) {
    if (!THPVariable_Check(value.ptr())) { return {value.cast<double>(), at::Tensor{}}; }
    auto scalar = value.cast<at::Tensor>();
    TORCH_CHECK(scalar.numel() == 1, "grad_loss must contain one element");
    if (scalar.is_cuda() && scalar.scalar_type() == at::kFloat) {
        TORCH_CHECK(scalar.device() == query.device(), "grad_loss must be on the query device");
        return {0.0, scalar};
    }
    return {scalar.item<double>(), at::Tensor{}};
}

std::vector<at::Tensor> indexerBwdDense(const at::Tensor& index_q, const at::Tensor& weights, const at::Tensor& index_k,
                                        const at::Tensor& attn_score, const at::Tensor& attn_l1norm,
                                        const at::Tensor& index_score, const at::Tensor& index_lse, double sm_scale,
                                        double loss_coeff, const py::object& grad_loss, std::int64_t ratio) {
    checkDeviceTensor(index_q, "index_q");
    const auto [grad_value, grad_tensor] = denseGradLoss(grad_loss, index_q);
    const void* grad_device = grad_tensor.defined() ? grad_tensor.data_ptr() : nullptr;
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(index_q.device().type()).getDevice() ==
                                                        index_q.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(index_q.device()));
    checkDeviceTensor(weights, "weights");
    checkDeviceTensor(index_k, "index_k");
    checkDeviceTensor(attn_score, "attn_score");
    checkDeviceTensor(attn_l1norm, "attn_l1norm");
    checkDeviceTensor(index_score, "index_score");
    checkDeviceTensor(index_lse, "index_lse");
    TORCH_CHECK(index_q.dim() == 4 && weights.dim() == 3 && index_k.dim() == 3 && attn_score.dim() == 3 &&
                    index_lse.dim() == 2,
                "indexer_bwd_dense expects index_q (B,Sq,H,D), weights (B,Sq,H), index_k (B,Sk,D), "
                "attn_score/index_score (B,Sq,Sk), attn_l1norm (B,Sq), index_lse (B,Sq)");
    at::Tensor dq                    = torch::empty_like(index_q);
    at::Tensor dw                    = torch::empty_like(weights);
    at::Tensor dk                    = torch::empty_like(index_k);
    const auto index_q_dims          = index_q.sizes().vec();
    const auto weights_dims          = weights.sizes().vec();
    const auto index_k_dims          = index_k.sizes().vec();
    const auto attn_score_dims       = attn_score.sizes().vec();
    const auto attn_l1norm_dims      = attn_l1norm.sizes().vec();
    const auto index_score_dims      = index_score.sizes().vec();
    const auto index_lse_dims        = index_lse.sizes().vec();
    const auto grad_index_score_dims = index_score.sizes().vec();
    const auto dq_dims               = dq.sizes().vec();
    const auto dw_dims               = dw.sizes().vec();
    const auto dk_dims               = dk.sizes().vec();
    std::uint64_t required           = 0;
    TORCH_CHECK((attn_score).scalar_type() == at::kFloat && (attn_l1norm).scalar_type() == at::kFloat &&
                    (index_score).scalar_type() == at::kFloat && (index_lse).scalar_type() == at::kFloat,
                "flash_train.torch: unsupported tensor dtype combination");
    const std::uint8_t compute_type =
        computeTypeCode({index_q.scalar_type(), weights.scalar_type(), index_k.scalar_type(), dq.scalar_type(),
                         dw.scalar_type(), dk.scalar_type()});
    const unsigned char query_status = queryIndexerBwdDense(
        index_q.data_ptr(), index_q_dims.data(), static_cast<std::uint8_t>(index_q_dims.size()),
        numericTypeCode(index_q), weights.data_ptr(), weights_dims.data(),
        static_cast<std::uint8_t>(weights_dims.size()), numericTypeCode(weights), index_k.data_ptr(),
        index_k_dims.data(), static_cast<std::uint8_t>(index_k_dims.size()), numericTypeCode(index_k),
        attn_score.data_ptr(), attn_score_dims.data(), static_cast<std::uint8_t>(attn_score_dims.size()),
        attn_l1norm.data_ptr(), attn_l1norm_dims.data(), static_cast<std::uint8_t>(attn_l1norm_dims.size()),
        index_score.data_ptr(), index_score_dims.data(), static_cast<std::uint8_t>(index_score_dims.size()),
        index_lse.data_ptr(), index_lse_dims.data(), static_cast<std::uint8_t>(index_lse_dims.size()),
        index_score.data_ptr(), grad_index_score_dims.data(), static_cast<std::uint8_t>(grad_index_score_dims.size()),
        dq.data_ptr(), dq_dims.data(), static_cast<std::uint8_t>(dq_dims.size()), numericTypeCode(dq), dw.data_ptr(),
        dw_dims.data(), static_cast<std::uint8_t>(dw_dims.size()), numericTypeCode(dw), dk.data_ptr(), dk_dims.data(),
        static_cast<std::uint8_t>(dk_dims.size()), numericTypeCode(dk), sm_scale, loss_coeff, grad_value, grad_device, ratio,
        &required, compute_type);
    TORCH_CHECK(query_status == 0, "flash_train.torch workspace query failed with status ",
                static_cast<unsigned int>(query_status));
    const at::Tensor workspace = torch::empty({static_cast<std::int64_t>(required)}, dq.options().dtype(at::kByte));
    const unsigned char status = callIndexerBwdDense(
        index_q.data_ptr(), index_q_dims.data(), static_cast<std::uint8_t>(index_q_dims.size()),
        numericTypeCode(index_q), weights.data_ptr(), weights_dims.data(),
        static_cast<std::uint8_t>(weights_dims.size()), numericTypeCode(weights), index_k.data_ptr(),
        index_k_dims.data(), static_cast<std::uint8_t>(index_k_dims.size()), numericTypeCode(index_k),
        attn_score.data_ptr(), attn_score_dims.data(), static_cast<std::uint8_t>(attn_score_dims.size()),
        attn_l1norm.data_ptr(), attn_l1norm_dims.data(), static_cast<std::uint8_t>(attn_l1norm_dims.size()),
        index_score.data_ptr(), index_score_dims.data(), static_cast<std::uint8_t>(index_score_dims.size()),
        index_lse.data_ptr(), index_lse_dims.data(), static_cast<std::uint8_t>(index_lse_dims.size()),
        index_score.data_ptr(), grad_index_score_dims.data(), static_cast<std::uint8_t>(grad_index_score_dims.size()),
        dq.data_ptr(), dq_dims.data(), static_cast<std::uint8_t>(dq_dims.size()), numericTypeCode(dq), dw.data_ptr(),
        dw_dims.data(), static_cast<std::uint8_t>(dw_dims.size()), numericTypeCode(dw), dk.data_ptr(), dk_dims.data(),
        static_cast<std::uint8_t>(dk_dims.size()), numericTypeCode(dk), sm_scale, loss_coeff, grad_value, grad_device, ratio,
        (required == 0 ? nullptr : workspace.data_ptr()), required, currentHipStream(), compute_type);
    TORCH_CHECK(status == 0, "flash_train.torch.indexer_bwd_dense failed with status ",
                static_cast<unsigned int>(status));
    return {index_score, dq, dw, dk};
}

std::vector<at::Tensor> indexerBwdDenseThd(const at::Tensor& index_q, const at::Tensor& weights,
                                           const at::Tensor& index_k, const at::Tensor& attn_score,
                                           const at::Tensor& attn_l1norm, const at::Tensor& index_score,
                                           const at::Tensor& index_lse, const at::Tensor& cu_seqlens_q,
                                           const at::Tensor& cu_seqlens_k, double sm_scale, double loss_coeff,
                                           const py::object& grad_loss, std::int64_t ratio,
                                           const std::optional<at::Tensor>& q_causal_offsets) {
    checkDeviceTensor(index_q, "index_q");
    const auto [grad_value, grad_tensor] = denseGradLoss(grad_loss, index_q);
    const void* grad_device = grad_tensor.defined() ? grad_tensor.data_ptr() : nullptr;
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(index_q.device().type()).getDevice() ==
                                                        index_q.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(index_q.device()));
    checkDeviceTensor(weights, "weights");
    checkDeviceTensor(index_k, "index_k");
    checkDeviceTensor(attn_score, "attn_score");
    checkDeviceTensor(attn_l1norm, "attn_l1norm");
    checkDeviceTensor(index_score, "index_score");
    checkDeviceTensor(index_lse, "index_lse");
    checkDeviceTensor(cu_seqlens_q, "cu_seqlens_q");
    checkDeviceTensor(cu_seqlens_k, "cu_seqlens_k");
    if (q_causal_offsets.has_value()) { checkDeviceTensor(*q_causal_offsets, "q_causal_offsets"); }
    TORCH_CHECK(index_q.dim() == 3 && weights.dim() == 2 && index_k.dim() == 2 && attn_score.dim() == 2 &&
                    index_lse.dim() == 1,
                "indexer_bwd_dense_thd expects packed index_q (total_q,H,D), weights (total_q,H), "
                "index_k (total_k,D), attn_score/index_score (total_q,max_sk), index_lse (total_q)");
    at::Tensor dq                     = torch::empty_like(index_q);
    at::Tensor dw                     = torch::empty_like(weights);
    at::Tensor dk                     = torch::empty_like(index_k);
    const auto index_q_dims           = index_q.sizes().vec();
    const auto weights_dims           = weights.sizes().vec();
    const auto index_k_dims           = index_k.sizes().vec();
    const auto attn_score_dims        = attn_score.sizes().vec();
    const auto attn_l1norm_dims       = attn_l1norm.sizes().vec();
    const auto index_score_dims       = index_score.sizes().vec();
    const auto index_lse_dims         = index_lse.sizes().vec();
    const auto cu_seqlens_q_dims      = cu_seqlens_q.sizes().vec();
    const auto cu_seqlens_k_dims      = cu_seqlens_k.sizes().vec();
    const auto q_causal_offsets_dims  = (q_causal_offsets.has_value())
                                            ? (*q_causal_offsets).sizes().vec()
                                            : std::vector<std::int64_t>{cu_seqlens_q.size(0) - 1};
    const void* q_causal_offsets_data = (q_causal_offsets.has_value()) ? (*q_causal_offsets).data_ptr() : nullptr;
    const auto q_causal_offsets_type  = (q_causal_offsets.has_value()) ? (*q_causal_offsets).scalar_type() : at::kInt;
    const auto grad_index_score_dims  = index_score.sizes().vec();
    const auto dq_dims                = dq.sizes().vec();
    const auto dw_dims                = dw.sizes().vec();
    const auto dk_dims                = dk.sizes().vec();
    std::uint64_t required            = 0;
    TORCH_CHECK((attn_score).scalar_type() == at::kFloat && (attn_l1norm).scalar_type() == at::kFloat &&
                    (index_score).scalar_type() == at::kFloat && (index_lse).scalar_type() == at::kFloat &&
                    (cu_seqlens_q).scalar_type() == at::kInt && (cu_seqlens_k).scalar_type() == at::kInt &&
                    q_causal_offsets_type == at::kInt,
                "flash_train.torch: unsupported tensor dtype combination");
    const std::uint8_t compute_type =
        computeTypeCode({index_q.scalar_type(), weights.scalar_type(), index_k.scalar_type(), dq.scalar_type(),
                         dw.scalar_type(), dk.scalar_type()});
    const unsigned char query_status = queryIndexerBwdDenseThd(
        index_q.data_ptr(), index_q_dims.data(), static_cast<std::uint8_t>(index_q_dims.size()),
        numericTypeCode(index_q), weights.data_ptr(), weights_dims.data(),
        static_cast<std::uint8_t>(weights_dims.size()), numericTypeCode(weights), index_k.data_ptr(),
        index_k_dims.data(), static_cast<std::uint8_t>(index_k_dims.size()), numericTypeCode(index_k),
        attn_score.data_ptr(), attn_score_dims.data(), static_cast<std::uint8_t>(attn_score_dims.size()),
        attn_l1norm.data_ptr(), attn_l1norm_dims.data(), static_cast<std::uint8_t>(attn_l1norm_dims.size()),
        index_score.data_ptr(), index_score_dims.data(), static_cast<std::uint8_t>(index_score_dims.size()),
        index_lse.data_ptr(), index_lse_dims.data(), static_cast<std::uint8_t>(index_lse_dims.size()),
        cu_seqlens_q.data_ptr(), cu_seqlens_q_dims.data(), static_cast<std::uint8_t>(cu_seqlens_q_dims.size()),
        cu_seqlens_k.data_ptr(), cu_seqlens_k_dims.data(), static_cast<std::uint8_t>(cu_seqlens_k_dims.size()),
        q_causal_offsets_data, q_causal_offsets_dims.data(), static_cast<std::uint8_t>(q_causal_offsets_dims.size()),
        index_score.data_ptr(), grad_index_score_dims.data(), static_cast<std::uint8_t>(grad_index_score_dims.size()),
        dq.data_ptr(), dq_dims.data(), static_cast<std::uint8_t>(dq_dims.size()), numericTypeCode(dq), dw.data_ptr(),
        dw_dims.data(), static_cast<std::uint8_t>(dw_dims.size()), numericTypeCode(dw), dk.data_ptr(), dk_dims.data(),
        static_cast<std::uint8_t>(dk_dims.size()), numericTypeCode(dk), sm_scale, loss_coeff, grad_value, grad_device, ratio,
        &required, compute_type);
    TORCH_CHECK(query_status == 0, "flash_train.torch workspace query failed with status ",
                static_cast<unsigned int>(query_status));
    const at::Tensor workspace = torch::empty({static_cast<std::int64_t>(required)}, dq.options().dtype(at::kByte));
    const unsigned char status = callIndexerBwdDenseThd(
        index_q.data_ptr(), index_q_dims.data(), static_cast<std::uint8_t>(index_q_dims.size()),
        numericTypeCode(index_q), weights.data_ptr(), weights_dims.data(),
        static_cast<std::uint8_t>(weights_dims.size()), numericTypeCode(weights), index_k.data_ptr(),
        index_k_dims.data(), static_cast<std::uint8_t>(index_k_dims.size()), numericTypeCode(index_k),
        attn_score.data_ptr(), attn_score_dims.data(), static_cast<std::uint8_t>(attn_score_dims.size()),
        attn_l1norm.data_ptr(), attn_l1norm_dims.data(), static_cast<std::uint8_t>(attn_l1norm_dims.size()),
        index_score.data_ptr(), index_score_dims.data(), static_cast<std::uint8_t>(index_score_dims.size()),
        index_lse.data_ptr(), index_lse_dims.data(), static_cast<std::uint8_t>(index_lse_dims.size()),
        cu_seqlens_q.data_ptr(), cu_seqlens_q_dims.data(), static_cast<std::uint8_t>(cu_seqlens_q_dims.size()),
        cu_seqlens_k.data_ptr(), cu_seqlens_k_dims.data(), static_cast<std::uint8_t>(cu_seqlens_k_dims.size()),
        q_causal_offsets_data, q_causal_offsets_dims.data(), static_cast<std::uint8_t>(q_causal_offsets_dims.size()),
        index_score.data_ptr(), grad_index_score_dims.data(), static_cast<std::uint8_t>(grad_index_score_dims.size()),
        dq.data_ptr(), dq_dims.data(), static_cast<std::uint8_t>(dq_dims.size()), numericTypeCode(dq), dw.data_ptr(),
        dw_dims.data(), static_cast<std::uint8_t>(dw_dims.size()), numericTypeCode(dw), dk.data_ptr(), dk_dims.data(),
        static_cast<std::uint8_t>(dk_dims.size()), numericTypeCode(dk), sm_scale, loss_coeff, grad_value, grad_device, ratio,
        (required == 0 ? nullptr : workspace.data_ptr()), required, currentHipStream(), compute_type);
    TORCH_CHECK(status == 0, "flash_train.torch.indexer_bwd_dense_thd failed with status ",
                static_cast<unsigned int>(status));
    return {index_score, dq, dw, dk};
}

std::vector<at::Tensor> indexerBwdSparse(const at::Tensor& index_q, const at::Tensor& weights,
                                         const at::Tensor& index_k, const at::Tensor& attn_score,
                                         const at::Tensor& index_score, const at::Tensor& topk_indices, double sm_scale,
                                         double loss_coeff, const py::object& grad_loss, bool topk_indices_global) {
    checkDeviceTensor(index_q, "index_q");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(index_q.device().type()).getDevice() ==
                                                        index_q.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(index_q.device()));
    checkDeviceTensor(weights, "weights");
    checkDeviceTensor(index_k, "index_k");
    checkDeviceTensor(attn_score, "attn_score");
    checkDeviceTensor(index_score, "index_score");
    checkDeviceTensor(topk_indices, "topk_indices");
    TORCH_CHECK(index_q.dim() == 4 && weights.dim() == 3 && index_k.dim() == 3 && attn_score.dim() == 3,
                "indexer_bwd_sparse expects index_q (B,Sq,H,D), weights (B,Sq,H), index_k (B,Sk,D), "
                "attn_score/index_score/topk_idxs (B,Sq,topk)");
    // Keep GPU scale tensors on the stream: converting one to double calls item()
    // and synchronizes all preceding work before this backward can be submitted.
    double grad_loss_value     = 1.0;
    const void* grad_loss_data = nullptr;
    at::Tensor grad_loss_tensor;
    if (THPVariable_Check(grad_loss.ptr())) {
        grad_loss_tensor = grad_loss.cast<at::Tensor>();
        TORCH_CHECK(grad_loss_tensor.numel() == 1, "grad_loss must contain one element");
        const bool bf16 = index_q.scalar_type() == at::kBFloat16 && weights.scalar_type() == at::kBFloat16 &&
                          index_k.scalar_type() == at::kBFloat16;
        const char* deterministic = std::getenv("USE_DETERMINISTIC");
        const bool ordered_wide = deterministic && std::strcmp(deterministic, "1") == 0 &&
            index_q.size(0) == 1 && index_k.size(1) >= 16384 && index_k.size(1) < (1 << 20) - 1 &&
            topk_indices.dim() == 3 && topk_indices.size(2) > 0 && topk_indices.size(2) <= 2048;
        if (grad_loss_tensor.is_cuda() && grad_loss_tensor.scalar_type() == at::kFloat && (bf16 || ordered_wide)) {
            TORCH_CHECK(grad_loss_tensor.device() == index_q.device(), "grad_loss must be on the query device");
            grad_loss_data = grad_loss_tensor.data_ptr();
        } else {
            grad_loss_value = grad_loss_tensor.item<double>();
        }
    } else {
        grad_loss_value = grad_loss.cast<double>();
    }
    at::Tensor dq                   = torch::empty_like(index_q);
    at::Tensor dw                   = torch::empty_like(weights);
    at::Tensor dk                   = torch::empty_like(index_k);
    const auto index_q_dims         = index_q.sizes().vec();
    const auto weights_dims         = weights.sizes().vec();
    const auto index_k_dims         = index_k.sizes().vec();
    const auto attn_score_dims      = attn_score.sizes().vec();
    const auto index_score_dims     = index_score.sizes().vec();
    const auto topk_indices_dims    = topk_indices.sizes().vec();
    const auto grad_attn_score_dims = attn_score.sizes().vec();
    const auto dq_dims              = dq.sizes().vec();
    const auto dw_dims              = dw.sizes().vec();
    const auto dk_dims              = dk.sizes().vec();
    std::uint64_t required          = 0;
    TORCH_CHECK((attn_score).scalar_type() == at::kFloat && (index_score).scalar_type() == at::kFloat &&
                    (topk_indices).scalar_type() == at::kInt,
                "flash_train.torch: unsupported tensor dtype combination");
    const std::uint8_t compute_type =
        computeTypeCode({index_q.scalar_type(), weights.scalar_type(), index_k.scalar_type(), dq.scalar_type(),
                         dw.scalar_type(), dk.scalar_type()});
    const unsigned char query_status = queryIndexerBwdSparse(
        index_q.data_ptr(), index_q_dims.data(), static_cast<std::uint8_t>(index_q_dims.size()),
        numericTypeCode(index_q), weights.data_ptr(), weights_dims.data(),
        static_cast<std::uint8_t>(weights_dims.size()), numericTypeCode(weights), index_k.data_ptr(),
        index_k_dims.data(), static_cast<std::uint8_t>(index_k_dims.size()), numericTypeCode(index_k),
        attn_score.data_ptr(), attn_score_dims.data(), static_cast<std::uint8_t>(attn_score_dims.size()),
        index_score.data_ptr(), index_score_dims.data(), static_cast<std::uint8_t>(index_score_dims.size()),
        topk_indices.data_ptr(), topk_indices_dims.data(), static_cast<std::uint8_t>(topk_indices_dims.size()),
        attn_score.data_ptr(), grad_attn_score_dims.data(), static_cast<std::uint8_t>(grad_attn_score_dims.size()),
        dq.data_ptr(), dq_dims.data(), static_cast<std::uint8_t>(dq_dims.size()), numericTypeCode(dq), dw.data_ptr(),
        dw_dims.data(), static_cast<std::uint8_t>(dw_dims.size()), numericTypeCode(dw), dk.data_ptr(), dk_dims.data(),
        static_cast<std::uint8_t>(dk_dims.size()), numericTypeCode(dk), sm_scale, loss_coeff, grad_loss_value,
        topk_indices_global, &required, grad_loss_data, compute_type);
    TORCH_CHECK(query_status == 0, "flash_train.torch workspace query failed with status ",
                static_cast<unsigned int>(query_status));
    const auto workspace_shape = {static_cast<std::int64_t>(required)};
    const auto workspace_options = dq.options().dtype(at::kByte);
    // The ordered BF16 K512 primitive initializes its private workspace regions.
    const bool ordered_private = (index_k.size(1) == 1024 || index_k.size(1) == 2048) && [&] {
        const char* deterministic = std::getenv("USE_DETERMINISTIC");
        const auto addresses = reinterpret_cast<std::uintptr_t>(index_q.data_ptr()) |
                               reinterpret_cast<std::uintptr_t>(weights.data_ptr()) |
                               reinterpret_cast<std::uintptr_t>(index_k.data_ptr());
        return deterministic && std::strcmp(deterministic, "1") == 0 &&
            std::isfinite(static_cast<float>(sm_scale)) && (addresses & 15) == 0;
    }();
    const bool compact_bf16_indexer = index_q.scalar_type() == at::kBFloat16 &&
        weights.scalar_type() == at::kBFloat16 && index_k.scalar_type() == at::kBFloat16 &&
        index_q.size(0) == 1 && index_q.size(1) == 4096 && index_q.size(2) == 64 &&
        index_q.size(3) == 128 && (index_k.size(1) == 1024 || ordered_private) && topk_indices.size(2) == 512 &&
        !topk_indices_global;
    const bool use_private_workspace = compact_bf16_indexer && [&] {
        const char* arch = at::cuda::getDeviceProperties(index_q.get_device())->gcnArchName;
        return (std::strncmp(arch, "gfx936", 6) == 0 ||
                (ordered_private && std::strncmp(arch, "gfx938", 6) == 0)) && (arch[6] == '\0' || arch[6] == ':');
    }();
    const at::Tensor workspace = use_private_workspace
        ? allocatePrivateKernelBuffer(workspace_shape, workspace_options)
        : torch::empty(workspace_shape, workspace_options);
    const unsigned char status = callIndexerBwdSparse(
        index_q.data_ptr(), index_q_dims.data(), static_cast<std::uint8_t>(index_q_dims.size()),
        numericTypeCode(index_q), weights.data_ptr(), weights_dims.data(),
        static_cast<std::uint8_t>(weights_dims.size()), numericTypeCode(weights), index_k.data_ptr(),
        index_k_dims.data(), static_cast<std::uint8_t>(index_k_dims.size()), numericTypeCode(index_k),
        attn_score.data_ptr(), attn_score_dims.data(), static_cast<std::uint8_t>(attn_score_dims.size()),
        index_score.data_ptr(), index_score_dims.data(), static_cast<std::uint8_t>(index_score_dims.size()),
        topk_indices.data_ptr(), topk_indices_dims.data(), static_cast<std::uint8_t>(topk_indices_dims.size()),
        attn_score.data_ptr(), grad_attn_score_dims.data(), static_cast<std::uint8_t>(grad_attn_score_dims.size()),
        dq.data_ptr(), dq_dims.data(), static_cast<std::uint8_t>(dq_dims.size()), numericTypeCode(dq), dw.data_ptr(),
        dw_dims.data(), static_cast<std::uint8_t>(dw_dims.size()), numericTypeCode(dw), dk.data_ptr(), dk_dims.data(),
        static_cast<std::uint8_t>(dk_dims.size()), numericTypeCode(dk), sm_scale, loss_coeff, grad_loss_value,
        topk_indices_global, (required == 0 ? nullptr : workspace.data_ptr()), required, currentHipStream(),
        grad_loss_data, compute_type);
    TORCH_CHECK(status == 0, "flash_train.torch.indexer_bwd_sparse failed with status ",
                static_cast<unsigned int>(status));
    return {attn_score, dq, dw, dk};
}

at::Tensor indexerFwd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& w, std::int64_t ratio,
                      double sm_scale) {
    checkDeviceTensor(q, "q");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(q.device().type()).getDevice() == q.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(q.device()));
    checkDeviceTensor(k, "k");
    checkDeviceTensor(w, "w");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && w.dim() == 3,
                "indexer_fwd expects q (B,Sq,Hq,D), k (B,Sk,1,D), w (B,Sq,Hq)");
    at::Tensor scores      = torch::empty({q.size(0), q.size(1), k.size(1)}, q.options().dtype(at::kFloat));
    const auto q_dims      = q.sizes().vec();
    const auto k_dims      = k.sizes().vec();
    const auto w_dims      = w.sizes().vec();
    const auto scores_dims = scores.sizes().vec();
    std::uint64_t required = 0;
    TORCH_CHECK((scores).scalar_type() == at::kFloat, "flash_train.torch: unsupported tensor dtype combination");
    const std::uint8_t compute_type  = computeTypeCode({q.scalar_type(), k.scalar_type(), w.scalar_type()});
    const unsigned char query_status = queryIndexerFwd(
        q.data_ptr(), q_dims.data(), static_cast<std::uint8_t>(q_dims.size()), numericTypeCode(q), k.data_ptr(),
        k_dims.data(), static_cast<std::uint8_t>(k_dims.size()), numericTypeCode(k), w.data_ptr(), w_dims.data(),
        static_cast<std::uint8_t>(w_dims.size()), numericTypeCode(w), scores.data_ptr(), scores_dims.data(),
        static_cast<std::uint8_t>(scores_dims.size()), ratio, sm_scale, &required, compute_type);
    TORCH_CHECK(query_status == 0, "flash_train.torch workspace query failed with status ",
                static_cast<unsigned int>(query_status));
    const at::Tensor workspace = torch::empty({static_cast<std::int64_t>(required)}, q.options().dtype(at::kByte));
    const unsigned char status = callIndexerFwd(
        q.data_ptr(), q_dims.data(), static_cast<std::uint8_t>(q_dims.size()), numericTypeCode(q), k.data_ptr(),
        k_dims.data(), static_cast<std::uint8_t>(k_dims.size()), numericTypeCode(k), w.data_ptr(), w_dims.data(),
        static_cast<std::uint8_t>(w_dims.size()), numericTypeCode(w), scores.data_ptr(), scores_dims.data(),
        static_cast<std::uint8_t>(scores_dims.size()), ratio, sm_scale,
        (required == 0 ? nullptr : workspace.data_ptr()), required, currentHipStream(), compute_type);
    TORCH_CHECK(status == 0, "flash_train.torch.indexer_fwd failed with status ", static_cast<unsigned int>(status));
    return scores;
}

at::Tensor indexerFwdThd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& w, const at::Tensor& cu_seqlens_q,
                         const at::Tensor& cu_seqlens_kv, std::int64_t ratio, double sm_scale,
                         std::int64_t max_seqlen_kv, const std::optional<at::Tensor>& q_causal_offsets) {
    checkDeviceTensor(q, "q");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(q.device().type()).getDevice() == q.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(q.device()));
    checkDeviceTensor(k, "k");
    checkDeviceTensor(w, "w");
    checkDeviceTensor(cu_seqlens_q, "cu_seqlens_q");
    checkDeviceTensor(cu_seqlens_kv, "cu_seqlens_kv");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && w.dim() == 2 && max_seqlen_kv > 0,
                "indexer_fwd_thd expects packed q (total_q,Hq,D), k (total_k,1,D), w (total_q,Hq)");
    if (q_causal_offsets.has_value()) { checkDeviceTensor(*q_causal_offsets, "q_causal_offsets"); }

    at::Tensor scores                 = torch::empty({q.size(0), max_seqlen_kv}, q.options().dtype(at::kFloat));
    const auto q_dims                 = q.sizes().vec();
    const auto k_dims                 = k.sizes().vec();
    const auto w_dims                 = w.sizes().vec();
    const auto cu_seqlens_q_dims      = cu_seqlens_q.sizes().vec();
    const auto cu_seqlens_kv_dims     = cu_seqlens_kv.sizes().vec();
    const auto q_causal_offsets_dims  = (q_causal_offsets.has_value())
                                            ? (*q_causal_offsets).sizes().vec()
                                            : std::vector<std::int64_t>{cu_seqlens_q.size(0) - 1};
    const void* q_causal_offsets_data = (q_causal_offsets.has_value()) ? (*q_causal_offsets).data_ptr() : nullptr;
    const auto q_causal_offsets_type  = (q_causal_offsets.has_value()) ? (*q_causal_offsets).scalar_type() : at::kInt;
    const auto scores_dims            = scores.sizes().vec();
    std::uint64_t required            = 0;
    TORCH_CHECK((cu_seqlens_q).scalar_type() == at::kInt && (cu_seqlens_kv).scalar_type() == at::kInt &&
                    q_causal_offsets_type == at::kInt && (scores).scalar_type() == at::kFloat,
                "flash_train.torch: unsupported tensor dtype combination");
    const std::uint8_t compute_type  = computeTypeCode({q.scalar_type(), k.scalar_type(), w.scalar_type()});
    const unsigned char query_status = queryIndexerFwdThd(
        q.data_ptr(), q_dims.data(), static_cast<std::uint8_t>(q_dims.size()), numericTypeCode(q), k.data_ptr(),
        k_dims.data(), static_cast<std::uint8_t>(k_dims.size()), numericTypeCode(k), w.data_ptr(), w_dims.data(),
        static_cast<std::uint8_t>(w_dims.size()), numericTypeCode(w), cu_seqlens_q.data_ptr(), cu_seqlens_q_dims.data(),
        static_cast<std::uint8_t>(cu_seqlens_q_dims.size()), cu_seqlens_kv.data_ptr(), cu_seqlens_kv_dims.data(),
        static_cast<std::uint8_t>(cu_seqlens_kv_dims.size()), q_causal_offsets_data, q_causal_offsets_dims.data(),
        static_cast<std::uint8_t>(q_causal_offsets_dims.size()), scores.data_ptr(), scores_dims.data(),
        static_cast<std::uint8_t>(scores_dims.size()), ratio, sm_scale, max_seqlen_kv, &required, compute_type);
    TORCH_CHECK(query_status == 0, "flash_train.torch workspace query failed with status ",
                static_cast<unsigned int>(query_status));
    const at::Tensor workspace = torch::empty({static_cast<std::int64_t>(required)}, q.options().dtype(at::kByte));
    const unsigned char status = callIndexerFwdThd(
        q.data_ptr(), q_dims.data(), static_cast<std::uint8_t>(q_dims.size()), numericTypeCode(q), k.data_ptr(),
        k_dims.data(), static_cast<std::uint8_t>(k_dims.size()), numericTypeCode(k), w.data_ptr(), w_dims.data(),
        static_cast<std::uint8_t>(w_dims.size()), numericTypeCode(w), cu_seqlens_q.data_ptr(), cu_seqlens_q_dims.data(),
        static_cast<std::uint8_t>(cu_seqlens_q_dims.size()), cu_seqlens_kv.data_ptr(), cu_seqlens_kv_dims.data(),
        static_cast<std::uint8_t>(cu_seqlens_kv_dims.size()), q_causal_offsets_data, q_causal_offsets_dims.data(),
        static_cast<std::uint8_t>(q_causal_offsets_dims.size()), scores.data_ptr(), scores_dims.data(),
        static_cast<std::uint8_t>(scores_dims.size()), ratio, sm_scale, max_seqlen_kv,
        (required == 0 ? nullptr : workspace.data_ptr()), required, currentHipStream(), compute_type);
    TORCH_CHECK(status == 0, "flash_train.torch.indexer_fwd_thd failed with status ",
                static_cast<unsigned int>(status));
    return scores;
}

std::vector<at::Tensor> indexerTopK(const at::Tensor& input_values, const at::Tensor& seq_lens, std::int64_t top_k,
                                    std::int64_t next_n, bool order_values) {
    checkDeviceTensor(input_values, "input_values");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(input_values.device().type()).getDevice() ==
                                                        input_values.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(input_values.device()));
    checkDeviceTensor(seq_lens, "seq_lens");
    TORCH_CHECK(input_values.dim() == 2 && seq_lens.dim() == 1, "indexer_topk expects (n_rows,n_cols) and (rows,)");
    at::Tensor indices = torch::empty({input_values.size(0), top_k}, input_values.options().dtype(at::kInt));
    at::Tensor values  = order_values
                             ? torch::empty({input_values.size(0), top_k}, input_values.options().dtype(at::kFloat))
                             : at::Tensor();
    const auto input_values_dims = input_values.sizes().vec();
    const auto seq_lens_dims     = seq_lens.sizes().vec();
    const auto out_indices_dims  = indices.sizes().vec();
    const auto out_values_dims =
        (order_values) ? values.sizes().vec() : std::vector<std::int64_t>{input_values.size(0), top_k};
    const void* out_values_data = (order_values) ? values.data_ptr() : nullptr;
    const auto out_values_type  = (order_values) ? (values).scalar_type() : at::kFloat;
    const unsigned char status  = [&]() -> unsigned char {
        if ((input_values).scalar_type() == at::kFloat && (seq_lens).scalar_type() == at::kInt &&
            (indices).scalar_type() == at::kInt && out_values_type == at::kFloat) {
            const auto rows = input_values.size(0);
            const auto columns = input_values.size(1);
            auto scratch = rows <= 128 && columns >= 65536 && top_k == 512
                ? torch::empty({rows, columns < 131072 ? 2 : 4, 512}, indices.options())
                : at::Tensor();
            return callFp32IndexerTopK(
                input_values.data_ptr(), input_values_dims.data(), static_cast<std::uint8_t>(input_values_dims.size()),
                seq_lens.data_ptr(), seq_lens_dims.data(), static_cast<std::uint8_t>(seq_lens_dims.size()),
                indices.data_ptr(), out_indices_dims.data(), static_cast<std::uint8_t>(out_indices_dims.size()),
                out_values_data, out_values_dims.data(), static_cast<std::uint8_t>(out_values_dims.size()), top_k,
                next_n, order_values, scratch.defined() ? scratch.data_ptr() : nullptr,
                scratch.defined() ? scratch.nbytes() : 0, currentHipStream());
        }
        TORCH_CHECK(false,
                    "flash_train.torch call failed with status UNSUPPORTED: unsupported tensor dtype combination");
        return 0;
    }();
    TORCH_CHECK(status == 0, "flash_train.torch.indexer_topk failed with status ", static_cast<unsigned int>(status));
    return {indices, values};
}

std::vector<at::Tensor> indexerTopKThd(const at::Tensor& input_values, const at::Tensor& cu_seqlens_q,
                                       const at::Tensor& cu_seqlens_kv, std::int64_t ratio, std::int64_t top_k,
                                       bool order_values, const std::optional<at::Tensor>& q_causal_offsets) {
    checkDeviceTensor(input_values, "input_values");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(input_values.device().type()).getDevice() ==
                                                        input_values.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(input_values.device()));
    checkDeviceTensor(cu_seqlens_q, "cu_seqlens_q");
    checkDeviceTensor(cu_seqlens_kv, "cu_seqlens_kv");
    if (q_causal_offsets.has_value()) { checkDeviceTensor(*q_causal_offsets, "q_causal_offsets"); }
    TORCH_CHECK(input_values.dim() == 2 && cu_seqlens_q.dim() == 1 && cu_seqlens_kv.dim() == 1,
                "indexer_topk_thd expects (n_rows,n_cols) values and rank-one cumulative lengths");
    at::Tensor indices = torch::empty({input_values.size(0), top_k}, input_values.options().dtype(at::kInt));
    at::Tensor values  = order_values
                             ? torch::empty({input_values.size(0), top_k}, input_values.options().dtype(at::kFloat))
                             : at::Tensor();
    const auto input_values_dims      = input_values.sizes();
    const auto cu_seqlens_q_dims      = cu_seqlens_q.sizes();
    const auto cu_seqlens_kv_dims     = cu_seqlens_kv.sizes();
    const auto num_sequences = cu_seqlens_q.size(0) - 1;
    const auto q_causal_offsets_dims = q_causal_offsets
        ? q_causal_offsets->sizes() : at::IntArrayRef(num_sequences);
    const void* q_causal_offsets_data = q_causal_offsets ? q_causal_offsets->data_ptr() : nullptr;
    const auto q_causal_offsets_type = q_causal_offsets ? q_causal_offsets->scalar_type() : at::kInt;
    const auto out_dims              = indices.sizes();
    const void* out_values_data      = order_values ? values.data_ptr() : nullptr;
    const unsigned char status  = [&]() -> unsigned char {
        if ((input_values).scalar_type() == at::kFloat && (cu_seqlens_q).scalar_type() == at::kInt &&
            (cu_seqlens_kv).scalar_type() == at::kInt && q_causal_offsets_type == at::kInt) {
            const auto rows = input_values.size(0);
            const auto columns = input_values.size(1);
            const auto scratch = rows <= 128 && columns >= 65536 && top_k == 512
                ? torch::empty({rows, columns < 131072 ? 2 : 4, 512}, indices.options())
                : at::Tensor();
            return callFp32IndexerTopKThd(
                input_values.data_ptr(), input_values_dims.data(), static_cast<std::uint8_t>(input_values_dims.size()),
                cu_seqlens_q.data_ptr(), cu_seqlens_q_dims.data(), static_cast<std::uint8_t>(cu_seqlens_q_dims.size()),
                cu_seqlens_kv.data_ptr(), cu_seqlens_kv_dims.data(),
                static_cast<std::uint8_t>(cu_seqlens_kv_dims.size()), q_causal_offsets_data,
                q_causal_offsets_dims.data(), static_cast<std::uint8_t>(q_causal_offsets_dims.size()),
                indices.data_ptr(), out_dims.data(), static_cast<std::uint8_t>(out_dims.size()),
                out_values_data, out_dims.data(), static_cast<std::uint8_t>(out_dims.size()), ratio,
                top_k, order_values, scratch.defined() ? scratch.data_ptr() : nullptr,
                scratch.defined() ? scratch.nbytes() : 0, currentHipStream());
        }
        TORCH_CHECK(false,
                    "flash_train.torch call failed with status UNSUPPORTED: unsupported tensor dtype combination");
        return 0;
    }();
    TORCH_CHECK(status == 0, "flash_train.torch.indexer_topk_thd failed with status ",
                static_cast<unsigned int>(status));
    return {indices, values};
}

std::vector<at::Tensor> projRmsBwd(const at::Tensor& grad_proj, const at::Tensor& grad_r, const at::Tensor& x,
                                   const at::Tensor& weight, const at::Tensor& r, double eps) {
    checkDeviceTensor(grad_proj, "grad_proj");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(grad_proj.device().type()).getDevice() ==
                                                        grad_proj.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(grad_proj.device()));
    checkDeviceTensor(grad_r, "grad_r");
    checkDeviceTensor(x, "x");
    checkDeviceTensor(weight, "weight");
    checkDeviceTensor(r, "r");
    TORCH_CHECK(grad_proj.dim() == 2 && grad_r.dim() == 2 && x.dim() == 2 && weight.dim() == 2 && r.dim() == 2,
                "proj_rms_bwd expects grad_proj (M,N), grad_r (M,1), x (M,K), weight (N,K), r (M,1)");
    at::Tensor grad_x         = allocatePrivateKernelBuffer(x.sizes(), x.options());
    at::Tensor grad_weight    = allocatePrivateKernelBuffer(weight.sizes(), weight.options());
    const auto grad_proj_dims = grad_proj.sizes();
    TORCH_CHECK(grad_r.device() == grad_proj.device(), "all operands must be on the same device");
    const auto grad_r_dims = grad_r.sizes();
    TORCH_CHECK(x.device() == grad_proj.device(), "all operands must be on the same device");
    const auto x_dims = x.sizes();
    TORCH_CHECK(weight.device() == grad_proj.device(), "all operands must be on the same device");
    const auto weight_dims = weight.sizes();
    TORCH_CHECK(r.device() == grad_proj.device(), "all operands must be on the same device");
    const auto r_dims = r.sizes();
    TORCH_CHECK(grad_x.device() == grad_proj.device(), "all operands must be on the same device");
    const auto grad_x_dims = grad_x.sizes();
    TORCH_CHECK(grad_weight.device() == grad_proj.device(), "all operands must be on the same device");
    const auto grad_weight_dims = grad_weight.sizes();
    const std::uint8_t compute_type =
        computeTypeCode({grad_proj.scalar_type(), grad_r.scalar_type(), x.scalar_type(), weight.scalar_type(),
                         r.scalar_type(), grad_x.scalar_type(), grad_weight.scalar_type()});
    const unsigned char status = callProjRmsBwd(
        grad_proj.data_ptr(), grad_proj_dims.data(), static_cast<std::uint8_t>(grad_proj_dims.size()),
        numericTypeCode(grad_proj), grad_r.data_ptr(), grad_r_dims.data(),
        static_cast<std::uint8_t>(grad_r_dims.size()), numericTypeCode(grad_r), x.data_ptr(), x_dims.data(),
        static_cast<std::uint8_t>(x_dims.size()), numericTypeCode(x), weight.data_ptr(), weight_dims.data(),
        static_cast<std::uint8_t>(weight_dims.size()), numericTypeCode(weight), r.data_ptr(), r_dims.data(),
        static_cast<std::uint8_t>(r_dims.size()), numericTypeCode(r), grad_x.data_ptr(), grad_x_dims.data(),
        static_cast<std::uint8_t>(grad_x_dims.size()), numericTypeCode(grad_x), grad_weight.data_ptr(),
        grad_weight_dims.data(), static_cast<std::uint8_t>(grad_weight_dims.size()), numericTypeCode(grad_weight), eps,
        currentHipStream(), compute_type);
    TORCH_CHECK(status == 0, "flash_train.torch.proj_rms_bwd failed with status ", static_cast<unsigned int>(status));
    return {grad_x, grad_weight};
}

bool usesUniformComputeHInputs(const at::Tensor& x, const at::Tensor& weight) {
    const auto dtype = x.scalar_type();
    return dtype == weight.scalar_type() && (dtype == at::kBFloat16 || dtype == at::kHalf || dtype == at::kFloat);
}

// A contiguous view can still start at an element offset. Materialize only
// the operands that cannot use the uniform projection's vector loads.
at::Tensor copyUnalignedComputeHInput(const at::Tensor& tensor) {
    return (reinterpret_cast<std::uintptr_t>(tensor.data_ptr()) & 15) != 0 ? tensor.clone() : at::Tensor{};
}

std::vector<at::Tensor> projRmsComputeHBwd(const at::Tensor& grad_h_pre, const at::Tensor& grad_h_post,
                                           const at::Tensor& grad_h_res, const at::Tensor& grad_r,
                                           const at::Tensor& h_pre, const at::Tensor& h_post, const at::Tensor& proj,
                                           const at::Tensor& r, const at::Tensor& x, const at::Tensor& weight,
                                           const at::Tensor& alpha_pre, const at::Tensor& alpha_post,
                                           const at::Tensor& alpha_res, std::int64_t n, double eps,
                                           double compute_h_eps) {
    checkDeviceTensor(grad_h_pre, "grad_h_pre");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(grad_h_pre.device().type()).getDevice() ==
                                                        grad_h_pre.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(grad_h_pre.device()));
    checkDeviceTensor(grad_h_post, "grad_h_post");
    checkDeviceTensor(grad_h_res, "grad_h_res");
    checkDeviceTensor(grad_r, "grad_r");
    checkDeviceTensor(h_pre, "h_pre");
    checkDeviceTensor(h_post, "h_post");
    checkDeviceTensor(proj, "proj");
    checkDeviceTensor(r, "r");
    checkDeviceTensor(x, "x");
    checkDeviceTensor(weight, "weight");
    checkDeviceTensor(alpha_pre, "alpha_pre");
    checkDeviceTensor(alpha_post, "alpha_post");
    checkDeviceTensor(alpha_res, "alpha_res");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 2, "proj_rms_compute_h_bwd expects x (M,K) and weight (N,K)");
    at::Tensor grad_x          = allocatePrivateKernelBuffer(x.sizes(), x.options());
    at::Tensor grad_weight     = allocatePrivateKernelBuffer(weight.sizes(), weight.options());
    at::Tensor grad_alpha      = allocatePrivateKernelBuffer({3}, alpha_pre.options().dtype(at::kFloat));
    at::Tensor grad_bias       = allocatePrivateKernelBuffer({weight.size(0)}, x.options().dtype(at::kFloat));
    const auto grad_h_pre_dims = grad_h_pre.sizes();
    TORCH_CHECK(grad_h_post.device() == grad_h_pre.device(), "all operands must be on the same device");
    const auto grad_h_post_dims = grad_h_post.sizes();
    TORCH_CHECK(grad_h_res.device() == grad_h_pre.device(), "all operands must be on the same device");
    const auto grad_h_res_dims = grad_h_res.sizes();
    TORCH_CHECK(grad_r.device() == grad_h_pre.device(), "all operands must be on the same device");
    const auto grad_r_dims = grad_r.sizes();
    TORCH_CHECK(h_pre.device() == grad_h_pre.device(), "all operands must be on the same device");
    const auto h_pre_dims = h_pre.sizes();
    TORCH_CHECK(h_post.device() == grad_h_pre.device(), "all operands must be on the same device");
    const auto h_post_dims = h_post.sizes();
    TORCH_CHECK(proj.device() == grad_h_pre.device(), "all operands must be on the same device");
    const auto proj_dims = proj.sizes();
    TORCH_CHECK(r.device() == grad_h_pre.device(), "all operands must be on the same device");
    const auto r_ch_dims = r.sizes();
    TORCH_CHECK(x.device() == grad_h_pre.device(), "all operands must be on the same device");
    const auto x_dims = x.sizes();
    TORCH_CHECK(weight.device() == grad_h_pre.device(), "all operands must be on the same device");
    const auto weight_dims = weight.sizes();
    TORCH_CHECK(alpha_pre.device() == grad_h_pre.device(), "all operands must be on the same device");
    const auto alpha_pre_dims = alpha_pre.sizes();
    TORCH_CHECK(alpha_post.device() == grad_h_pre.device(), "all operands must be on the same device");
    const auto alpha_post_dims = alpha_post.sizes();
    TORCH_CHECK(alpha_res.device() == grad_h_pre.device(), "all operands must be on the same device");
    const auto alpha_res_dims = alpha_res.sizes();
    TORCH_CHECK(grad_x.device() == grad_h_pre.device(), "all operands must be on the same device");
    const auto grad_x_dims = grad_x.sizes();
    TORCH_CHECK(grad_weight.device() == grad_h_pre.device(), "all operands must be on the same device");
    const auto grad_weight_dims = grad_weight.sizes();
    TORCH_CHECK(grad_alpha.device() == grad_h_pre.device(), "all operands must be on the same device");
    const auto grad_alpha_dims = grad_alpha.sizes();
    TORCH_CHECK(grad_bias.device() == grad_h_pre.device(), "all operands must be on the same device");
    const auto grad_bias_dims = grad_bias.sizes();
    TORCH_CHECK((alpha_pre).scalar_type() == at::kFloat && (alpha_post).scalar_type() == at::kFloat &&
                    (alpha_res).scalar_type() == at::kFloat && (grad_alpha).scalar_type() == at::kFloat &&
                    (grad_bias).scalar_type() == at::kFloat,
                "flash_train.torch: unsupported tensor dtype combination");
    const std::uint8_t compute_type = computeTypeCode(
        {grad_h_pre.scalar_type(), grad_h_post.scalar_type(), grad_h_res.scalar_type(), grad_r.scalar_type(),
         h_pre.scalar_type(), h_post.scalar_type(), r.scalar_type(), x.scalar_type(),
         weight.scalar_type(), grad_x.scalar_type(), grad_weight.scalar_type()});
    const auto use_native_offset = [&] {
        const auto k = x.size(1), n = weight.size(0);
        const bool native_full_k = x.scalar_type() == at::kFloat && k % 256 == 0;
        const bool separate_gradients = x.size(0) >= 64 && n >= 16 && k % 8 == 0 && k % 256 != 0;
        if (k < 4096 || n > 32 || (!native_full_k && !separate_gradients) ||
            ((reinterpret_cast<std::uintptr_t>(x.data_ptr()) |
              reinterpret_cast<std::uintptr_t>(weight.data_ptr())) & 15) == 0) {
            return false;
        }
        const char* arch = at::cuda::getDeviceProperties(x.get_device())->gcnArchName;
        return std::strncmp(arch, "gfx938", 6) == 0 && (arch[6] == '\0' || arch[6] == ':');
    };
    at::Tensor aligned_x, aligned_weight;
    if (proj.scalar_type() == at::kFloat && usesUniformComputeHInputs(x, weight) && !use_native_offset()) {
        aligned_x = copyUnalignedComputeHInput(x);
        aligned_weight = copyUnalignedComputeHInput(weight);
    }
    const auto& x_input = aligned_x.defined() ? aligned_x : x;
    const auto& weight_input = aligned_weight.defined() ? aligned_weight : weight;
    at::Tensor workspace;
    const auto status = callProjRmsComputeHBwd(
            grad_h_pre.data_ptr(), grad_h_pre_dims.data(), static_cast<std::uint8_t>(grad_h_pre_dims.size()),
            numericTypeCode(grad_h_pre), grad_h_post.data_ptr(), grad_h_post_dims.data(),
            static_cast<std::uint8_t>(grad_h_post_dims.size()), numericTypeCode(grad_h_post), grad_h_res.data_ptr(),
            grad_h_res_dims.data(), static_cast<std::uint8_t>(grad_h_res_dims.size()), numericTypeCode(grad_h_res),
            grad_r.data_ptr(), grad_r_dims.data(), static_cast<std::uint8_t>(grad_r_dims.size()), numericTypeCode(grad_r),
            h_pre.data_ptr(), h_pre_dims.data(), static_cast<std::uint8_t>(h_pre_dims.size()), numericTypeCode(h_pre),
            h_post.data_ptr(), h_post_dims.data(), static_cast<std::uint8_t>(h_post_dims.size()), numericTypeCode(h_post),
            proj.data_ptr(), proj_dims.data(), static_cast<std::uint8_t>(proj_dims.size()), numericTypeCode(proj),
            r.data_ptr(), r_ch_dims.data(), static_cast<std::uint8_t>(r_ch_dims.size()), numericTypeCode(r), x_input.data_ptr(),
            x_dims.data(), static_cast<std::uint8_t>(x_dims.size()), numericTypeCode(x), weight_input.data_ptr(),
            weight_dims.data(), static_cast<std::uint8_t>(weight_dims.size()), numericTypeCode(weight),
            alpha_pre.data_ptr(), alpha_pre_dims.data(), static_cast<std::uint8_t>(alpha_pre_dims.size()),
            alpha_post.data_ptr(), alpha_post_dims.data(), static_cast<std::uint8_t>(alpha_post_dims.size()),
            alpha_res.data_ptr(), alpha_res_dims.data(), static_cast<std::uint8_t>(alpha_res_dims.size()),
            grad_x.data_ptr(), grad_x_dims.data(), static_cast<std::uint8_t>(grad_x_dims.size()), numericTypeCode(grad_x),
            grad_weight.data_ptr(), grad_weight_dims.data(), static_cast<std::uint8_t>(grad_weight_dims.size()),
            numericTypeCode(grad_weight), grad_alpha.data_ptr(), grad_alpha_dims.data(),
            static_cast<std::uint8_t>(grad_alpha_dims.size()), grad_bias.data_ptr(), grad_bias_dims.data(),
            static_cast<std::uint8_t>(grad_bias_dims.size()), n, eps, compute_h_eps,
            currentHipStream(), compute_type, [&](std::uint64_t bytes) {
                workspace = allocatePrivateKernelBuffer({static_cast<std::int64_t>(bytes)}, grad_x.options().dtype(at::kByte));
                return workspace.data_ptr();
            });
    TORCH_CHECK(status == 0, "flash_train.torch.proj_rms_compute_h_bwd failed with status ",
                static_cast<unsigned int>(status));
    return {grad_x, grad_weight, grad_alpha, grad_bias};
}

std::vector<at::Tensor> projRmsComputeHFwd(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& alpha_pre,
                                           const at::Tensor& alpha_post, const at::Tensor& alpha_res,
                                           const at::Tensor& bias, std::int64_t n, double eps, double compute_h_eps,
                                           bool save_fp32_projection) {
    checkDeviceTensor(x, "x");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(x.device().type()).getDevice() == x.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(x.device()));
    checkDeviceTensor(weight, "weight");
    checkDeviceTensor(alpha_pre, "alpha_pre");
    checkDeviceTensor(alpha_post, "alpha_post");
    checkDeviceTensor(alpha_res, "alpha_res");
    checkDeviceTensor(bias, "bias");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 2, "proj_rms_compute_h_fwd expects x (M,K) and weight (N,K)");
    const std::int64_t rows    = x.size(0);
    const std::int64_t outputs = weight.size(0);
    // Mixed mapping parameters require promoted outputs and backward state.
    const auto state_options   = x.options().dtype(at::promote_types(x.scalar_type(), weight.scalar_type()));
    at::Tensor h_pre           = allocatePrivateKernelBuffer({rows, n}, state_options);
    at::Tensor h_post          = allocatePrivateKernelBuffer({rows, n}, state_options);
    at::Tensor h_res           = allocatePrivateKernelBuffer({rows, outputs - 2 * n}, state_options);
    at::Tensor r               = allocatePrivateKernelBuffer({rows, 1}, state_options);
    const auto proj_options    = save_fp32_projection ? state_options.dtype(at::kFloat) : state_options;
    at::Tensor proj            = allocatePrivateKernelBuffer({rows, outputs}, proj_options);
    const auto x_dims          = x.sizes();
    TORCH_CHECK(weight.device() == x.device(), "all operands must be on the same device");
    const auto weight_dims = weight.sizes();
    TORCH_CHECK(alpha_pre.device() == x.device(), "all operands must be on the same device");
    const auto alpha_pre_dims = alpha_pre.sizes();
    TORCH_CHECK(alpha_post.device() == x.device(), "all operands must be on the same device");
    const auto alpha_post_dims = alpha_post.sizes();
    TORCH_CHECK(alpha_res.device() == x.device(), "all operands must be on the same device");
    const auto alpha_res_dims = alpha_res.sizes();
    TORCH_CHECK(bias.device() == x.device(), "all operands must be on the same device");
    const auto bias_dims = bias.sizes();
    const auto h_pre_dims = h_pre.sizes();
    const auto h_post_dims = h_post.sizes();
    const auto h_res_dims = h_res.sizes();
    const auto r_dims = r.sizes();
    const auto proj_dims   = proj.sizes();
    TORCH_CHECK((alpha_pre).scalar_type() == at::kFloat && (alpha_post).scalar_type() == at::kFloat &&
                    (alpha_res).scalar_type() == at::kFloat && (bias).scalar_type() == at::kFloat,
                "flash_train.torch: unsupported tensor dtype combination");
    const std::uint8_t compute_type =
        computeTypeCode({x.scalar_type(), weight.scalar_type()});
    const std::uint8_t state_type = numericTypeCode(h_pre);
    at::Tensor workspace;
    const auto invoke = [&](const at::Tensor& x_input, const at::Tensor& weight_input) {
        return callProjRmsComputeHFwd(
            x_input.data_ptr(), x_dims.data(), static_cast<std::uint8_t>(x_dims.size()), numericTypeCode(x), weight_input.data_ptr(),
            weight_dims.data(), static_cast<std::uint8_t>(weight_dims.size()), numericTypeCode(weight),
            alpha_pre.data_ptr(), alpha_pre_dims.data(), static_cast<std::uint8_t>(alpha_pre_dims.size()),
            alpha_post.data_ptr(), alpha_post_dims.data(), static_cast<std::uint8_t>(alpha_post_dims.size()),
            alpha_res.data_ptr(), alpha_res_dims.data(), static_cast<std::uint8_t>(alpha_res_dims.size()), bias.data_ptr(),
            bias_dims.data(), static_cast<std::uint8_t>(bias_dims.size()), h_pre.data_ptr(), h_pre_dims.data(),
            static_cast<std::uint8_t>(h_pre_dims.size()), state_type, h_post.data_ptr(), h_post_dims.data(),
            static_cast<std::uint8_t>(h_post_dims.size()), state_type, h_res.data_ptr(), h_res_dims.data(),
            static_cast<std::uint8_t>(h_res_dims.size()), state_type, r.data_ptr(), r_dims.data(),
            static_cast<std::uint8_t>(r_dims.size()), state_type, proj.data_ptr(), proj_dims.data(),
            static_cast<std::uint8_t>(proj_dims.size()), numericTypeCode(proj), n, eps, compute_h_eps, currentHipStream(), compute_type, [&](std::uint64_t bytes) {
                workspace = allocatePrivateKernelBuffer({static_cast<std::int64_t>(bytes)}, x.options().dtype(at::kByte));
                return workspace.data_ptr();
            });
    };
    at::Tensor aligned_x, aligned_weight;
    const bool can_stage = save_fp32_projection && usesUniformComputeHInputs(x, weight) &&
        ((reinterpret_cast<std::uintptr_t>(x.data_ptr()) | reinterpret_cast<std::uintptr_t>(weight.data_ptr())) & 15);
    const auto k = x.size(1);
    const bool wide_offset_tail = outputs == 24 && rows > 1024 && rows <= 4096 &&
        k > 8192 && k <= 8240 && k % 16 == 8;
    const bool native_v2_offset = [&] {
        // The scalar-staging V2 path offsets the cost of copying long activation matrices.
        if (!can_stage || x.scalar_type() == at::kFloat || rows < 8192 || outputs > 32 || k < 4096 || k % 16 != 0 ||
            (reinterpret_cast<std::uintptr_t>(x.data_ptr()) & 15) == 0) {
            return false;
        }
        const char* arch = at::cuda::getDeviceProperties(x.get_device())->gcnArchName;
        const bool gfx936_bf16 = x.scalar_type() == at::kBFloat16 && std::strncmp(arch, "gfx936", 6) == 0;
        return (std::strncmp(arch, "gfx938", 6) == 0 || gfx936_bf16) &&
               (arch[6] == '\0' || arch[6] == ':');
    }();
    const bool try_offset = native_v2_offset || (k >= 4096 &&
        (x.scalar_type() == at::kFloat || (rows <= 1024 && k % 16 == 8) || wide_offset_tail));
    const auto invoke_staged = [&] {
        aligned_x = copyUnalignedComputeHInput(x);
        aligned_weight = copyUnalignedComputeHInput(weight);
        return invoke(aligned_x.defined() ? aligned_x : x, aligned_weight.defined() ? aligned_weight : weight);
    };
    auto status = can_stage && !try_offset ? invoke_staged() : invoke(x, weight);
    if (status == FTRAIN_STATUS_UNSUPPORTED && can_stage && try_offset) {
        status = invoke_staged();
    }
    TORCH_CHECK(status == 0, "flash_train.torch.proj_rms_compute_h_fwd failed with status ",
                static_cast<unsigned int>(status));
    return {h_pre, h_post, h_res, r, proj};
}

std::vector<at::Tensor> projRmsFwd(const at::Tensor& x, const at::Tensor& weight, double eps) {
    checkDeviceTensor(x, "x");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(x.device().type()).getDevice() == x.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(x.device()));
    checkDeviceTensor(weight, "weight");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 2, "proj_rms_fwd expects x (M,K) and weight (N,K)");
    at::Tensor proj   = allocatePrivateKernelBuffer({x.size(0), weight.size(0)}, x.options());
    at::Tensor r      = allocatePrivateKernelBuffer({x.size(0), 1}, x.options());
    const auto x_dims = x.sizes();
    TORCH_CHECK(weight.device() == x.device(), "all operands must be on the same device");
    const auto weight_dims = weight.sizes();
    TORCH_CHECK(proj.device() == x.device(), "all operands must be on the same device");
    const auto proj_dims = proj.sizes();
    TORCH_CHECK(r.device() == x.device(), "all operands must be on the same device");
    const auto r_dims      = r.sizes();
    const std::uint8_t compute_type =
        computeTypeCode({x.scalar_type(), weight.scalar_type(), proj.scalar_type(), r.scalar_type()});
    at::Tensor workspace;
    const auto status = callProjRmsFwd(
            x.data_ptr(), x_dims.data(), static_cast<std::uint8_t>(x_dims.size()), numericTypeCode(x), weight.data_ptr(),
            weight_dims.data(), static_cast<std::uint8_t>(weight_dims.size()), numericTypeCode(weight), proj.data_ptr(),
            proj_dims.data(), static_cast<std::uint8_t>(proj_dims.size()), numericTypeCode(proj), r.data_ptr(),
            r_dims.data(), static_cast<std::uint8_t>(r_dims.size()), numericTypeCode(r), eps,
            currentHipStream(), compute_type, [&](std::uint64_t bytes) {
                workspace = allocatePrivateKernelBuffer({static_cast<std::int64_t>(bytes)}, x.options().dtype(at::kByte));
                return workspace.data_ptr();
            });
    TORCH_CHECK(status == 0, "flash_train.torch.proj_rms_fwd failed with status ", static_cast<unsigned int>(status));
    return {proj, r};
}

at::Tensor sinkhornBwd(const at::Tensor& grad_output, const at::Tensor& m_init, std::int64_t num_iterations,
                       double eps) {
    checkDeviceTensor(grad_output, "grad_output");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(grad_output.device().type()).getDevice() ==
                                                        grad_output.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(grad_output.device()));
    checkDeviceTensor(m_init, "m_init");
    at::Tensor grad_logits      = allocatePrivateKernelBuffer(grad_output.sizes(), grad_output.options());
    const auto grad_output_dims = grad_output.sizes();
    TORCH_CHECK(m_init.device() == grad_output.device(), "all operands must be on the same device");
    const auto m_init_dims = m_init.sizes();
    TORCH_CHECK(grad_logits.device() == grad_output.device(), "all operands must be on the same device");
    const auto grad_logits_dims = grad_logits.sizes();
    TORCH_CHECK((m_init).scalar_type() == at::kFloat, "flash_train.torch: unsupported tensor dtype combination");
    const std::uint8_t compute_type = computeTypeCode({grad_output.scalar_type(), grad_logits.scalar_type()}, false);
    const unsigned char status      = callSinkhornBwd(
        grad_output.data_ptr(), grad_output_dims.data(), static_cast<std::uint8_t>(grad_output_dims.size()),
        numericTypeCode(grad_output), m_init.data_ptr(), m_init_dims.data(),
        static_cast<std::uint8_t>(m_init_dims.size()), grad_logits.data_ptr(), grad_logits_dims.data(),
        static_cast<std::uint8_t>(grad_logits_dims.size()), numericTypeCode(grad_logits), num_iterations, eps,
        currentHipStream(), compute_type);
    TORCH_CHECK(status == 0, "flash_train.torch.sinkhorn_bwd failed with status ", static_cast<unsigned int>(status));
    return grad_logits;
}

std::vector<at::Tensor> sinkhornFwd(const at::Tensor& logits, std::int64_t num_iterations, double eps) {
    checkDeviceTensor(logits, "logits");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(logits.device().type()).getDevice() ==
                                                        logits.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(logits.device()));
    TORCH_CHECK(logits.dim() >= 2 && logits.size(-1) > 0, "sinkhorn_fwd expects matrices with a positive width");
    const std::int64_t size  = logits.size(-1);
    const std::int64_t batch = logits.numel() / size / size;
    at::Tensor output        = allocatePrivateKernelBuffer(logits.sizes(), logits.options());
    at::Tensor m_init        = allocatePrivateKernelBuffer({batch, size, size}, logits.options().dtype(at::kFloat));
    const auto logits_dims   = logits.sizes();
    TORCH_CHECK(output.device() == logits.device(), "all operands must be on the same device");
    const auto output_dims = output.sizes();
    TORCH_CHECK(m_init.device() == logits.device(), "all operands must be on the same device");
    const auto m_init_dims = m_init.sizes();
    TORCH_CHECK((m_init).scalar_type() == at::kFloat, "flash_train.torch: unsupported tensor dtype combination");
    const std::uint8_t compute_type = computeTypeCode({logits.scalar_type(), output.scalar_type()}, false);
    const unsigned char status      = callSinkhornFwd(
        logits.data_ptr(), logits_dims.data(), static_cast<std::uint8_t>(logits_dims.size()), numericTypeCode(logits),
        output.data_ptr(), output_dims.data(), static_cast<std::uint8_t>(output_dims.size()), numericTypeCode(output),
        m_init.data_ptr(), m_init_dims.data(), static_cast<std::uint8_t>(m_init_dims.size()), num_iterations, eps,
        currentHipStream(), compute_type);
    TORCH_CHECK(status == 0, "flash_train.torch.sinkhorn_fwd failed with status ", static_cast<unsigned int>(status));
    return {output, m_init};
}

std::vector<at::Tensor> sparseAttnBwd(const at::Tensor& q, const at::Tensor& kv, const at::Tensor& out,
                                      const at::Tensor& grad_out, const at::Tensor& lse, const at::Tensor& attn_sink,
                                      const at::Tensor& topk_indices, double softmax_scale,
                                      const std::optional<at::Tensor>& topk_length) {
    checkDeviceTensor(q, "q");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(q.device().type()).getDevice() == q.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(q.device()));
    checkDeviceTensor(kv, "kv");
    checkDeviceTensor(out, "out");
    TORCH_CHECK(grad_out.is_cuda() && grad_out.device() == q.device(), "dout must be on q's device");
    checkDeviceTensor(lse, "lse");
    checkDeviceTensor(attn_sink, "attn_sink");
    checkDeviceTensor(topk_indices, "topk_indices");
    TORCH_CHECK(q.dim() == 3 && (kv.dim() == 2 || kv.dim() == 3) && topk_indices.dim() == 2,
                "sparse_attn_bwd expects the sparse_attn_fwd ports plus dout");
    if (topk_length.has_value()) { checkDeviceTensor(*topk_length, "topk_length"); }

    const at::Tensor dout = grad_out.contiguous();

    at::Tensor dq                = torch::empty_like(q);
    at::Tensor dkv               = torch::empty_like(kv);
    at::Tensor dsink             = torch::empty_like(attn_sink);
    const auto q_dims            = q.sizes().vec();
    const auto kv_dims           = kv.sizes().vec();
    const auto out_dims          = out.sizes().vec();
    const auto dout_dims         = dout.sizes().vec();
    const auto lse_dims          = lse.sizes().vec();
    const auto attn_sink_dims    = attn_sink.sizes().vec();
    const auto topk_indices_dims = topk_indices.sizes().vec();
    const auto topk_length_dims =
        (topk_length.has_value()) ? (*topk_length).sizes().vec() : std::vector<std::int64_t>{q.size(0)};
    const void* topk_length_data = (topk_length.has_value()) ? (*topk_length).data_ptr() : nullptr;
    const auto topk_length_type  = (topk_length.has_value()) ? (*topk_length).scalar_type() : at::kInt;
    const auto dq_dims           = dq.sizes().vec();
    const auto dkv_dims          = dkv.sizes().vec();
    const auto dsink_dims        = dsink.sizes().vec();

    std::uint64_t required = 0;
    TORCH_CHECK((lse).scalar_type() == at::kFloat && (attn_sink).scalar_type() == at::kFloat &&
                    (topk_indices).scalar_type() == at::kInt && topk_length_type == at::kInt &&
                    (dsink).scalar_type() == at::kFloat,
                "flash_train.torch: unsupported tensor dtype combination");
    const std::uint8_t compute_type  = computeTypeCode({q.scalar_type(), kv.scalar_type(), out.scalar_type(),
                                                        dout.scalar_type(), dq.scalar_type(), dkv.scalar_type()});
    const unsigned char query_status = querySparseAttnBwd(
        q.data_ptr(), q_dims.data(), static_cast<std::uint8_t>(q_dims.size()), numericTypeCode(q), kv.data_ptr(),
        kv_dims.data(), static_cast<std::uint8_t>(kv_dims.size()), numericTypeCode(kv), out.data_ptr(), out_dims.data(),
        static_cast<std::uint8_t>(out_dims.size()), numericTypeCode(out), dout.data_ptr(), dout_dims.data(),
        static_cast<std::uint8_t>(dout_dims.size()), numericTypeCode(dout), lse.data_ptr(), lse_dims.data(),
        static_cast<std::uint8_t>(lse_dims.size()), attn_sink.data_ptr(), attn_sink_dims.data(),
        static_cast<std::uint8_t>(attn_sink_dims.size()), topk_indices.data_ptr(), topk_indices_dims.data(),
        static_cast<std::uint8_t>(topk_indices_dims.size()), topk_length_data, topk_length_dims.data(),
        static_cast<std::uint8_t>(topk_length_dims.size()), dq.data_ptr(), dq_dims.data(),
        static_cast<std::uint8_t>(dq_dims.size()), numericTypeCode(dq), dkv.data_ptr(), dkv_dims.data(),
        static_cast<std::uint8_t>(dkv_dims.size()), numericTypeCode(dkv), dsink.data_ptr(), dsink_dims.data(),
        static_cast<std::uint8_t>(dsink_dims.size()), softmax_scale, &required, compute_type);
    TORCH_CHECK(query_status == 0, "flash_train.torch workspace query failed with status ",
                static_cast<unsigned int>(query_status));
    // The C ABI accepts raw workspace. Its primitive initializes each region it reads.
    const at::Tensor workspace =
        allocatePrivateKernelBuffer({static_cast<std::int64_t>(required)}, dq.options().dtype(at::kByte));
    const unsigned char status = callSparseAttnBwd(
        q.data_ptr(), q_dims.data(), static_cast<std::uint8_t>(q_dims.size()), numericTypeCode(q), kv.data_ptr(),
        kv_dims.data(), static_cast<std::uint8_t>(kv_dims.size()), numericTypeCode(kv), out.data_ptr(), out_dims.data(),
        static_cast<std::uint8_t>(out_dims.size()), numericTypeCode(out), dout.data_ptr(), dout_dims.data(),
        static_cast<std::uint8_t>(dout_dims.size()), numericTypeCode(dout), lse.data_ptr(), lse_dims.data(),
        static_cast<std::uint8_t>(lse_dims.size()), attn_sink.data_ptr(), attn_sink_dims.data(),
        static_cast<std::uint8_t>(attn_sink_dims.size()), topk_indices.data_ptr(), topk_indices_dims.data(),
        static_cast<std::uint8_t>(topk_indices_dims.size()), topk_length_data, topk_length_dims.data(),
        static_cast<std::uint8_t>(topk_length_dims.size()), dq.data_ptr(), dq_dims.data(),
        static_cast<std::uint8_t>(dq_dims.size()), numericTypeCode(dq), dkv.data_ptr(), dkv_dims.data(),
        static_cast<std::uint8_t>(dkv_dims.size()), numericTypeCode(dkv), dsink.data_ptr(), dsink_dims.data(),
        static_cast<std::uint8_t>(dsink_dims.size()), softmax_scale, (required == 0 ? nullptr : workspace.data_ptr()),
        required, currentHipStream(), compute_type);
    TORCH_CHECK(status == 0, "flash_train.torch.sparse_attn_bwd failed with status ",
                static_cast<unsigned int>(status));
    return {dq, dkv, dsink};
}

py::object thdAttentionIndices(
    const at::Tensor& cu, int64_t start, int rows, int halo, int window, int ratio, int columns,
    const std::optional<at::Tensor>& topk, const std::optional<at::Tensor>& compressed,
    const std::optional<at::Tensor>& rank_map, bool indexer_loss, int base, int compressed_rows,
    bool sequence_major, const std::optional<at::Tensor>& unpadded, bool physical_topk, bool mask_padding,
    const std::optional<at::Tensor>& window_out,
    const std::optional<std::array<std::optional<at::Tensor>, 4>>& outputs, int width,
    std::optional<int> seq_major_rows) {
    const std::array<std::optional<at::Tensor>, 4> empty{};
    const auto& [indices, lengths, physical, padding] = outputs ? *outputs : empty;
    checkDeviceTensor(cu, "THD prefix");
    const auto device = cu.device();
    TORCH_CHECK(rows >= 0 && width >= 0 && columns >= 0, "invalid THD attention output geometry");
    TORCH_CHECK(!outputs || (indices && indices->sizes() == at::IntArrayRef({rows, width})),
                "invalid THD attention index output");
    const auto mapped_rows = sequence_major ? compressed_rows : (rank_map ? rank_map->numel() : 0);
    TORCH_CHECK(mapped_rows <= INT_MAX, "invalid sequence-major row capacity");
    const auto mapped_limit = seq_major_rows.value_or(static_cast<int>(mapped_rows));
    const auto type = cu.scalar_type() == at::kLong || (unpadded && unpadded->scalar_type() == at::kLong) ||
                              (compressed && compressed->scalar_type() == at::kLong)
                          ? at::kLong
                          : at::kInt;
    const c10::DeviceGuard guard(device);
    const auto ints = cu.options().dtype(at::kInt);
    const auto indices_out = outputs ? *indices : at::empty({rows, width}, ints);
    const auto lengths_out = outputs ? lengths.value_or(at::Tensor{}) :
                                       (indexer_loss ? at::Tensor{} : at::empty({rows}, ints));
    const auto physical_out = outputs ? physical.value_or(at::Tensor{}) :
                                        (indexer_loss ? at::empty({rows, columns}, ints) : at::Tensor{});
    const auto padding_out = outputs ? padding.value_or(at::Tensor{}) :
                                       (unpadded ? at::empty({rows}, cu.options().dtype(at::kBool)) : at::Tensor{});
    const std::array prefix_outputs{indices_out, lengths_out, physical_out, padding_out,
                                    window_out.value_or(at::Tensor{})};
    const auto padded = thdPrefix(cu, device, type, prefix_outputs);
    const auto real = unpadded ? thdPrefix(*unpadded, device, type, prefix_outputs) : at::Tensor{};
    const auto compact = compressed ? thdPrefix(*compressed, device, type, prefix_outputs) : at::Tensor{};
    const auto status = ftrainThdAttentionIndices(
                       thdStorage(padded, device), thdStorage(real, device), thdStorage(compact, device),
                       thdStorage(topk.value_or(at::Tensor{}), device), thdStorage(rank_map.value_or(at::Tensor{}), device),
                       thdStorage(indices_out, device), thdStorage(lengths_out, device), thdStorage(physical_out, device),
                       thdStorage(padding_out, device), thdStorage(window_out.value_or(at::Tensor{}), device),
                       thdScalar(start), thdScalar(std::int64_t{halo}), thdScalar(std::int64_t{window}),
                       thdScalar(std::int64_t{ratio}), thdScalar(std::int64_t{columns}),
                       thdScalar(std::int64_t{mapped_limit}), thdScalar(std::int64_t{compressed_rows}),
                       thdScalar(std::int64_t{base}), thdScalar(std::uint8_t{indexer_loss}),
                       thdScalar(std::uint8_t{sequence_major}), thdScalar(std::uint8_t{physical_topk}),
                       thdScalar(std::uint8_t{mask_padding}),
                       static_cast<FTrainStream>(currentHipStream()));
    TORCH_CHECK(status == FTRAIN_STATUS_SUCCESS, "attention index construction: ", ftrainGetLastMessage());
    if (outputs) return py::none();
    return py::make_tuple(indices_out, lengths_out, physical_out, padding_out);
}

std::vector<at::Tensor> sparseAttnFwd(const at::Tensor& q, const at::Tensor& kv, const at::Tensor& attn_sink,
                                      const at::Tensor& topk_indices, double softmax_scale,
                                      const std::optional<at::Tensor>& topk_length) {
    checkDeviceTensor(q, "q");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(q.device().type()).getDevice() == q.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(q.device()));
    checkDeviceTensor(kv, "kv");
    checkDeviceTensor(attn_sink, "attn_sink");
    checkDeviceTensor(topk_indices, "topk_indices");
    TORCH_CHECK(q.dim() == 3 && (kv.dim() == 2 || kv.dim() == 3) && topk_indices.dim() == 2,
                "sparse_attn_fwd expects q (T,H,D), kv (T_kv,D) or (T_kv,1,D), topk_idxs (T,topk)");
    if (topk_length.has_value()) { checkDeviceTensor(*topk_length, "topk_length"); }

    at::Tensor out               = allocatePrivateKernelBuffer({q.size(0), q.size(1), 512}, q.options());
    at::Tensor lse               = allocatePrivateKernelBuffer({q.size(0), q.size(1)}, q.options().dtype(at::kFloat));
    const auto q_dims            = q.sizes().vec();
    const auto kv_dims           = kv.sizes().vec();
    const auto attn_sink_dims    = attn_sink.sizes().vec();
    const auto topk_indices_dims = topk_indices.sizes().vec();
    const auto topk_length_dims =
        (topk_length.has_value()) ? (*topk_length).sizes().vec() : std::vector<std::int64_t>{q.size(0)};
    const void* topk_length_data = (topk_length.has_value()) ? (*topk_length).data_ptr() : nullptr;
    const auto topk_length_type  = (topk_length.has_value()) ? (*topk_length).scalar_type() : at::kInt;
    const auto out_dims          = out.sizes().vec();
    const auto lse_dims          = lse.sizes().vec();
    std::uint64_t required       = 0;
    TORCH_CHECK((attn_sink).scalar_type() == at::kFloat && (topk_indices).scalar_type() == at::kInt &&
                    topk_length_type == at::kInt && (lse).scalar_type() == at::kFloat,
                "flash_train.torch: unsupported tensor dtype combination");
    const std::uint8_t compute_type  = computeTypeCode({q.scalar_type(), kv.scalar_type(), out.scalar_type()});
    const unsigned char query_status = querySparseAttnFwd(
        q.data_ptr(), q_dims.data(), static_cast<std::uint8_t>(q_dims.size()), numericTypeCode(q), kv.data_ptr(),
        kv_dims.data(), static_cast<std::uint8_t>(kv_dims.size()), numericTypeCode(kv), attn_sink.data_ptr(),
        attn_sink_dims.data(), static_cast<std::uint8_t>(attn_sink_dims.size()), topk_indices.data_ptr(),
        topk_indices_dims.data(), static_cast<std::uint8_t>(topk_indices_dims.size()), topk_length_data,
        topk_length_dims.data(), static_cast<std::uint8_t>(topk_length_dims.size()), out.data_ptr(), out_dims.data(),
        static_cast<std::uint8_t>(out_dims.size()), numericTypeCode(out), lse.data_ptr(), lse_dims.data(),
        static_cast<std::uint8_t>(lse_dims.size()), softmax_scale, &required, compute_type);
    TORCH_CHECK(query_status == 0, "flash_train.torch workspace query failed with status ",
                static_cast<unsigned int>(query_status));
    const at::Tensor workspace = torch::empty({static_cast<std::int64_t>(required)}, q.options().dtype(at::kByte));
    const unsigned char status = callSparseAttnFwd(
        q.data_ptr(), q_dims.data(), static_cast<std::uint8_t>(q_dims.size()), numericTypeCode(q), kv.data_ptr(),
        kv_dims.data(), static_cast<std::uint8_t>(kv_dims.size()), numericTypeCode(kv), attn_sink.data_ptr(),
        attn_sink_dims.data(), static_cast<std::uint8_t>(attn_sink_dims.size()), topk_indices.data_ptr(),
        topk_indices_dims.data(), static_cast<std::uint8_t>(topk_indices_dims.size()), topk_length_data,
        topk_length_dims.data(), static_cast<std::uint8_t>(topk_length_dims.size()), out.data_ptr(), out_dims.data(),
        static_cast<std::uint8_t>(out_dims.size()), numericTypeCode(out), lse.data_ptr(), lse_dims.data(),
        static_cast<std::uint8_t>(lse_dims.size()), softmax_scale, (required == 0 ? nullptr : workspace.data_ptr()),
        required, currentHipStream(), compute_type);
    TORCH_CHECK(status == 0, "flash_train.torch.sparse_attn_fwd failed with status ",
                static_cast<unsigned int>(status));
    return {out, lse};
}

std::vector<at::Tensor> sparseAttnFwdIndexer(const at::Tensor& q, const at::Tensor& kv, const at::Tensor& attn_sink,
                                             const at::Tensor& topk_indices, double softmax_scale,
                                             std::int64_t indexer_topk, const std::optional<at::Tensor>& topk_length) {
    checkDeviceTensor(q, "q");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(q.device().type()).getDevice() == q.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(q.device()));
    checkDeviceTensor(kv, "kv");
    checkDeviceTensor(attn_sink, "attn_sink");
    checkDeviceTensor(topk_indices, "topk_indices");
    TORCH_CHECK(q.dim() == 3 && (kv.dim() == 2 || kv.dim() == 3) && topk_indices.dim() == 2 && indexer_topk > 0,
                "sparse_attn_fwd_indexer expects the sparse_attn_fwd ports and indexer_topk > 0");
    if (topk_length.has_value()) { checkDeviceTensor(*topk_length, "topk_length"); }

    at::Tensor out               = allocatePrivateKernelBuffer({q.size(0), q.size(1), 512}, q.options());
    at::Tensor max_logits        = allocatePrivateKernelBuffer({q.size(0), q.size(1)}, q.options().dtype(at::kFloat));
    at::Tensor lse               = allocatePrivateKernelBuffer({q.size(0), q.size(1)}, q.options().dtype(at::kFloat));
    at::Tensor lse_indexer       = allocatePrivateKernelBuffer({q.size(0), q.size(1)}, q.options().dtype(at::kFloat));
    const auto q_dims            = q.sizes().vec();
    const auto kv_dims           = kv.sizes().vec();
    const auto attn_sink_dims    = attn_sink.sizes().vec();
    const auto topk_indices_dims = topk_indices.sizes().vec();
    const auto topk_length_dims =
        (topk_length.has_value()) ? (*topk_length).sizes().vec() : std::vector<std::int64_t>{q.size(0)};
    const void* topk_length_data = (topk_length.has_value()) ? (*topk_length).data_ptr() : nullptr;
    const auto topk_length_type  = (topk_length.has_value()) ? (*topk_length).scalar_type() : at::kInt;
    const auto out_dims          = out.sizes().vec();
    const auto max_logits_dims   = max_logits.sizes().vec();
    const auto lse_dims          = lse.sizes().vec();
    const auto lse_indexer_dims  = lse_indexer.sizes().vec();
    std::uint64_t required       = 0;
    TORCH_CHECK((attn_sink).scalar_type() == at::kFloat && (topk_indices).scalar_type() == at::kInt &&
                    topk_length_type == at::kInt && (max_logits).scalar_type() == at::kFloat &&
                    (lse).scalar_type() == at::kFloat && (lse_indexer).scalar_type() == at::kFloat,
                "flash_train.torch: unsupported tensor dtype combination");
    const std::uint8_t compute_type  = computeTypeCode({q.scalar_type(), kv.scalar_type(), out.scalar_type()});
    const unsigned char query_status = querySparseAttnFwdIndexer(
        q.data_ptr(), q_dims.data(), static_cast<std::uint8_t>(q_dims.size()), numericTypeCode(q), kv.data_ptr(),
        kv_dims.data(), static_cast<std::uint8_t>(kv_dims.size()), numericTypeCode(kv), attn_sink.data_ptr(),
        attn_sink_dims.data(), static_cast<std::uint8_t>(attn_sink_dims.size()), topk_indices.data_ptr(),
        topk_indices_dims.data(), static_cast<std::uint8_t>(topk_indices_dims.size()), topk_length_data,
        topk_length_dims.data(), static_cast<std::uint8_t>(topk_length_dims.size()), out.data_ptr(), out_dims.data(),
        static_cast<std::uint8_t>(out_dims.size()), numericTypeCode(out), max_logits.data_ptr(), max_logits_dims.data(),
        static_cast<std::uint8_t>(max_logits_dims.size()), lse.data_ptr(), lse_dims.data(),
        static_cast<std::uint8_t>(lse_dims.size()), lse_indexer.data_ptr(), lse_indexer_dims.data(),
        static_cast<std::uint8_t>(lse_indexer_dims.size()), softmax_scale, indexer_topk, &required, compute_type);
    TORCH_CHECK(query_status == 0, "flash_train.torch workspace query failed with status ",
                static_cast<unsigned int>(query_status));
    const at::Tensor workspace = torch::empty({static_cast<std::int64_t>(required)}, q.options().dtype(at::kByte));
    const unsigned char status = callSparseAttnFwdIndexer(
        q.data_ptr(), q_dims.data(), static_cast<std::uint8_t>(q_dims.size()), numericTypeCode(q), kv.data_ptr(),
        kv_dims.data(), static_cast<std::uint8_t>(kv_dims.size()), numericTypeCode(kv), attn_sink.data_ptr(),
        attn_sink_dims.data(), static_cast<std::uint8_t>(attn_sink_dims.size()), topk_indices.data_ptr(),
        topk_indices_dims.data(), static_cast<std::uint8_t>(topk_indices_dims.size()), topk_length_data,
        topk_length_dims.data(), static_cast<std::uint8_t>(topk_length_dims.size()), out.data_ptr(), out_dims.data(),
        static_cast<std::uint8_t>(out_dims.size()), numericTypeCode(out), max_logits.data_ptr(), max_logits_dims.data(),
        static_cast<std::uint8_t>(max_logits_dims.size()), lse.data_ptr(), lse_dims.data(),
        static_cast<std::uint8_t>(lse_dims.size()), lse_indexer.data_ptr(), lse_indexer_dims.data(),
        static_cast<std::uint8_t>(lse_indexer_dims.size()), softmax_scale, indexer_topk,
        (required == 0 ? nullptr : workspace.data_ptr()), required, currentHipStream(), compute_type);
    TORCH_CHECK(status == 0, "flash_train.torch.sparse_attn_fwd_indexer failed with status ",
                static_cast<unsigned int>(status));
    return {out, max_logits, lse, lse_indexer};
}

at::Tensor sparseAttnTarget(const at::Tensor& q, const at::Tensor& k, const at::Tensor& lse,
                            const at::Tensor& topk_indices, double softmax_scale, bool topk_indices_global) {
    checkDeviceTensor(q, "q");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(q.device().type()).getDevice() == q.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(q.device()));
    checkDeviceTensor(k, "k");
    checkDeviceTensor(lse, "lse");
    checkDeviceTensor(topk_indices, "topk_indices");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 3 && lse.dim() == 3 && topk_indices.dim() == 3,
                "sparse_attn_target expects q (B,Sq,Hq,D), k (B,Sk,D), lse (B,Sq,Hq), topk_idxs (B,Sq,topk)");
    at::Tensor target   = torch::empty({q.size(0), q.size(1), topk_indices.size(2)}, q.options().dtype(at::kFloat));
    const auto q_dims   = q.sizes().vec();
    const auto k_dims   = k.sizes().vec();
    const auto lse_dims = lse.sizes().vec();
    const auto topk_indices_dims = topk_indices.sizes().vec();
    const auto target_dims       = target.sizes().vec();
    std::uint64_t required       = 0;
    TORCH_CHECK((lse).scalar_type() == at::kFloat && (topk_indices).scalar_type() == at::kInt &&
                    (target).scalar_type() == at::kFloat,
                "flash_train.torch: unsupported tensor dtype combination");
    const std::uint8_t compute_type  = computeTypeCode({q.scalar_type(), k.scalar_type()});
    const unsigned char query_status = querySparseAttnTarget(
        q.data_ptr(), q_dims.data(), static_cast<std::uint8_t>(q_dims.size()), numericTypeCode(q), k.data_ptr(),
        k_dims.data(), static_cast<std::uint8_t>(k_dims.size()), numericTypeCode(k), lse.data_ptr(), lse_dims.data(),
        static_cast<std::uint8_t>(lse_dims.size()), topk_indices.data_ptr(), topk_indices_dims.data(),
        static_cast<std::uint8_t>(topk_indices_dims.size()), target.data_ptr(), target_dims.data(),
        static_cast<std::uint8_t>(target_dims.size()), softmax_scale, topk_indices_global, &required, compute_type);
    TORCH_CHECK(query_status == 0, "flash_train.torch workspace query failed with status ",
                static_cast<unsigned int>(query_status));
    const at::Tensor workspace = torch::empty({static_cast<std::int64_t>(required)}, target.options().dtype(at::kByte));
    const unsigned char status = callSparseAttnTarget(
        q.data_ptr(), q_dims.data(), static_cast<std::uint8_t>(q_dims.size()), numericTypeCode(q), k.data_ptr(),
        k_dims.data(), static_cast<std::uint8_t>(k_dims.size()), numericTypeCode(k), lse.data_ptr(), lse_dims.data(),
        static_cast<std::uint8_t>(lse_dims.size()), topk_indices.data_ptr(), topk_indices_dims.data(),
        static_cast<std::uint8_t>(topk_indices_dims.size()), target.data_ptr(), target_dims.data(),
        static_cast<std::uint8_t>(target_dims.size()), softmax_scale, topk_indices_global,
        (required == 0 ? nullptr : workspace.data_ptr()), required, currentHipStream(), compute_type);
    TORCH_CHECK(status == 0, "flash_train.torch.sparse_attn_target failed with status ",
                static_cast<unsigned int>(status));
    return target;
}

at::Tensor sparseIndexerPredict(const at::Tensor& q, const at::Tensor& k, const at::Tensor& w,
                                const at::Tensor& topk_indices, double sm_scale, bool topk_indices_global) {
    checkDeviceTensor(q, "q");
    // Switch only when needed; RAII restores the caller device on normal and exceptional exits.
    const c10::OptionalDeviceGuard device_guard(c10::impl::VirtualGuardImpl(q.device().type()).getDevice() == q.device()
                                                    ? std::nullopt
                                                    : std::optional<c10::Device>(q.device()));
    checkDeviceTensor(k, "k");
    checkDeviceTensor(w, "w");
    checkDeviceTensor(topk_indices, "topk_indices");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 3 && w.dim() == 3 && topk_indices.dim() == 3,
                "sparse_indexer_predict expects q (B,Sq,Hq,D), k (B,Sk,D), w (B,Sq,Hq), topk_idxs (B,Sq,topk)");
    at::Tensor predict = torch::empty({q.size(0), q.size(1), topk_indices.size(2)}, q.options().dtype(at::kFloat));
    const auto q_dims  = q.sizes().vec();
    const auto k_dims  = k.sizes().vec();
    const auto w_dims  = w.sizes().vec();
    const auto topk_indices_dims = topk_indices.sizes().vec();
    const auto predict_dims      = predict.sizes().vec();

    // The query writes `required`, so it must run before the allocation reads
    // it; argument evaluation order is unspecified, hence two statements.
    std::uint64_t required = 0;
    TORCH_CHECK((topk_indices).scalar_type() == at::kInt && (predict).scalar_type() == at::kFloat,
                "flash_train.torch: unsupported tensor dtype combination");
    const std::uint8_t compute_type  = computeTypeCode({q.scalar_type(), k.scalar_type(), w.scalar_type()});
    const unsigned char query_status = querySparseIndexerPredict(
        q.data_ptr(), q_dims.data(), static_cast<std::uint8_t>(q_dims.size()), numericTypeCode(q), k.data_ptr(),
        k_dims.data(), static_cast<std::uint8_t>(k_dims.size()), numericTypeCode(k), w.data_ptr(), w_dims.data(),
        static_cast<std::uint8_t>(w_dims.size()), numericTypeCode(w), topk_indices.data_ptr(), topk_indices_dims.data(),
        static_cast<std::uint8_t>(topk_indices_dims.size()), predict.data_ptr(), predict_dims.data(),
        static_cast<std::uint8_t>(predict_dims.size()), sm_scale, topk_indices_global, &required, compute_type);
    TORCH_CHECK(query_status == 0, "flash_train.torch workspace query failed with status ",
                static_cast<unsigned int>(query_status));
    const at::Tensor workspace =
        torch::empty({static_cast<std::int64_t>(required)}, predict.options().dtype(at::kByte));
    const unsigned char status = callSparseIndexerPredict(
        q.data_ptr(), q_dims.data(), static_cast<std::uint8_t>(q_dims.size()), numericTypeCode(q), k.data_ptr(),
        k_dims.data(), static_cast<std::uint8_t>(k_dims.size()), numericTypeCode(k), w.data_ptr(), w_dims.data(),
        static_cast<std::uint8_t>(w_dims.size()), numericTypeCode(w), topk_indices.data_ptr(), topk_indices_dims.data(),
        static_cast<std::uint8_t>(topk_indices_dims.size()), predict.data_ptr(), predict_dims.data(),
        static_cast<std::uint8_t>(predict_dims.size()), sm_scale, topk_indices_global,
        (required == 0 ? nullptr : workspace.data_ptr()), required, currentHipStream(), compute_type);
    TORCH_CHECK(status == 0, "flash_train.torch.sparse_indexer_predict failed with status ",
                static_cast<unsigned int>(status));
    return predict;
}

// ------------------------------------------------------------------ KDA
using flash_train_torch::KdaBridgeAttributes;
using flash_train_torch::KdaBridgeView;

KdaBridgeView kdaView(const std::optional<at::Tensor>& t) {
    KdaBridgeView v{
        nullptr, {0, 0, 0, 0},
         1, flash_train_torch::kKdaFp32
    };
    if (!t.has_value() || !t->defined() || t->numel() == 0) { return v; }
    TORCH_CHECK(t->is_cuda() && t->is_contiguous(), "kda: tensors must be contiguous device tensors");
    TORCH_CHECK(t->dim() >= 1 && t->dim() <= 4, "kda: tensors must be rank 1..4");
    v.memory   = t->data_ptr();
    v.num_dims = static_cast<std::int32_t>(t->dim());
    for (int64_t i = 0; i < t->dim(); ++i) { v.dims[i] = t->size(i); }
    switch (t->scalar_type()) {
        case at::kBFloat16: v.type = flash_train_torch::kKdaBf16; break;
        case at::kFloat: v.type = flash_train_torch::kKdaFp32; break;
        case at::kInt: v.type = flash_train_torch::kKdaInt32; break;
        default: TORCH_CHECK(false, "kda: unsupported dtype ", t->scalar_type());
    }
    return v;
}

template<typename CreatePlan, std::size_t N>
at::Tensor runKda(CreatePlan create_plan, const std::array<KdaBridgeView, N>& views, KdaBridgeAttributes attributes,
                  const at::Tensor& like, const char* name, const std::optional<at::Tensor>& reuse_workspace) {
    std::uint64_t bytes  = 0;
    const char* message  = "";
    unsigned char status = 0;
    void* stream         = currentStream();
    void* plan           = create_plan(views.data(), attributes, &bytes, &status, &message);
    struct PlanGuard {
        void* p;
        ~PlanGuard() { flash_train_torch::destroyKdaPlan(p); }
    } guard{plan};
    TORCH_CHECK(status == 0 && plan != nullptr, name, " plan creation failed (status ",
                static_cast<unsigned int>(status), "): ", message);
    // The workspace comes from torch's caching allocator on the current stream; a CP phase that
    // reuses the preprocessing is handed the workspace of the phase that produced it.
    at::Tensor workspace;
    if (reuse_workspace.has_value() && reuse_workspace->defined()) {
        workspace = *reuse_workspace;
        TORCH_CHECK(static_cast<std::uint64_t>(workspace.numel()) >= bytes, name, " needs a ", bytes,
                    "-byte workspace, got ", workspace.numel());
    } else {
        workspace = torch::empty({static_cast<int64_t>(bytes)}, like.options().dtype(at::kByte));
    }
    status = flash_train_torch::executeKdaPlan(plan, bytes ? workspace.data_ptr() : nullptr, bytes, stream, &message);
    TORCH_CHECK(status == 0, name, " failed (status ", static_cast<unsigned int>(status), "): ", message);
    return workspace;
}

// o, q_rstd, k_rstd, aqk, akk, qn, kn, h, state. q_rstd/k_rstd are empty without l2norm_qk; the
// optional outputs are empty unless requested: save_qkn (l2norm_qk only) -> qn, kn; save_h -> h
// (the recurrent state h); keep_state -> state (h plus the backward's v_new operands). save_h and
// keep_state are exclusive.
std::vector<at::Tensor> kdaForward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& g,
                                   const at::Tensor& beta, const std::optional<at::Tensor>& a_log,
                                   const std::optional<at::Tensor>& dt_bias,
                                   const std::optional<at::Tensor>& cu_seqlens, double scale, double lower_bound,
                                   bool gate_in_kernel, bool l2norm_qk, bool keep_state, bool save_qkn, bool save_h,
                                   const std::optional<at::Tensor>& initial_state, bool output_final_state,
                                   int64_t cp_phase, const std::optional<at::Tensor>& cp_workspace,
                                   const std::optional<at::Tensor>& cp_out) {
    TORCH_CHECK(q.dim() == 3 && v.dim() == 3, "kda: q/k/v must be [T, H, D]");
    TORCH_CHECK(cp_phase >= 0 && cp_phase <= 6 && cp_phase != 5, "kda: forward cp_phase must be 0..4 or 6");
    TORCH_CHECK(!(keep_state && save_h), "kda: keep_state and save_h are exclusive");
    const int64_t T = q.size(0), H = q.size(1);
    // The prep stages one hand-off in o, so the phases that reuse it get the same buffer back.
    at::Tensor o = cp_out.has_value() && cp_out->defined() ? *cp_out : torch::empty_like(v);
    auto fopt         = q.options().dtype(at::kFloat);
    at::Tensor q_rstd = l2norm_qk ? torch::empty({T, H}, fopt) : torch::empty({0}, fopt);
    at::Tensor k_rstd = l2norm_qk ? torch::empty({T, H}, fopt) : torch::empty({0}, fopt);
    at::Tensor aqk    = torch::empty({T, H, 64}, q.options());
    at::Tensor akk    = torch::empty({T, H, 64}, q.options());
    const bool qkn    = save_qkn && l2norm_qk;
    at::Tensor qn     = qkn ? torch::empty_like(q) : torch::empty({0}, q.options());
    at::Tensor kn     = qkn ? torch::empty_like(k) : torch::empty({0}, k.options());
    const bool has_cu = cu_seqlens.has_value() && cu_seqlens->defined();
    const int64_t N   = has_cu ? cu_seqlens->numel() - 1 : 1;
    at::Tensor h      = torch::empty(
        {save_h ? static_cast<int64_t>(flash_train_torch::kdaSavedHElements(T, H, N, has_cu)) : 0}, q.options());
    at::Tensor state = torch::empty(
        {keep_state ? static_cast<int64_t>(flash_train_torch::kdaStateElements(T, H, N, has_cu)) : 0}, q.options());
    at::Tensor final_state = output_final_state ? torch::empty({cp_phase == 6 ? 2 * N : N, H, q.size(2), v.size(2)}, fopt)
                                                : torch::empty({0}, fopt);
    const std::array<KdaBridgeView, 19> views = {
        kdaView(q),   kdaView(k),      kdaView(v),      kdaView(g),   kdaView(beta), kdaView(a_log),
        kdaView(dt_bias), kdaView(cu_seqlens), kdaView(o), kdaView(q_rstd), kdaView(k_rstd), kdaView(aqk),
        kdaView(akk), kdaView(qn),     kdaView(kn),     kdaView(h),   kdaView(state),
        kdaView(initial_state), kdaView(final_state)};
    at::Tensor workspace = runKda(
        flash_train_torch::createKdaForwardPlan, views,
        KdaBridgeAttributes{static_cast<float>(scale), static_cast<float>(lower_bound), gate_in_kernel ? 1 : 0,
                            l2norm_qk ? 1 : 0, static_cast<std::int32_t>(cp_phase)},
        q, "ftrainKdaForward", cp_workspace);
    return {o, q_rstd, k_rstd, aqk, akk, qn, kn, h, state, final_state, workspace};
}

// dq, dk, dv, dg, dbeta, da_log, ddt_bias (the last two are empty without gate_in_kernel). q / k
// may be None when the forward saved qn / kn; h / state are the forward's optional outputs.
std::vector<at::Tensor> kdaBackward(const at::Tensor& d_o, const std::optional<at::Tensor>& q,
                                    const std::optional<at::Tensor>& k, const at::Tensor& v, const at::Tensor& g,
                                    const at::Tensor& beta, const std::optional<at::Tensor>& a_log,
                                    const std::optional<at::Tensor>& dt_bias,
                                    const std::optional<at::Tensor>& cu_seqlens, const at::Tensor& q_rstd,
                                    const at::Tensor& k_rstd, const at::Tensor& aqk, const at::Tensor& akk,
                                    const std::optional<at::Tensor>& qn, const std::optional<at::Tensor>& kn,
                                    const std::optional<at::Tensor>& h, const std::optional<at::Tensor>& state,
                                    double scale, double lower_bound, bool gate_in_kernel, bool l2norm_qk,
                                    const std::optional<at::Tensor>& initial_state,
                                    const std::optional<at::Tensor>& dht, bool output_dh0, int64_t cp_phase,
                                    const std::optional<at::Tensor>& cp_workspace,
                                    const std::optional<std::vector<at::Tensor>>& cp_outs) {
    const bool has_qk = q.has_value() && q->defined() && q->numel() > 0;
    TORCH_CHECK(has_qk || (qn.has_value() && qn->defined() && qn->numel() > 0), "kda: backward needs q/k or qn/kn");
    const at::Tensor& qs = has_qk ? *q : *qn;  // the [T, H, K] shape and options of q / k
    // dq | dk as one buffer: with qn / kn saved the backward stages its fp32 gate scratch there
    // (it would otherwise sit in the workspace beside the two idle outputs).
    TORCH_CHECK(cp_phase == 0 || cp_phase == 1 || cp_phase == 3 || cp_phase == 4,
                "kda: backward cp_phase must be 0, 1, 3 or 4");
    std::vector<int64_t> dqk_shape = {2};
    dqk_shape.insert(dqk_shape.end(), qs.sizes().begin(), qs.sizes().end());
    auto fopt = qs.options().dtype(at::kFloat);
    // The preprocessing stages hand-offs in the gradient buffers, so the phase that reuses it
    // writes its gradients into the buffers of the phase that produced them.
    const bool reuse_outs = cp_outs.has_value() && !cp_outs->empty();
    TORCH_CHECK(!reuse_outs || cp_outs->size() == 6,
                "kda: cp_outs must be (dqk, dv, dg, dbeta, da_log, ddt_bias)");
    at::Tensor dqk = reuse_outs ? (*cp_outs)[0] : torch::empty(dqk_shape, qs.options());
    at::Tensor dq = dqk[0], dk = dqk[1];
    at::Tensor dv       = reuse_outs ? (*cp_outs)[1] : torch::empty_like(v);
    at::Tensor dg       = reuse_outs ? (*cp_outs)[2] : torch::empty_like(g);
    at::Tensor dbeta    = reuse_outs ? (*cp_outs)[3] : torch::empty_like(beta);
    at::Tensor da_log   = reuse_outs ? (*cp_outs)[4]
                                     : (gate_in_kernel ? torch::empty_like(*a_log) : torch::empty({0}, fopt));
    at::Tensor ddt_bias = reuse_outs ? (*cp_outs)[5]
                                     : (gate_in_kernel ? torch::empty_like(*dt_bias) : torch::empty({0}, fopt));
    const bool has_cu = cu_seqlens.has_value() && cu_seqlens->defined();
    const int64_t N   = has_cu ? cu_seqlens->numel() - 1 : 1;
    at::Tensor dh0    = output_dh0 ? torch::empty({N, qs.size(1), qs.size(2), v.size(2)}, fopt) : torch::empty({0}, fopt);
    const std::array<KdaBridgeView, 27> views = {
        kdaView(d_o),     kdaView(q),          kdaView(k),      kdaView(v),      kdaView(g),     kdaView(beta),
        kdaView(a_log),   kdaView(dt_bias),    kdaView(cu_seqlens), kdaView(q_rstd), kdaView(k_rstd), kdaView(aqk),
        kdaView(akk),     kdaView(qn),         kdaView(kn),     kdaView(dq),     kdaView(dk),    kdaView(dv),
        kdaView(dg),      kdaView(dbeta),      kdaView(da_log), kdaView(ddt_bias), kdaView(h),   kdaView(state),
        kdaView(initial_state), kdaView(dht), kdaView(dh0)};
    at::Tensor workspace = runKda(
        flash_train_torch::createKdaBackwardPlan, views,
        KdaBridgeAttributes{static_cast<float>(scale), static_cast<float>(lower_bound), gate_in_kernel ? 1 : 0,
                            l2norm_qk ? 1 : 0, static_cast<std::int32_t>(cp_phase)},
        qs, "ftrainKdaBackward", cp_workspace);
    return {dq, dk, dv, dg, dbeta, da_log, ddt_bias, dh0, workspace, dqk};
}

}  // namespace

void bindGdn(py::module_& m);

void bindMoe(py::module_& module);

PYBIND11_MODULE(_flash_train_torch, m) {
    m.doc() = "flash-train PyTorch bindings";
    m.def("gemm", &gemm, "d = alpha * (a @ b) + beta * c on the current stream", py::arg("a"), py::arg("b"),
          py::arg("c") = std::nullopt, py::arg("alpha") = 1.0, py::arg("beta") = 0.0);
    bindMoe(m);

    m.def("compactify", &compactify, "Pack each row's valid selections to the front", py::arg("indices"));

    m.def("_compressor_input_compact_forward", &thdCompactForward);
    m.def("_compressor_rank_row_launch", &thdRankRows);
    m.def("_compressor_input_compact_backward", &thdCompactBackward);
    m.def("_build_attention_indices", &thdAttentionIndices);

    m.def("csa_compressor_bwd", &csaCompressorBwd, "Fused gated-pooling backward", py::arg("kv"), py::arg("score"),
          py::arg("ape"), py::arg("cu_seqlens"), py::arg("cu_seqlens_comp"), py::arg("grad_compressed"),
          py::arg("ratio"), py::arg("head_dim"), py::arg("coff"));

    m.def("csa_compressor_fwd", &csaCompressorFwd, "Fused gated-pooling forward", py::arg("kv"), py::arg("score"),
          py::arg("ape"), py::arg("cu_seqlens"), py::arg("cu_seqlens_comp"), py::arg("ratio"), py::arg("head_dim"),
          py::arg("coff"), py::arg("total_comp"));

    m.def("dense_attn_score", &denseAttnScore, "Dense attention scores and their row total", py::arg("q"), py::arg("k"),
          py::arg("lse"), py::arg("ratio") = 4, py::arg("softmax_scale") = 1.0);

    m.def("dense_attn_score_thd", &denseAttnScoreThd, "Packed-batch dense attention scores", py::arg("q"), py::arg("k"),
          py::arg("lse"), py::arg("cu_seqlens_q"), py::arg("cu_seqlens_kv"), py::arg("ratio") = 4,
          py::arg("softmax_scale") = 1.0, py::arg("max_seqlen_kv") = 0, py::arg("q_causal_offsets") = py::none());

    m.def("dense_indexer_score", &denseIndexerScore, "Dense indexer scores and log-sum-exp denominator", py::arg("q"),
          py::arg("k"), py::arg("w"), py::arg("ratio") = 4, py::arg("sm_scale") = 1.0);

    m.def("dense_indexer_score_thd", &denseIndexerScoreThd, "Packed-batch dense indexer scores and denominator",
          py::arg("q"), py::arg("k"), py::arg("w"), py::arg("cu_seqlens_q"), py::arg("cu_seqlens_kv"),
          py::arg("ratio") = 4, py::arg("sm_scale") = 1.0, py::arg("max_seqlen_kv") = 0,
          py::arg("q_causal_offsets") = py::none());

    m.def("h_aggregate_bwd", &hAggregateBwd, "Aggregation backward", py::arg("grad_aggregated"), py::arg("x"),
          py::arg("h_pre"));

    m.def("h_aggregate_fwd", &hAggregateFwd, "Weighted n-stream aggregation", py::arg("x"), py::arg("h_pre"),
          py::arg("out") = py::none());

    m.def("h_post_bda_bwd", &hPostBdaBwd,
          "h_post_bda backward; the bias gradient is produced only when the bias is given", py::arg("grad_output"),
          py::arg("residual"), py::arg("x"), py::arg("h_res"), py::arg("h_post"), py::arg("bias") = py::none(),
          py::arg("want_bias_gradient") = true, py::arg("bias_from_stored_x") = false);

    m.def("h_post_bda_fwd", &hPostBdaFwd, "h_res^T @ residual + h_post * (x + bias)", py::arg("h_res"),
          py::arg("residual"), py::arg("h_post"), py::arg("x"), py::arg("bias") = py::none());

    // Dense backward defaults match the DSA wrappers; compressed callers pass ratio explicitly.
    m.def("indexer_bwd_dense", &indexerBwdDense, "Dense indexer backward (updates index_score in place)",
          py::arg("index_q"), py::arg("weights"), py::arg("index_k"), py::arg("attn_score"), py::arg("attn_l1norm"),
          py::arg("index_score"), py::arg("index_lse"), py::arg("sm_scale") = 1.0, py::arg("loss_coeff") = 1.0,
          py::arg("grad_loss") = 1.0, py::arg("ratio") = 1);

    m.def("indexer_bwd_dense_thd", &indexerBwdDenseThd,
          "Packed-batch dense indexer backward (updates index_score in place)", py::arg("index_q"), py::arg("weights"),
          py::arg("index_k"), py::arg("attn_score"), py::arg("attn_l1norm"), py::arg("index_score"),
          py::arg("index_lse"), py::arg("cu_seqlens_q"), py::arg("cu_seqlens_k"), py::arg("sm_scale") = 1.0,
          py::arg("loss_coeff") = 1.0, py::arg("grad_loss") = 1.0, py::arg("ratio") = 1,
          py::arg("q_causal_offsets") = py::none());

    m.def("indexer_bwd_sparse", &indexerBwdSparse, "Sparse indexer backward (updates attn_score in place)",
          py::arg("index_q"), py::arg("weights"), py::arg("index_k"), py::arg("attn_score"), py::arg("index_score"),
          py::arg("topk_idxs"), py::arg("sm_scale") = 1.0, py::arg("loss_coeff") = 1.0, py::arg("grad_loss") = 1.0,
          py::arg("topk_indices_global") = false);

    m.def("indexer_fwd", &indexerFwd, "Dense indexer scores under the ratio-causal mask", py::arg("q"), py::arg("k"),
          py::arg("w"), py::arg("ratio") = 4, py::arg("sm_scale") = 1.0);

    m.def("indexer_fwd_thd", &indexerFwdThd, "Packed-batch dense indexer scores", py::arg("q"), py::arg("k"),
          py::arg("w"), py::arg("cu_seqlens_q"), py::arg("cu_seqlens_kv"), py::arg("ratio") = 4,
          py::arg("sm_scale") = 1.0, py::arg("max_seqlen_kv") = 0, py::arg("q_causal_offsets") = py::none());

    m.def("indexer_topk", &indexerTopK, "Per-row top-K selection", py::arg("input_values"), py::arg("seq_lens"),
          py::arg("top_k"), py::arg("next_n") = 1, py::arg("order_values") = true);

    m.def("indexer_topk_thd", &indexerTopKThd, "Packed-batch per-row top-K selection", py::arg("input_values"),
          py::arg("cu_seqlens_q"), py::arg("cu_seqlens_kv"), py::arg("ratio"), py::arg("top_k"),
          py::arg("order_values") = true, py::arg("q_causal_offsets") = py::none());

    m.def("proj_rms_bwd", &projRmsBwd, "Projection and RMS backward", py::arg("grad_proj"), py::arg("grad_r"),
          py::arg("x"), py::arg("weight"), py::arg("r"), py::arg("eps") = 1e-6);

    m.def("proj_rms_compute_h_bwd", &projRmsComputeHBwd,
          "compute_h backward: projection, weight, scalar, and bias gradients", py::arg("grad_h_pre"),
          py::arg("grad_h_post"), py::arg("grad_h_res"), py::arg("grad_r"), py::arg("h_pre"), py::arg("h_post"),
          py::arg("proj"), py::arg("r"), py::arg("x"), py::arg("weight"), py::arg("alpha_pre"), py::arg("alpha_post"),
          py::arg("alpha_res"), py::arg("n"), py::arg("eps") = 1e-6, py::arg("compute_h_eps") = 1e-6);

    m.def("proj_rms_compute_h_fwd", &projRmsComputeHFwd, "Projection, RMS factor, and mHC activation split",
          py::arg("x"), py::arg("weight"), py::arg("alpha_pre"), py::arg("alpha_post"), py::arg("alpha_res"),
          py::arg("bias"), py::arg("n"), py::arg("eps") = 1e-6, py::arg("compute_h_eps") = 1e-6,
          py::kw_only(), py::arg("save_fp32_projection") = false);

    m.def("proj_rms_fwd", &projRmsFwd, "Fused projection plus RMS factor", py::arg("x"), py::arg("weight"),
          py::arg("eps") = 1e-6);

    m.def("sinkhorn_bwd", &sinkhornBwd, "Sinkhorn-Knopp backward", py::arg("grad_output"), py::arg("m_init"),
          py::arg("num_iterations"), py::arg("eps") = 1e-6);

    m.def("sinkhorn_fwd", &sinkhornFwd, "Sinkhorn-Knopp projection plus its FP32 backward state", py::arg("logits"),
          py::arg("num_iterations"), py::arg("eps") = 1e-6);

    m.def("sparse_attn_bwd", &sparseAttnBwd, "Sparse attention backward", py::arg("q"), py::arg("kv"), py::arg("out"),
          py::arg("dout"), py::arg("lse"), py::arg("attn_sink"), py::arg("topk_idxs"), py::arg("softmax_scale") = 1.0,
          py::arg("topk_length") = py::none());

    m.def("sparse_attn_fwd", &sparseAttnFwd, "Sparse attention forward", py::arg("q"), py::arg("kv"),
          py::arg("attn_sink"), py::arg("topk_idxs"), py::arg("softmax_scale") = 1.0,
          py::arg("topk_length") = py::none());

    m.def("sparse_attn_fwd_indexer", &sparseAttnFwdIndexer, "Sparse attention forward with the indexer statistics",
          py::arg("q"), py::arg("kv"), py::arg("attn_sink"), py::arg("topk_idxs"), py::arg("softmax_scale") = 1.0,
          py::arg("indexer_topk") = 0, py::arg("topk_length") = py::none());

    m.def("sparse_attn_target", &sparseAttnTarget, "Normalized teacher scores on the selected entries", py::arg("q"),
          py::arg("k"), py::arg("lse"), py::arg("topk_idxs"), py::arg("softmax_scale") = 1.0,
          py::arg("topk_indices_global") = false);

    m.def("sparse_indexer_predict", &sparseIndexerPredict, "Sparse indexer predictions", py::arg("q"), py::arg("k"),
          py::arg("w"), py::arg("topk_idxs"), py::arg("sm_scale") = 1.0, py::arg("topk_indices_global") = false);
    bindGdn(m);
    m.def("kda_forward", &kdaForward,
          "KDA forward on the current stream -> (o, q_rstd, k_rstd, aqk, akk, qn, kn, h, state, final_state, workspace)", py::arg("q"),
          py::arg("k"), py::arg("v"), py::arg("g"), py::arg("beta"), py::arg("a_log"), py::arg("dt_bias"),
          py::arg("cu_seqlens"), py::arg("scale"), py::arg("lower_bound"), py::arg("gate_in_kernel"),
          py::arg("l2norm_qk"), py::arg("keep_state") = false, py::arg("save_qkn") = false, py::arg("save_h") = false,
          py::arg("initial_state") = std::nullopt, py::arg("output_final_state") = false, py::arg("cp_phase") = 0,
          py::arg("cp_workspace") = std::nullopt, py::arg("cp_out") = std::nullopt);
    m.def("kda_backward", &kdaBackward,
          "KDA backward on the current stream -> (dq, dk, dv, dg, dbeta, da_log, ddt_bias, dh0, workspace, dqk)", py::arg("d_o"),
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("g"), py::arg("beta"), py::arg("a_log"), py::arg("dt_bias"),
          py::arg("cu_seqlens"), py::arg("q_rstd"), py::arg("k_rstd"), py::arg("aqk"), py::arg("akk"), py::arg("qn"),
          py::arg("kn"), py::arg("h"), py::arg("state"), py::arg("scale"), py::arg("lower_bound"),
          py::arg("gate_in_kernel"), py::arg("l2norm_qk"), py::arg("initial_state") = std::nullopt,
          py::arg("dht") = std::nullopt, py::arg("output_dh0") = false, py::arg("cp_phase") = 0,
          py::arg("cp_workspace") = std::nullopt, py::arg("cp_outs") = std::nullopt);
}
