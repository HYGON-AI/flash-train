# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek Sparse Attention: the indexer, sparse attention, their KL loss, the CSA compressor and the THD layout."""

from flash_train.flash_train_torch.dsa import (
    CompressedLayout,
    compactify,
    csa_compressor_backward,
    csa_compressor_forward,
    dense_attention_score,
    dense_indexer_score,
    indexer_backward_dense,
    indexer_backward_sparse,
    indexer_forward,
    indexer_topk,
    sparse_attention_backward,
    sparse_attention_forward,
    sparse_attention_forward_indexer,
    sparse_attention_target,
    sparse_indexer_predict,
    thd_attention_indices,
    thd_compressor_compact_backward,
    thd_compressor_compact_forward,
    thd_compressor_rank_row,
)

__all__ = [
    "CompressedLayout",
    "compactify",
    "csa_compressor_backward",
    "csa_compressor_forward",
    "dense_attention_score",
    "dense_indexer_score",
    "indexer_backward_dense",
    "indexer_backward_sparse",
    "indexer_forward",
    "indexer_topk",
    "sparse_attention_backward",
    "sparse_attention_forward",
    "sparse_attention_forward_indexer",
    "sparse_attention_target",
    "sparse_indexer_predict",
    "thd_attention_indices",
    "thd_compressor_compact_backward",
    "thd_compressor_compact_forward",
    "thd_compressor_rank_row",
]
