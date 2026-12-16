# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek Sparse Attention: the indexer, sparse attention, their KL loss, the CSA compressor and the THD layout."""

import torch

from flash_train.flash_train_torch.dsa import build_attention_indices as _build_attention_indices
from flash_train.flash_train_torch.dsa import compactify as _compactify
from flash_train.flash_train_torch.dsa import compressor_input_compact_backward as _compressor_input_compact_backward
from flash_train.flash_train_torch.dsa import compressor_input_compact_forward as _compressor_input_compact_forward
from flash_train.flash_train_torch.dsa import compressor_rank_row as _compressor_rank_row
from flash_train.flash_train_torch.dsa import csa_compressor_bwd as _csa_compressor_bwd
from flash_train.flash_train_torch.dsa import csa_compressor_fwd as _csa_compressor_fwd
from flash_train.flash_train_torch.dsa import dense_attn_score as _dense_attn_score
from flash_train.flash_train_torch.dsa import dense_attn_score_thd as _dense_attn_score_thd
from flash_train.flash_train_torch.dsa import dense_indexer_score as _dense_indexer_score
from flash_train.flash_train_torch.dsa import dense_indexer_score_thd as _dense_indexer_score_thd
from flash_train.flash_train_torch.dsa import indexer_bwd_dense as _indexer_bwd_dense
from flash_train.flash_train_torch.dsa import indexer_bwd_dense_thd as _indexer_bwd_dense_thd
from flash_train.flash_train_torch.dsa import indexer_bwd_sparse as _indexer_bwd_sparse
from flash_train.flash_train_torch.dsa import indexer_fwd as _indexer_fwd
from flash_train.flash_train_torch.dsa import indexer_fwd_thd as _indexer_fwd_thd
from flash_train.flash_train_torch.dsa import indexer_topk as _indexer_topk
from flash_train.flash_train_torch.dsa import sparse_attn_bwd as _sparse_attn_bwd
from flash_train.flash_train_torch.dsa import sparse_attn_target as _sparse_attn_target
from flash_train.flash_train_torch.dsa import sparse_indexer_predict as _sparse_indexer_predict


def _contiguous_all(*tensors):
    return tuple(t.contiguous() for t in tensors)


def _check_thd_metadata(cu_seqlens_q, cu_seqlens_kv, max_seqlen_kv) -> None:
    if cu_seqlens_q is None or cu_seqlens_kv is None:
        raise ValueError("THD mode requires both cu_seqlens_q and cu_seqlens_kv")
    if max_seqlen_kv is None:
        raise ValueError("THD mode requires max_seqlen_kv")


class DSANamespace:
    @staticmethod
    def sparse_attention_backward_wrapper(
        q: torch.Tensor,
        kv: torch.Tensor,
        out: torch.Tensor,
        dout: torch.Tensor,
        lse: torch.Tensor,
        attn_sink: torch.Tensor,
        topk_idxs: torch.Tensor,
        *,
        softmax_scale: float = 1.0,
        topk_length: torch.Tensor | None = None,
    ) -> dict:
        """Sparse attention backward; returns ``{'dq', 'dkv', 'd_sink'}``."""

        q, kv, out = _contiguous_all(q, kv, out)
        dq, dkv, dsink = _sparse_attn_bwd(
            q=q,
            kv=kv,
            out=out,
            dout=dout,
            lse=lse,
            attn_sink=attn_sink,
            topk_idxs=topk_idxs,
            softmax_scale=softmax_scale,
            topk_length=topk_length,
        )
        return {"dq": dq, "dkv": dkv, "d_sink": dsink}

    @staticmethod
    def indexer_forward_wrapper(
        q: torch.Tensor,
        k: torch.Tensor,
        w: torch.Tensor,
        ratio: int = 4,
        qhead_per_kv_head: int | None = None,
        sm_scale: float = 1.0,
        cu_seqlens_q: torch.Tensor | None = None,
        cu_seqlens_kv: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        max_seqlen_q: int | None = None,
        max_seqlen_kv: int | None = None,
        max_seqlen_k: int | None = None,
        q_causal_offsets: torch.Tensor | None = None,
    ) -> dict:
        """Indexer forward: dense scores over all KV.

        BSHD by default; THD when ``cu_seqlens_q``/``cu_seqlens_kv`` are
        supplied. ``cu_seqlens_k``/``max_seqlen_k`` are accepted as aliases,
        matching the official wrapper convention.
        """

        del qhead_per_kv_head, max_seqlen_q  # the kernels are MQA; the argument is API compatibility
        if cu_seqlens_k is not None and cu_seqlens_kv is None:
            cu_seqlens_kv = cu_seqlens_k
        if max_seqlen_k is not None and max_seqlen_kv is None:
            max_seqlen_kv = max_seqlen_k
        is_thd = cu_seqlens_q is not None or cu_seqlens_kv is not None
        if not is_thd and q_causal_offsets is not None:
            raise ValueError("q_causal_offsets requires THD metadata")
        if is_thd:
            _check_thd_metadata(cu_seqlens_q, cu_seqlens_kv, max_seqlen_kv)

        q, k, w = _contiguous_all(q, k, w)
        if is_thd:
            scores = _indexer_fwd_thd(
                q=q,
                k=k,
                w=w,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_kv=cu_seqlens_kv,
                ratio=ratio,
                sm_scale=sm_scale,
                max_seqlen_kv=max_seqlen_kv,
                q_causal_offsets=q_causal_offsets,
            )
        else:
            scores = _indexer_fwd(q=q, k=k, w=w, ratio=ratio, sm_scale=sm_scale)
        return {"scores": scores}

    @staticmethod
    def dense_indexer_score_recompute_wrapper(
        q: torch.Tensor,
        k: torch.Tensor,
        w: torch.Tensor,
        *,
        ratio: int = 4,
        qhead_per_kv_head: int | None = None,
        sm_scale: float = 1.0,
        cu_seqlens_q: torch.Tensor | None = None,
        cu_seqlens_kv: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        max_seqlen_q: int | None = None,
        max_seqlen_kv: int | None = None,
        max_seqlen_k: int | None = None,
        q_causal_offsets: torch.Tensor | None = None,
    ) -> dict:
        """Dense indexer score; returns ``{'out', 'denom'}``, both FP32.

        BSHD by default; THD when ``cu_seqlens_q``/``cu_seqlens_kv`` are
        supplied. ``cu_seqlens_k``/``max_seqlen_k`` are accepted as aliases,
        matching the official wrapper convention.
        """

        del qhead_per_kv_head, max_seqlen_q
        if cu_seqlens_k is not None and cu_seqlens_kv is None:
            cu_seqlens_kv = cu_seqlens_k
        if max_seqlen_k is not None and max_seqlen_kv is None:
            max_seqlen_kv = max_seqlen_k
        is_thd = cu_seqlens_q is not None or cu_seqlens_kv is not None
        if not is_thd and q_causal_offsets is not None:
            raise ValueError("q_causal_offsets requires THD metadata")
        if is_thd:
            _check_thd_metadata(cu_seqlens_q, cu_seqlens_kv, max_seqlen_kv)

        q, k, w = _contiguous_all(q, k, w)
        if is_thd:
            out, denom = _dense_indexer_score_thd(
                q=q,
                k=k,
                w=w,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_kv=cu_seqlens_kv,
                ratio=ratio,
                sm_scale=sm_scale,
                max_seqlen_kv=max_seqlen_kv,
                q_causal_offsets=q_causal_offsets,
            )
        else:
            out, denom = _dense_indexer_score(q=q, k=k, w=w, ratio=ratio, sm_scale=sm_scale)
        return {"out": out, "denom": denom}

    @staticmethod
    def sparse_indexer_score_recompute_wrapper(
        q: torch.Tensor,
        k: torch.Tensor,
        w: torch.Tensor,
        topk_idxs: torch.Tensor,
        sm_scale: float = 1.0,
        *,
        softmax_scale: float | None = None,
        qhead_per_kv_head: int | None = None,
        topk_indices_global: bool = False,
    ) -> dict:
        """Recompute sparse indexer scores; returns ``{'predict'}``."""

        del qhead_per_kv_head
        if softmax_scale is None:
            softmax_scale = sm_scale
        q, k, w = _contiguous_all(q, k, w)
        predict = _sparse_indexer_predict(
            q=q,
            k=k,
            w=w,
            topk_idxs=topk_idxs,
            softmax_scale=softmax_scale,
            topk_indices_global=topk_indices_global,
        )
        return {"predict": predict}

    @staticmethod
    def sparse_attn_score_recompute_wrapper(
        q: torch.Tensor,
        k: torch.Tensor,
        lse: torch.Tensor,
        topk_idxs: torch.Tensor,
        softmax_scale: float = 1.0,
        *,
        sm_scale: float | None = None,
        qhead_per_kv_head: int | None = None,
        topk_indices_global: bool = False,
        topk_length: torch.Tensor | None = None,
    ) -> dict:
        """Recompute attention targets over each row's consumed prefix; returns ``{'target'}``."""

        del qhead_per_kv_head
        if topk_length is not None:
            if topk_length.shape != topk_idxs.shape[:-1]:
                raise ValueError("topk_length must match the top-k row dimensions")
            positions = torch.arange(topk_idxs.shape[-1], device=topk_idxs.device)
            topk_idxs = topk_idxs.masked_fill(positions >= topk_length.to(device=topk_idxs.device).unsqueeze(-1), -1)
        if sm_scale is None:
            sm_scale = softmax_scale
        q, k = _contiguous_all(q, k)
        target = _sparse_attn_target(
            q=q,
            k=k,
            lse=lse,
            topk_idxs=topk_idxs,
            softmax_scale=sm_scale,
            topk_indices_global=topk_indices_global,
        )
        return {"target": target}

    @staticmethod
    def dense_attn_score_recompute_wrapper(
        q: torch.Tensor,
        k: torch.Tensor,
        lse: torch.Tensor,
        softmax_scale: float = 1.0,
        *,
        ratio: int = 4,
        qhead_per_kv_head: int | None = None,
        cu_seqlens_q: torch.Tensor | None = None,
        cu_seqlens_kv: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        max_seqlen_q: int | None = None,
        max_seqlen_kv: int | None = None,
        max_seqlen_k: int | None = None,
        q_causal_offsets: torch.Tensor | None = None,
    ) -> dict:
        """Framework attention recomputation with positional softmax scale; returns ``{'out', 'denom'}``, both FP32."""

        del qhead_per_kv_head, max_seqlen_q
        if cu_seqlens_k is not None and cu_seqlens_kv is None:
            cu_seqlens_kv = cu_seqlens_k
        if max_seqlen_k is not None and max_seqlen_kv is None:
            max_seqlen_kv = max_seqlen_k
        is_thd = cu_seqlens_q is not None or cu_seqlens_kv is not None
        if not is_thd and q_causal_offsets is not None:
            raise ValueError("q_causal_offsets requires THD metadata")
        if is_thd:
            _check_thd_metadata(cu_seqlens_q, cu_seqlens_kv, max_seqlen_kv)
        q, k = _contiguous_all(q, k)
        if is_thd:
            out, denom = _dense_attn_score_thd(
                q=q,
                k=k,
                lse=lse,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_kv=cu_seqlens_kv,
                ratio=ratio,
                softmax_scale=softmax_scale,
                max_seqlen_kv=max_seqlen_kv,
                q_causal_offsets=q_causal_offsets,
            )
        else:
            out, denom = _dense_attn_score(q=q, k=k, lse=lse, ratio=ratio, softmax_scale=softmax_scale)
        return {"out": out, "denom": denom}

    @staticmethod
    def indexer_top_k_wrapper(
        input_values: torch.Tensor,
        seq_lens: torch.Tensor,
        top_k: int,
        next_n: int = 1,
        return_val: bool = True,
    ) -> dict:
        """Per-row top-K selection; returns ``{'indices', 'values'}``.

        ``values`` is ``None`` when ``return_val`` is False, matching the
        official wrapper convention.
        """
        indices, values = _indexer_topk(
            input_values=input_values,
            seq_lens=seq_lens,
            top_k=top_k,
            next_n=next_n,
            order_values=return_val,
        )
        return {"indices": indices, "values": values if return_val else None}

    @staticmethod
    def compactify_wrapper(indices: torch.Tensor) -> dict:
        """Pack the valid selections; returns ``{'indices', 'topk_length'}``."""
        output, topk_length = _compactify(indices=indices)
        return {"indices": output, "topk_length": topk_length}

    @staticmethod
    def indexer_backward_wrapper(
        index_q: torch.Tensor,
        weights: torch.Tensor,
        index_k: torch.Tensor,
        attn_score: torch.Tensor,
        index_score: torch.Tensor,
        topk_indices: torch.Tensor,
        *,
        sm_scale: float = 1.0,
        loss_coeff: float = 1.0,
        grad_loss: torch.Tensor,
        topk_indices_global: bool = False,
        block_I: int | None = None,
    ) -> dict:
        """Sparse indexer backward; ``block_I`` is a cuDNN-only tuning hint.

        Returns ``{'d_index_q', 'd_weights', 'd_index_k'}``.

        BF16 and the wide ordered path accept an FP32 GPU ``grad_loss`` scalar without a host readback.

        ``attn_score`` is updated in place (the kernel reads the target and
        writes the selection gradient through it).
        """

        del block_I
        index_q, weights, index_k = _contiguous_all(index_q, weights, index_k)
        _, dq, dw, dk = _indexer_bwd_sparse(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            index_score=index_score,
            topk_idxs=topk_indices,
            sm_scale=sm_scale,
            loss_coeff=loss_coeff,
            grad_loss=grad_loss,
            topk_indices_global=topk_indices_global,
        )
        return {"d_index_q": dq, "d_weights": dw, "d_index_k": dk}

    @staticmethod
    def dense_indexer_backward_wrapper(
        index_q: torch.Tensor,
        weights: torch.Tensor,
        index_k: torch.Tensor,
        attn_score: torch.Tensor,
        attn_l1norm: torch.Tensor,
        index_score: torch.Tensor,
        index_lse: torch.Tensor,
        *,
        sm_scale: float = 1.0,
        loss_coeff: float = 1.0,
        grad_loss: torch.Tensor,
        ratio: int = 1,
        cu_seqlens_q: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        cu_seqlens_kv: torch.Tensor | None = None,
        max_seqlen_q: int | None = None,
        max_seqlen_k: int | None = None,
        max_seqlen_kv: int | None = None,
        q_causal_offsets: torch.Tensor | None = None,
        block_I: int | None = None,
    ) -> dict:
        """Dense indexer backward; returns the three indexer gradients.

        ``block_I`` is a cuDNN tuning hint; flash-train selects its own kernel.
        ``index_score`` is overwritten by the selection gradient.
        An FP32 GPU ``grad_loss`` scalar is read on the stream. The default is uncompressed
        causal attention (ratio=1); pass the compression ratio explicitly.
        """

        if cu_seqlens_k is None:
            cu_seqlens_k = cu_seqlens_kv
        is_thd = cu_seqlens_q is not None or cu_seqlens_k is not None
        if not is_thd and q_causal_offsets is not None:
            raise ValueError("q_causal_offsets requires THD metadata")
        if is_thd and (cu_seqlens_q is None or cu_seqlens_k is None):
            raise ValueError("THD mode requires both cu_seqlens_q and cu_seqlens_k")
        index_q, weights, index_k = _contiguous_all(index_q, weights, index_k)
        if is_thd:
            _, dq, dw, dk = _indexer_bwd_dense_thd(
                index_q=index_q,
                weights=weights,
                index_k=index_k,
                attn_score=attn_score,
                attn_l1norm=attn_l1norm,
                index_score=index_score,
                index_lse=index_lse,
                sm_scale=sm_scale,
                loss_coeff=loss_coeff,
                grad_loss=grad_loss,
                ratio=ratio,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                q_causal_offsets=q_causal_offsets,
            )
        else:
            _, dq, dw, dk = _indexer_bwd_dense(
                index_q=index_q,
                weights=weights,
                index_k=index_k,
                attn_score=attn_score,
                attn_l1norm=attn_l1norm,
                index_score=index_score,
                index_lse=index_lse,
                sm_scale=sm_scale,
                loss_coeff=loss_coeff,
                grad_loss=grad_loss,
                ratio=ratio,
            )
        return {"d_index_q": dq, "d_weights": dw, "d_index_k": dk}

    @staticmethod
    def csa_compressor_forward_wrapper(
        kv: torch.Tensor,
        score: torch.Tensor,
        ape: torch.Tensor,
        cu_seqlens: torch.Tensor,
        cu_seqlens_comp: torch.Tensor,
        ratio: int,
        head_dim: int,
        coff: int,
        total_comp: int,
    ) -> dict:
        """Fused gated-pooling forward; returns ``{'out'}``."""
        out = _csa_compressor_fwd(
            kv=kv,
            score=score,
            ape=ape,
            cu_seqlens=cu_seqlens,
            cu_seqlens_comp=cu_seqlens_comp,
            ratio=ratio,
            head_dim=head_dim,
            coff=coff,
            total_comp=total_comp,
        )
        return {"out": out}

    @staticmethod
    def csa_compressor_backward_wrapper(
        kv: torch.Tensor,
        score: torch.Tensor,
        ape: torch.Tensor,
        cu_seqlens: torch.Tensor,
        cu_seqlens_comp: torch.Tensor,
        grad_out: torch.Tensor,
        ratio: int,
        head_dim: int,
        coff: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused gated-pooling backward; returns ``(gkv, gs, gape)``."""
        gkv, gs, gape = _csa_compressor_bwd(
            kv=kv,
            score=score,
            ape=ape,
            cu_seqlens=cu_seqlens,
            cu_seqlens_comp=cu_seqlens_comp,
            grad_compressed=grad_out,
            ratio=ratio,
            head_dim=head_dim,
            coff=coff,
        )
        return gkv, gs, gape


def run_compressor_input_compact_bwd(
    grad_hidden_compact: torch.Tensor,
    grad_hidden_local: torch.Tensor,
    grad_boundary_hidden: torch.Tensor,
    cu_seqlens: torch.Tensor,
    n_seq: int,
    global_start: int,
    l_local: int,
    ratio: int,
    d_comp: int,
    d_window: int,
    compact_len: int,
    row_width: int,
    total_work: int,
):
    """Write the two supplied gradient buffers using the CuTe launch ABI."""
    if (
        n_seq != cu_seqlens.numel() - 1
        or grad_hidden_compact.shape != (compact_len, row_width)
        or grad_hidden_local.shape != (l_local, row_width)
        or grad_boundary_hidden.shape != (d_window, row_width)
        or total_work != l_local + d_window
    ):
        raise ValueError("inconsistent compressor backward launch geometry")
    grad_hidden_compact, cu_seqlens = _contiguous_all(grad_hidden_compact, cu_seqlens)
    _compressor_input_compact_backward(
        grad_hidden_compact,
        cu_seqlens,
        (grad_hidden_local, grad_boundary_hidden),
        global_start,
        grad_hidden_local.shape[0],
        grad_boundary_hidden.shape[0],
        ratio,
        d_comp,
    )


def run_compressor_input_compact_fwd(
    hidden_local: torch.Tensor,
    boundary_hidden: torch.Tensor,
    hidden_compact: torch.Tensor,
    cu_seqlens: torch.Tensor,
    comp_ids: torch.Tensor,
    position_ids: torch.Tensor,
    local_cu_seqlens: torch.Tensor,
    local_cu_seqlens_comp: torch.Tensor,
    cu_seqlens_comp: torch.Tensor,
    n_seq: int,
    global_start: int,
    l_local: int,
    ratio: int,
    d_comp: int,
    d_window: int,
    compact_len: int,
    row_width: int,
):
    """Compaction launch with the Megatron CuTe argument order and output buffers."""
    if (
        hidden_local.shape != (l_local, row_width)
        or boundary_hidden.shape != (d_window, row_width)
        or hidden_compact.shape != (compact_len, row_width)
        or n_seq != cu_seqlens.numel() - 1
        or ratio <= 0
        or compact_len % ratio != 0
    ):
        raise ValueError("inconsistent compressor forward launch geometry")
    hidden_local, boundary_hidden, cu_seqlens = _contiguous_all(hidden_local, boundary_hidden, cu_seqlens)
    _compressor_input_compact_forward(
        hidden_local,
        boundary_hidden,
        cu_seqlens,
        (hidden_compact, comp_ids, position_ids, local_cu_seqlens, local_cu_seqlens_comp, cu_seqlens_comp),
        global_start,
        ratio,
        d_comp,
        compact_len // ratio,
        None,
        0,
    )


def run_compressor_rank_row(
    cu_seqlens: torch.Tensor,
    cu_seqlens_comp: torch.Tensor,
    seq_to_rank_row: torch.Tensor,
    n_seq: int,
    l_local: int,
    cp_size: int,
    ratio: int,
    d_comp: int,
    c_cap: int,
    seq_major_rows: int,
):
    """Build sequence-major to rank-major rows as a separate launch."""
    if n_seq != cu_seqlens.numel() - 1 or seq_to_rank_row.numel() != seq_major_rows:
        raise ValueError("inconsistent compressor rank-row launch geometry")
    _compressor_rank_row(
        cu_seqlens.contiguous(),
        cu_seqlens_comp,
        seq_to_rank_row,
        l_local,
        cp_size,
        ratio,
        d_comp,
        c_cap,
    )


def run_build_attention_indices(
    cu_seqlens: torch.Tensor,
    cu_seqlens_unpadded: torch.Tensor,
    cu_seqlens_compressed: torch.Tensor,
    indexer_topk: torch.Tensor,
    seq_to_rank_row: torch.Tensor,
    topk_idxs: torch.Tensor,
    topk_length: torch.Tensor,
    indexer_physical_rows: torch.Tensor,
    q_padding_mask: torch.Tensor,
    window_indices_out: torch.Tensor,
    n_seq: int,
    global_start: int,
    l_local: int,
    d_window: int,
    window_size: int,
    ratio: int,
    compressed_width: int,
    seq_major_rows: int,
    compressed_rows: int,
    compressed_base: int,
    total_width: int,
    index_mode: int,
    compressed_is_sequence_major: bool,
    has_unpadded_seqlens: bool,
    compressed_topk_is_physical: bool,
    mask_padding_rows: bool,
    emit_window_indices: bool,
    launch_work: int,
):
    """Translate CuTe's mode flags and placeholder tensors into the HIP launch."""
    if index_mode not in (0, 1, 2):
        raise ValueError("unsupported attention index_mode")
    if n_seq != cu_seqlens.numel() - 1 or launch_work != l_local * (128 if index_mode else 1):
        raise ValueError("inconsistent attention launch geometry")
    for_indexer_loss = index_mode == 2
    if has_unpadded_seqlens and q_padding_mask.dtype not in (torch.uint8, torch.bool):
        raise ValueError("q_padding_mask must have byte or bool storage")
    _build_attention_indices(
        cu_seqlens.contiguous(),
        global_start,
        l_local,
        d_window,
        window_size,
        ratio,
        compressed_width,
        None if index_mode == 1 else indexer_topk.contiguous(),
        cu_seqlens_compressed.contiguous(),
        None if compressed_is_sequence_major else seq_to_rank_row.contiguous(),
        for_indexer_loss,
        compressed_base,
        compressed_rows,
        compressed_is_sequence_major,
        cu_seqlens_unpadded.contiguous() if has_unpadded_seqlens else None,
        compressed_topk_is_physical,
        mask_padding_rows,
        window_indices_out if emit_window_indices else None,
        (
            topk_idxs,
            None if for_indexer_loss else topk_length,
            indexer_physical_rows if for_indexer_loss else None,
            q_padding_mask.view(torch.bool) if has_unpadded_seqlens else None,
        ),
        total_width,
        seq_major_rows,
    )


DSA = DSANamespace()

__all__ = [
    "DSA",
    "run_compressor_input_compact_bwd",
    "run_compressor_input_compact_fwd",
    "run_compressor_rank_row",
    "run_build_attention_indices",
]
