# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DSA compatibility layer: the ``hip_dsa`` / ``cudnn.DSA`` calling convention.

``flash_train.torch`` itself exposes pure operators: every call takes input tensors
and returns outputs allocated by the binding. Frameworks that were written against ``cudnn.DSA`` or
``hip_dsa`` instead call *named wrappers* whose arguments and return values
follow the vendor convention (keyword-only scales, optional metadata, and
results returned as a dict or a tuple).

This module is that adapter: it keeps the vendor-facing shapes and names and
turns each one into the corresponding ``flash_train.torch`` operator. Porting a
call site is then an import change::

    from flash_train.torch import DSA                      # instead of hip_dsa
    from flash_train.torch import sparse_attn_forward      # instead of hip_dsa

The adapters only normalize arguments and package results. A shape the library does not implement raises, exactly as the
HIP-only ``hip_dsa`` package raised when a kernel was missing.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Optional, Tuple

import torch

from torch.autograd.function import once_differentiable

from . import _flash_train_torch as _HIP_KERNELS
from ._flash_train_torch import (
    compactify as _compactify_op,
    csa_compressor_bwd as _csa_compressor_bwd_op,
    csa_compressor_fwd as _csa_compressor_fwd_op,
    dense_attn_score as _dense_attn_score_op,
    dense_attn_score_thd as _dense_attn_score_thd_op,
    sparse_attn_fwd as _sparse_attn_fwd_op,
    sparse_attn_fwd_indexer as _sparse_attn_fwd_indexer_op,
    sparse_attn_bwd as _sparse_attn_bwd_op,
    sparse_attn_target as _sparse_attn_target_op,
    sparse_indexer_predict as _sparse_indexer_predict_op,
    indexer_bwd_dense as _indexer_bwd_dense_op,
    indexer_bwd_dense_thd as _indexer_bwd_dense_thd_op,
    indexer_bwd_sparse as _indexer_bwd_sparse_op,
    indexer_fwd as _indexer_fwd_op,
    indexer_fwd_thd as _indexer_fwd_thd_op,
    indexer_topk as _indexer_topk_op,
    indexer_topk_thd as _indexer_topk_thd_op,
    dense_indexer_score as _dense_indexer_score_op,
    dense_indexer_score_thd as _dense_indexer_score_thd_op,
)


def _contiguous_inputs(*tensors):
    return tuple(t.contiguous() for t in tensors)


def _check_thd_metadata(cu_seqlens_q, cu_seqlens_kv, max_seqlen_kv) -> None:
    if cu_seqlens_q is None or cu_seqlens_kv is None:
        raise ValueError("THD mode requires both cu_seqlens_q and cu_seqlens_kv")
    if max_seqlen_kv is None:
        raise ValueError("THD mode requires max_seqlen_kv")


def _stable_thd_topk(scores, cu_q, cu_k, q_offsets, ratio, topk):
    rows, cols = scores.shape
    query = torch.arange(rows, dtype=torch.int32, device=scores.device)
    seq = torch.bucketize(query, cu_q[1:], right=True).clamp_max(cu_q.numel() - 2)
    local_q = query - cu_q[seq]
    visible = (local_q.to(torch.int64) + q_offsets[seq] + 1).div(ratio, rounding_mode="floor")
    visible = torch.minimum(visible, cu_k[seq + 1] - cu_k[seq]).clamp_min_(0)
    visible.masked_fill_(query >= cu_q[seq + 1], 0)
    key = torch.arange(cols, dtype=torch.int32, device=scores.device)
    scores.masked_fill_(key >= visible.unsqueeze(1), -torch.inf)
    values, indices = scores.sort(dim=-1, descending=True, stable=True)
    values = values[:, :topk].contiguous()
    indices = indices[:, :topk].to(torch.int32).masked_fill_(~values.isfinite(), -1)
    return indices, values


@torch.no_grad()
def indexer_top_k_thd_chunked(
    q, k, w, *, topk, ratio, cu_seqlens_q, cu_seqlens_kv, max_seqlen_kv,
    q_causal_offsets=None, return_softmax=False, deterministic=False, max_score_bytes=1 << 30,
):
    """Run BF16 packed-THD HIP scoring and Top-K with bounded score storage.

    Q, K and W use shapes (total_q, heads, dim), (total_k, dim) and
    (total_q, heads). W already includes the indexer softmax scale.
    Device metadata keeps the original per-sequence key prefixes and
    optional absolute query offsets. Results are packed-local int32
    indices, int32 valid counts and optionally FP32 Top-K probabilities.
    Invalid slots use -1 indices and zero probabilities.

    The score budget is in bytes and each chunk has at least one row.
    An explicit deterministic request or PyTorch's deterministic mode
    orders equal scores by column. The supported native route only sorts
    candidates; the fallback size estimate reserves full-row sort buffers.
    """
    if torch.version.hip is None or not q.is_cuda:
        raise RuntimeError("Chunked THD indexer Top-K requires compiled HIP kernels and a HIP device")
    if q.ndim != 3 or k.ndim != 2 or w.shape != q.shape[:2] or k.size(1) != q.size(2):
        raise ValueError("Chunked THD expects Q [rows, heads, dim], K [keys, dim], W [rows, heads]")
    if any(t.device != q.device or t.dtype != torch.bfloat16 for t in (q, k, w)):
        raise ValueError("Chunked THD requires BF16 Q, K and W on one HIP device")
    if (cu_seqlens_q.ndim != 1 or cu_seqlens_q.numel() < 2
            or cu_seqlens_kv.shape != cu_seqlens_q.shape
            or any(t.dtype != torch.int32 or t.device != q.device
                   for t in (cu_seqlens_q, cu_seqlens_kv))):
        raise ValueError("Chunked THD requires matching int32 prefix vectors on the HIP device")
    if q_causal_offsets is not None and (
        q_causal_offsets.shape != cu_seqlens_q[:-1].shape
        or q_causal_offsets.dtype != torch.int32
        or q_causal_offsets.device != q.device
    ):
        raise ValueError("Chunked THD requires one int32 causal offset per segment")
    topk, ratio, width = int(topk), int(ratio), int(max_seqlen_kv)
    selected_width = min(topk, width)
    if not 0 < selected_width <= 4096 or ratio <= 0 or max_score_bytes <= 0 or k.size(0) == 0:
        raise ValueError("Invalid chunked THD indexer geometry or score budget")

    ordered = deterministic or torch.are_deterministic_algorithms_enabled()
    native_narrow_order = (
        ordered and 1024 < width <= 16384 and selected_width <= 2048
        and torch.cuda.get_device_properties(q.device).gcnArchName.split(":", 1)[0] in ("gfx936", "gfx938")
    )
    # The native ordered path uses a small per-row candidate sort. A stable
    # full-row sort is needed only for narrow shapes outside that coverage.
    stable_sort = ordered and width <= 16384 and not native_narrow_order
    bytes_per_row = width * (16 if stable_sort else 4)
    chunk_rows = max(1, int(max_score_bytes) // bytes_per_row)
    rows = q.size(0)
    chunks = (rows + chunk_rows - 1) // chunk_rows
    with torch.cuda.device(q.device):
        indices = torch.full((rows, topk), -1, dtype=torch.int32, device=q.device)
        lengths = torch.empty((rows,), dtype=torch.int32, device=q.device)
        softmax = torch.zeros((rows, topk), dtype=torch.float32, device=q.device) if return_softmax else None
        cu_k = cu_seqlens_kv.contiguous()
        k = k.unsqueeze(1).contiguous()
        for part in range(chunks):
            start, end = part * rows // chunks, (part + 1) * rows // chunks
            cu_q = (cu_seqlens_q - start).clamp_(0, end - start)
            offsets = (start - cu_seqlens_q[:-1]).clamp_min_(0)
            if q_causal_offsets is not None:
                offsets.add_(q_causal_offsets)
            scores = _indexer_fwd_thd_op(
                q=q[start:end].contiguous(),
                k=k,
                w=w[start:end].contiguous(),
                cu_seqlens_q=cu_q,
                cu_seqlens_kv=cu_k,
                ratio=ratio,
                sm_scale=1.0,
                max_seqlen_kv=width,
                q_causal_offsets=offsets,
            )
            if stable_sort:
                ids, values = _stable_thd_topk(scores, cu_q, cu_k, offsets, ratio, selected_width)
            else:
                ids, values = _indexer_topk_thd_op(
                    input_values=scores,
                    cu_seqlens_q=cu_q,
                    cu_seqlens_kv=cu_k,
                    ratio=ratio,
                    top_k=selected_width,
                    order_values=return_softmax or native_narrow_order,
                    q_causal_offsets=offsets,
                )
            del scores
            indices[start:end, :selected_width].copy_(ids)
            valid = ids >= 0
            lengths[start:end].copy_(valid.sum(dim=-1, dtype=torch.int32))
            if softmax is not None:
                logits = values.masked_fill(~valid, -torch.inf)
                logits.masked_fill_(~valid.any(dim=-1, keepdim=True), 0)
                probs = logits.softmax(dim=-1).masked_fill_(~valid, 0)
                softmax[start:end, :selected_width].copy_(probs)
    return indices, lengths, softmax


# ---------------------------------------------------------------------------
# Sparse attention forward (FlashMLA replacement)
# ---------------------------------------------------------------------------


def sparse_attn_forward(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    *,
    softmax_scale: float = 1.0,
    topk_length: Optional[torch.Tensor] = None,
    d_v: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(out (T,H,512), lse (T,H) f32)``; only ``d_v=512`` is supported."""
    q, kv = _contiguous_inputs(q, kv)
    if d_v != 512:
        raise ValueError("sparse attention forward only supports d_v=512")
    out, lse = _sparse_attn_fwd_op(
        q=q,
        kv=kv,
        attn_sink=attn_sink,
        topk_idxs=topk_idxs,
        softmax_scale=softmax_scale,
        topk_length=topk_length,
    )
    return out, lse


def sparse_attn_fwd_indexer(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    *,
    softmax_scale: float = 1.0,
    topk_length: Optional[torch.Tensor] = None,
    d_v: int = 512,
    indexer_topk: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused forward with the indexer region.

    Returns ``(out (T,H,d_v), max_logits (T,H), lse (T,H), lse_indexer (T,H))``
    with ``max_logits``/``lse``/``lse_indexer`` in FP32, matching the
    ``hip_dsa`` wrapper.
    """
    q, kv = _contiguous_inputs(q, kv)
    if d_v != 512:
        raise ValueError("sparse attention forward only supports d_v=512")
    if indexer_topk <= 0:
        raise ValueError("sparse_attn_fwd_indexer requires indexer_topk > 0")
    out, max_logits, lse, lse_indexer = _sparse_attn_fwd_indexer_op(
        q=q,
        kv=kv,
        attn_sink=attn_sink,
        topk_idxs=topk_idxs,
        softmax_scale=softmax_scale,
        indexer_topk=indexer_topk,
        topk_length=topk_length,
    )
    return out, max_logits, lse, lse_indexer


# THD context-parallel layout

def can_launch_thd_layout(tensor):
    """Check if a device tensor can use this extension's THD layout launchers."""
    return torch.version.hip is not None and tensor.is_cuda and hasattr(_HIP_KERNELS, "_build_attention_indices")


can_launch_cute_layout = can_launch_thd_layout


def _layout_stream(stream, tensor):
    if stream is None:
        return nullcontext()
    if not isinstance(stream, torch.cuda.Stream):
        stream = torch.cuda.ExternalStream(int(stream), device=tensor.device)
    if stream.device != tensor.device:
        raise ValueError("launch stream must be on the same device as the input")
    return torch.cuda.stream(stream)


def _layout_op(name):
    op = getattr(_HIP_KERNELS, name, None)
    if op is None:
        raise RuntimeError("THD layout requires the Hygon HIP Torch extension")
    return op


def launch_compressor_input_compact_forward(
    hidden_local, boundary_hidden, cu_seqlens, global_start, ratio, d_comp, c_cap, cp_size, *, out
):
    """Write the seven compressor outputs into caller-provided tensors."""
    compact, groups, positions, local_cu, local_comp, global_comp, rank_rows = out
    ratio, c_cap = int(ratio), int(c_cap)
    _layout_op("_compressor_input_compact_forward")(
        hidden_local.contiguous(), boundary_hidden.contiguous(), cu_seqlens.contiguous(),
        (compact, groups, positions, local_cu, local_comp, global_comp),
        int(global_start), ratio, int(d_comp), c_cap, rank_rows, int(cp_size),
    )


def launch_compressor_input_compact_backward(
    grad_hidden_compact, cu_seqlens, global_start, ratio, d_comp, *, out
):
    """Write the local and left-halo gradients into the two tensors in ``out``."""
    grad_hidden, grad_boundary = out
    _layout_op("_compressor_input_compact_backward")(
        grad_hidden_compact.contiguous(), cu_seqlens.contiguous(), out, int(global_start),
        grad_hidden.shape[0], grad_boundary.shape[0], int(ratio), int(d_comp),
    )


class CompressorInputCompact(torch.autograd.Function):
    """Pack whole compression groups from local hidden rows and their left halo.

    Call ``apply(hidden_local, boundary_hidden, cu_seqlens, global_start,
    ratio, d_comp, c_cap, cp_size)``. The prefix vector contains global,
    padded sequence boundaries. The hidden tensors have matching trailing
    dimensions and dtype (BF16, FP16, or FP32). Output storage is sized by
    the fixed per-rank capacity ``c_cap``.

    Returns compact hidden rows, group IDs, RoPE position IDs, local token
    prefixes, local group prefixes, global group prefixes, and a map from
    global sequence-major groups to rank-major all-gather rows. Backward
    returns gradients for both hidden inputs.
    """

    @staticmethod
    def forward(ctx, hidden_local, boundary_hidden, cu_seqlens, global_start, ratio, d_comp, c_cap, cp_size):
        cu = cu_seqlens.contiguous()
        global_start, ratio, d_comp, c_cap, cp_size = map(int, (global_start, ratio, d_comp, c_cap, cp_size))
        if ratio < 1 or c_cap < 1:
            raise ValueError(f"ratio and c_cap must both be >= 1, got ratio={ratio}, c_cap={c_cap}.")
        result = _layout_op("_compressor_input_compact_forward")(
            hidden_local.contiguous(), boundary_hidden.contiguous(), cu, None,
            global_start, ratio, d_comp, c_cap, None, cp_size,
        )
        rows, halo = hidden_local.shape[0], boundary_hidden.shape[0]
        ctx.save_for_backward(cu)
        ctx.geometry = (global_start, rows, ratio, d_comp, halo)
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(*result[1:])
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_hidden_compact, *grad_metadata):
        if grad_hidden_compact is None:
            return (None,) * 8
        (cu,) = ctx.saved_tensors
        global_start, rows, ratio, d_comp, halo = ctx.geometry
        grad_local, grad_halo = _layout_op("_compressor_input_compact_backward")(
            grad_hidden_compact.contiguous(), cu, None, global_start, rows, halo, ratio, d_comp,
        )
        return grad_local, grad_halo, None, None, None, None, None, None


def build_attention_indices(
    cu_seqlens,
    global_start,
    l_local,
    d_window,
    window_size,
    ratio,
    compressed_width,
    compressed_topk=None,
    cu_seqlens_compressed=None,
    seq_to_rank_row=None,
    for_indexer_loss=False,
    compressed_base=None,
    compressed_rows=None,
    compressed_is_sequence_major=False,
    cu_seqlens_unpadded=None,
    output_alignment=1,
    compressed_topk_is_physical=False,
    mask_padding_rows=False,
    window_indices_out=None,
    *,
    out=None,
):
    """Build flat sparse-attention indices from contiguous CP token intervals.

    Prefix vectors are int32 or int64 device tensors. ``compressed_topk`` is
    int32 and either sequence-relative or already in physical sequence-major
    order. For a rank-major KV buffer, supply its ``seq_to_rank_row`` map.
    ``window_indices_out``, if supplied, is a contiguous int32 output buffer
    of shape ``[l_local, window_size]`` on the same device.

    Returns ``(indices, topk_length, indexer_physical_rows, q_padding_mask)``.
    In indexer-loss mode, physical compressed row IDs replace the lengths.
    The padding mask is present when unpadded prefixes are supplied.
    Pass these four output buffers in ``out`` to reuse caller-owned storage.
    Use ``None`` for the outputs disabled by the selected mode.
    """
    local_rows, halo_rows, compressed_width = int(l_local), int(d_window), int(compressed_width)
    if compressed_base is None:
        compressed_base = halo_rows + local_rows
    if compressed_rows is None:
        if compressed_width > 0:
            raise ValueError("compressed_rows is required when compressed_width is nonzero")
        compressed_rows = 0

    window, alignment = int(window_size), int(output_alignment)
    if (not 0 < alignment <= 2**31 - 1 or not 0 <= local_rows <= 2**31 - 1
            or window < 0 or compressed_width < 0):
        raise ValueError("invalid attention output geometry")
    width = (window + compressed_width + alignment - 1) // alignment * alignment
    if width > 2**31 - 1:
        raise ValueError("attention output width must fit in int32")
    result = _layout_op("_build_attention_indices")(
        cu_seqlens.contiguous(), int(global_start), local_rows, halo_rows,
        window, int(ratio), compressed_width,
        None if compressed_topk is None else compressed_topk.contiguous(),
        None if cu_seqlens_compressed is None else cu_seqlens_compressed.contiguous(),
        None if seq_to_rank_row is None else seq_to_rank_row.contiguous(),
        bool(for_indexer_loss), int(compressed_base), int(compressed_rows),
        bool(compressed_is_sequence_major),
        None if cu_seqlens_unpadded is None else cu_seqlens_unpadded.contiguous(),
        bool(compressed_topk_is_physical), bool(mask_padding_rows), window_indices_out, out, width, None,
    )
    return result if out is None else tuple(out)


def launch_build_attention_indices(*args, out, **kwargs):
    """Write the outputs of :func:`build_attention_indices` in place."""
    build_attention_indices(*args, out=out, **kwargs)


def _compressor_input_compact_fwd_launch(
    hidden_local, boundary_hidden, hidden_compact, cu_seqlens, comp_ids, position_ids,
    local_cu_seqlens, local_cu_seqlens_comp, cu_seqlens_comp, n_seq, global_start,
    l_local, ratio, d_comp, d_window, compact_len, row_width, stream,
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
    with _layout_stream(stream, hidden_local):
        _layout_op("_compressor_input_compact_forward")(
            hidden_local.contiguous(), boundary_hidden.contiguous(), cu_seqlens.contiguous(),
            (hidden_compact, comp_ids, position_ids, local_cu_seqlens, local_cu_seqlens_comp, cu_seqlens_comp),
            global_start, ratio, d_comp, compact_len // ratio, None, 0,
        )


def _compressor_rank_row_launch(
    cu_seqlens, cu_seqlens_comp, seq_to_rank_row, n_seq, l_local, cp_size,
    ratio, d_comp, c_cap, seq_major_rows, stream,
):
    """Build sequence-major to rank-major rows as a separate launch."""
    if n_seq != cu_seqlens.numel() - 1 or seq_to_rank_row.numel() != seq_major_rows:
        raise ValueError("inconsistent compressor rank-row launch geometry")
    with _layout_stream(stream, cu_seqlens):
        _layout_op("_compressor_rank_row_launch")(
            cu_seqlens.contiguous(), cu_seqlens_comp, seq_to_rank_row, l_local, cp_size, ratio, d_comp, c_cap,
        )


def _compressor_input_compact_bwd_launch(
    grad_hidden_compact, grad_hidden_local, grad_boundary_hidden, cu_seqlens,
    n_seq, global_start, l_local, ratio, d_comp, d_window, compact_len,
    row_width, total_work, stream,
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
    with _layout_stream(stream, grad_hidden_compact):
        launch_compressor_input_compact_backward(
            grad_hidden_compact, cu_seqlens, global_start, ratio, d_comp,
            out=(grad_hidden_local, grad_boundary_hidden),
        )


def _build_attention_indices_launch(
    cu_seqlens, cu_seqlens_unpadded, cu_seqlens_compressed, indexer_topk,
    seq_to_rank_row, topk_idxs, topk_length, indexer_physical_rows, q_padding_mask,
    window_indices_out, n_seq, global_start, l_local, d_window, window_size,
    ratio, compressed_width, seq_major_rows, compressed_rows, compressed_base,
    total_width, index_mode, compressed_is_sequence_major, has_unpadded_seqlens,
    compressed_topk_is_physical, mask_padding_rows, emit_window_indices, launch_work, stream,
):
    """Translate CuTe's mode flags and placeholder tensors into the HIP launch."""
    if index_mode not in (0, 1, 2):
        raise ValueError("unsupported attention index_mode")
    if n_seq != cu_seqlens.numel() - 1 or launch_work != l_local * (128 if index_mode else 1):
        raise ValueError("inconsistent attention launch geometry")
    for_indexer_loss = index_mode == 2
    if has_unpadded_seqlens and q_padding_mask.dtype not in (torch.uint8, torch.bool):
        raise ValueError("q_padding_mask must have byte or bool storage")
    with _layout_stream(stream, cu_seqlens):
        _layout_op("_build_attention_indices")(
            cu_seqlens.contiguous(), global_start, l_local, d_window, window_size,
            ratio, compressed_width, None if index_mode == 1 else indexer_topk.contiguous(),
            cu_seqlens_compressed.contiguous(),
            None if compressed_is_sequence_major else seq_to_rank_row.contiguous(),
            for_indexer_loss, compressed_base, compressed_rows, compressed_is_sequence_major,
            cu_seqlens_unpadded.contiguous() if has_unpadded_seqlens else None,
            compressed_topk_is_physical, mask_padding_rows,
            window_indices_out if emit_window_indices else None,
            (topk_idxs, None if for_indexer_loss else topk_length,
             indexer_physical_rows if for_indexer_loss else None,
             q_padding_mask.view(torch.bool) if has_unpadded_seqlens else None),
            total_width, seq_major_rows,
        )

# Public CuTe-signature aliases, also available by the internal name for
# dispatchers that resolve the launcher through its __name__.
compressor_input_compact_fwd = _compressor_input_compact_fwd_launch
compressor_input_compact_bwd = _compressor_input_compact_bwd_launch
compressor_rank_row = _compressor_rank_row_launch
build_attention_indices_launch = _build_attention_indices_launch


# ---------------------------------------------------------------------------
# The cudnn.DSA-shaped namespace
# ---------------------------------------------------------------------------


class DSANamespace:
    """``cudnn.DSA``-compatible attribute access backed by ``flash_train.torch``."""

    _is_hip_backend = True
    _backend_name = "flash_train.torch"

    CompressorInputCompact = CompressorInputCompact
    build_attention_indices = staticmethod(build_attention_indices)
    build_attention_indices_launch = staticmethod(build_attention_indices_launch)
    can_launch_cute_layout = staticmethod(can_launch_cute_layout)
    can_launch_thd_layout = staticmethod(can_launch_thd_layout)
    compressor_input_compact_bwd = staticmethod(compressor_input_compact_bwd)
    compressor_input_compact_fwd = staticmethod(compressor_input_compact_fwd)
    compressor_rank_row = staticmethod(compressor_rank_row)
    launch_build_attention_indices = staticmethod(launch_build_attention_indices)
    launch_compressor_input_compact_backward = staticmethod(launch_compressor_input_compact_backward)
    launch_compressor_input_compact_forward = staticmethod(launch_compressor_input_compact_forward)
    _build_attention_indices_launch = staticmethod(_build_attention_indices_launch)
    _compressor_input_compact_bwd_launch = staticmethod(_compressor_input_compact_bwd_launch)
    _compressor_input_compact_fwd_launch = staticmethod(_compressor_input_compact_fwd_launch)
    _compressor_rank_row_launch = staticmethod(_compressor_rank_row_launch)

    # -- sparse attention ---------------------------------------------------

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
        topk_length: Optional[torch.Tensor] = None,
    ) -> dict:
        """Sparse attention backward; returns ``{'dq', 'dkv', 'd_sink'}``."""
        q, kv, out = _contiguous_inputs(q, kv, out)
        dq, dkv, dsink = _sparse_attn_bwd_op(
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

    # -- indexer ------------------------------------------------------------

    @staticmethod
    def indexer_forward_wrapper(
        q: torch.Tensor,
        k: torch.Tensor,
        w: torch.Tensor,
        ratio: int = 4,
        qhead_per_kv_head: Optional[int] = None,
        sm_scale: float = 1.0,
        cu_seqlens_q: Optional[torch.Tensor] = None,
        cu_seqlens_kv: Optional[torch.Tensor] = None,
        cu_seqlens_k: Optional[torch.Tensor] = None,
        max_seqlen_q: Optional[int] = None,
        max_seqlen_kv: Optional[int] = None,
        max_seqlen_k: Optional[int] = None,
        q_causal_offsets: Optional[torch.Tensor] = None,
    ) -> dict:
        """Indexer forward: dense scores over all KV.

        BSHD by default; THD when ``cu_seqlens_q``/``cu_seqlens_kv`` are
        supplied. ``cu_seqlens_k``/``max_seqlen_k`` are accepted as aliases,
        matching the official wrapper convention.
        """
        q, k, w = _contiguous_inputs(q, k, w)
        del qhead_per_kv_head  # the kernels are MQA; the argument is API compatibility
        if cu_seqlens_k is not None and cu_seqlens_kv is None:
            cu_seqlens_kv = cu_seqlens_k
        if max_seqlen_k is not None and max_seqlen_kv is None:
            max_seqlen_kv = max_seqlen_k
        is_thd = cu_seqlens_q is not None or cu_seqlens_kv is not None
        if not is_thd and q_causal_offsets is not None:
            raise ValueError("q_causal_offsets requires THD metadata")
        if is_thd:
            _check_thd_metadata(cu_seqlens_q, cu_seqlens_kv, max_seqlen_kv)
            scores = _indexer_fwd_thd_op(
                q=q,
                k=k,
                w=w,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_kv=cu_seqlens_kv,
                ratio=ratio,
                sm_scale=sm_scale,
                max_seqlen_kv=int(max_seqlen_kv),
                q_causal_offsets=q_causal_offsets,
            )
        else:
            scores = _indexer_fwd_op(q=q, k=k, w=w, ratio=ratio, sm_scale=sm_scale)
        return {"scores": scores}

    @staticmethod
    def dense_indexer_score(
        q: torch.Tensor,
        k: torch.Tensor,
        w: torch.Tensor,
        *,
        ratio: int = 4,
        qhead_per_kv_head: Optional[int] = None,
        sm_scale: float = 1.0,
        cu_seqlens_q: Optional[torch.Tensor] = None,
        cu_seqlens_kv: Optional[torch.Tensor] = None,
        max_seqlen_q: Optional[int] = None,
        max_seqlen_kv: Optional[int] = None,
        q_causal_offsets: Optional[torch.Tensor] = None,
    ) -> dict:
        """Dense indexer score; returns ``{'out', 'denom'}``, both FP32."""
        q, k, w = _contiguous_inputs(q, k, w)
        del qhead_per_kv_head, max_seqlen_q
        is_thd = cu_seqlens_q is not None or cu_seqlens_kv is not None
        if not is_thd and q_causal_offsets is not None:
            raise ValueError("q_causal_offsets requires THD metadata")
        if is_thd:
            _check_thd_metadata(cu_seqlens_q, cu_seqlens_kv, max_seqlen_kv)
            out, denom = _dense_indexer_score_thd_op(
                q=q,
                k=k,
                w=w,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_kv=cu_seqlens_kv,
                ratio=ratio,
                sm_scale=sm_scale,
                max_seqlen_kv=int(max_seqlen_kv),
                q_causal_offsets=q_causal_offsets,
            )
        else:
            out, denom = _dense_indexer_score_op(
                q=q, k=k, w=w, ratio=ratio, sm_scale=sm_scale
            )
        return {"out": out, "denom": denom}

    @staticmethod
    def sparse_indexer_predict(
        q: torch.Tensor,
        k: torch.Tensor,
        w: torch.Tensor,
        topk_idxs: torch.Tensor,
        *,
        softmax_scale: float = 1.0,
        topk_indices_global: bool = False,
    ) -> dict:
        """Sparse indexer predict; returns ``{'predict'}``."""
        q, k, w = _contiguous_inputs(q, k, w)
        predict = _sparse_indexer_predict_op(
            q=q,
            k=k,
            w=w,
            topk_idxs=topk_idxs,
            sm_scale=softmax_scale,
            topk_indices_global=topk_indices_global,
        )
        return {"predict": predict}

    @staticmethod
    def sparse_indexer_score_recompute_wrapper(
        q,
        k,
        w,
        topk_idxs,
        sm_scale=1.0,
        *,
        softmax_scale=None,
        qhead_per_kv_head=None,
        topk_indices_global=False,
    ) -> dict:
        """Recompute sparse indexer scores using the framework scale spelling."""
        return DSANamespace.sparse_indexer_predict(
            q,
            k,
            w,
            topk_idxs,
            softmax_scale=sm_scale if softmax_scale is None else softmax_scale,
            topk_indices_global=topk_indices_global,
        )

    @staticmethod
    def sparse_attn_target(
        q: torch.Tensor,
        k: torch.Tensor,
        lse: torch.Tensor,
        topk_idxs: torch.Tensor,
        *,
        softmax_scale: float = 1.0,
        topk_indices_global: bool = False,
    ) -> dict:
        """Sparse attention target; returns ``{'target'}``."""
        q, k = _contiguous_inputs(q, k)
        target = _sparse_attn_target_op(
            q=q,
            k=k,
            lse=lse,
            topk_idxs=topk_idxs,
            softmax_scale=softmax_scale,
            topk_indices_global=topk_indices_global,
        )
        return {"target": target}

    @staticmethod
    def sparse_attn_score_recompute_wrapper(
        q,
        k,
        lse,
        topk_idxs,
        softmax_scale=1.0,
        *,
        sm_scale=None,
        qhead_per_kv_head=None,
        topk_indices_global=False,
        topk_length=None,
    ) -> dict:
        """Recompute attention targets over each row's consumed prefix."""
        if topk_length is not None:
            if topk_length.shape != topk_idxs.shape[:-1]:
                raise ValueError("topk_length must match the top-k row dimensions")
            positions = torch.arange(topk_idxs.shape[-1], device=topk_idxs.device)
            topk_idxs = topk_idxs.masked_fill(
                positions >= topk_length.to(device=topk_idxs.device).unsqueeze(-1), -1
            )
        return DSANamespace.sparse_attn_target(
            q,
            k,
            lse,
            topk_idxs,
            softmax_scale=softmax_scale if sm_scale is None else sm_scale,
            topk_indices_global=topk_indices_global,
        )

    @staticmethod
    def dense_attn_score(
        q: torch.Tensor,
        k: torch.Tensor,
        lse: torch.Tensor,
        *,
        ratio: int = 4,
        qhead_per_kv_head: Optional[int] = None,
        sm_scale: float = 1.0,
        cu_seqlens_q: Optional[torch.Tensor] = None,
        cu_seqlens_kv: Optional[torch.Tensor] = None,
        max_seqlen_q: Optional[int] = None,
        max_seqlen_kv: Optional[int] = None,
        q_causal_offsets: Optional[torch.Tensor] = None,
    ) -> dict:
        """Dense attention score; returns ``{'out', 'denom'}``, both FP32."""
        q, k = _contiguous_inputs(q, k)
        del qhead_per_kv_head, max_seqlen_q
        is_thd = cu_seqlens_q is not None or cu_seqlens_kv is not None
        if not is_thd and q_causal_offsets is not None:
            raise ValueError("q_causal_offsets requires THD metadata")
        if is_thd:
            _check_thd_metadata(cu_seqlens_q, cu_seqlens_kv, max_seqlen_kv)
            out, denom = _dense_attn_score_thd_op(
                q=q,
                k=k,
                lse=lse,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_kv=cu_seqlens_kv,
                ratio=ratio,
                softmax_scale=sm_scale,
                max_seqlen_kv=int(max_seqlen_kv),
                q_causal_offsets=q_causal_offsets,
            )
        else:
            out, denom = _dense_attn_score_op(
                q=q, k=k, lse=lse, ratio=ratio, softmax_scale=sm_scale
            )
        return {"out": out, "denom": denom}

    @staticmethod
    def dense_indexer_score_recompute_wrapper(
        q,
        k,
        w,
        *,
        ratio=1,
        sm_scale=1.0,
        qhead_per_kv_head=None,
        cu_seqlens_q=None,
        cu_seqlens_kv=None,
        cu_seqlens_k=None,
        max_seqlen_q=None,
        max_seqlen_kv=None,
        max_seqlen_k=None,
        q_causal_offsets=None,
    ) -> dict:
        """Framework dense indexer recomputation (ratio defaults to one)."""
        return DSANamespace.dense_indexer_score(
            q,
            k,
            w,
            ratio=ratio,
            sm_scale=sm_scale,
            qhead_per_kv_head=qhead_per_kv_head,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_kv=cu_seqlens_kv if cu_seqlens_kv is not None else cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_kv=max_seqlen_kv if max_seqlen_kv is not None else max_seqlen_k,
            q_causal_offsets=q_causal_offsets,
        )

    @staticmethod
    def dense_attn_score_recompute_wrapper(
        q,
        k,
        lse,
        softmax_scale=1.0,
        *,
        ratio=1,
        qhead_per_kv_head=None,
        cu_seqlens_q=None,
        cu_seqlens_kv=None,
        cu_seqlens_k=None,
        max_seqlen_q=None,
        max_seqlen_kv=None,
        max_seqlen_k=None,
        q_causal_offsets=None,
    ) -> dict:
        """Framework attention recomputation with positional softmax scale."""
        return DSANamespace.dense_attn_score(
            q,
            k,
            lse,
            ratio=ratio,
            sm_scale=softmax_scale,
            qhead_per_kv_head=qhead_per_kv_head,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_kv=cu_seqlens_kv if cu_seqlens_kv is not None else cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_kv=max_seqlen_kv if max_seqlen_kv is not None else max_seqlen_k,
            q_causal_offsets=q_causal_offsets,
        )

    # -- top-K / compactify -------------------------------------------------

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
        indices, values = _indexer_topk_op(
            input_values=input_values,
            seq_lens=seq_lens,
            top_k=top_k,
            next_n=next_n,
            order_values=bool(return_val),
        )
        return {"indices": indices, "values": values if return_val else None}

    @staticmethod
    def indexer_top_k_thd_wrapper(
        input_values: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_kv: torch.Tensor,
        ratio: int,
        top_k: int,
        *,
        return_val: bool = True,
        q_causal_offsets: Optional[torch.Tensor] = None,
    ) -> dict:
        """Packed-batch top-K; returns ``{'indices', 'values'}``."""
        indices, values = _indexer_topk_thd_op(
            input_values=input_values,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_kv=cu_seqlens_kv,
            ratio=ratio,
            top_k=top_k,
            order_values=bool(return_val),
            q_causal_offsets=q_causal_offsets,
        )
        return {"indices": indices, "values": values if return_val else None}

    @staticmethod
    def compactify_wrapper(indices: torch.Tensor) -> dict:
        """Pack the valid selections; returns ``{'indices', 'topk_length'}``."""
        output, topk_length = _compactify_op(indices=indices)
        return {"indices": output, "topk_length": topk_length}

    # -- indexer backward ---------------------------------------------------

    @staticmethod
    def indexer_backward_sparse(
        index_q: torch.Tensor,
        weights: torch.Tensor,
        index_k: torch.Tensor,
        attn_score: torch.Tensor,
        index_score: torch.Tensor,
        topk_indices: torch.Tensor,
        *,
        sm_scale: float = 1.0,
        loss_coeff: float = 1.0,
        grad_loss: float | torch.Tensor = 1.0,
        topk_indices_global: bool = False,
    ) -> dict:
        """Sparse indexer backward; returns ``{'d_index_q', 'd_weights', 'd_index_k'}``.

        BF16 and the wide ordered path accept an FP32 GPU ``grad_loss`` scalar without a host readback.

        ``attn_score`` is updated in place (the kernel reads the target and
        writes the selection gradient through it).
        """
        index_q, weights, index_k = _contiguous_inputs(index_q, weights, index_k)
        _, dq, dw, dk = _indexer_bwd_sparse_op(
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
    def indexer_backward_dense(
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
        grad_loss: float | torch.Tensor = 1.0,
        ratio: int = 1,
    ) -> dict:
        """Dense indexer backward; returns the three indexer gradients.

        An FP32 GPU ``grad_loss`` scalar is read on the stream. Like
        ``dense_indexer_backward_wrapper``, the default is uncompressed
        causal attention (ratio=1); pass the compression ratio explicitly.
        """
        index_q, weights, index_k = _contiguous_inputs(index_q, weights, index_k)
        _, dq, dw, dk = _indexer_bwd_dense_op(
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
    def dense_indexer_backward_wrapper(
        index_q,
        weights,
        index_k,
        attn_score,
        attn_l1norm,
        index_score,
        index_lse,
        *,
        sm_scale=1.0,
        loss_coeff=1.0,
        grad_loss=1.0,
        ratio=1,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        cu_seqlens_kv=None,
        max_seqlen_q=None,
        max_seqlen_k=None,
        max_seqlen_kv=None,
        q_causal_offsets=None,
        block_I=None,
    ) -> dict:
        """Dense KL backward, including packed sequences and causal offsets.

        ``block_I`` is a cuDNN tuning hint; flash-train selects its own kernel.
        ``index_score`` is overwritten by the selection gradient.
        An FP32 GPU ``grad_loss`` scalar is read on the stream.
        """
        if cu_seqlens_k is None:
            cu_seqlens_k = cu_seqlens_kv
        inputs = dict(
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
        if cu_seqlens_q is None and cu_seqlens_k is None:
            if q_causal_offsets is not None:
                raise ValueError("q_causal_offsets requires THD metadata")
            return DSANamespace.indexer_backward_dense(**inputs)
        if cu_seqlens_q is None or cu_seqlens_k is None:
            raise ValueError(
                "dense indexer backward THD mode requires both cu_seqlens_q and cu_seqlens_k"
            )
        iq, iw, ik = _contiguous_inputs(index_q, weights, index_k)
        inputs.update(index_q=iq, weights=iw, index_k=ik)
        _, dq, dw, dk = _indexer_bwd_dense_thd_op(
            **inputs,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            q_causal_offsets=q_causal_offsets,
        )
        return {"d_index_q": dq, "d_weights": dw, "d_index_k": dk}

    @staticmethod
    def indexer_backward_wrapper(
        index_q,
        weights,
        index_k,
        attn_score,
        index_score,
        topk_indices,
        *,
        sm_scale=1.0,
        loss_coeff=1.0,
        grad_loss=1.0,
        topk_indices_global=False,
        block_I=None,
    ) -> dict:
        """Sparse KL backward; ``block_I`` is a cuDNN-only tuning hint."""
        return DSANamespace.indexer_backward_sparse(
            index_q,
            weights,
            index_k,
            attn_score,
            index_score,
            topk_indices,
            sm_scale=sm_scale,
            loss_coeff=loss_coeff,
            grad_loss=grad_loss,
            topk_indices_global=topk_indices_global,
        )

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
        out = _csa_compressor_fwd_op(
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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused gated-pooling backward; returns ``(gkv, gs, gape)``."""
        gkv, gs, gape = _csa_compressor_bwd_op(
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


DSA = DSANamespace()

__all__ = [
    "DSA", "DSANamespace", "indexer_top_k_thd_chunked", "sparse_attn_forward", "sparse_attn_fwd_indexer",
    "CompressorInputCompact",
    "build_attention_indices",
    "build_attention_indices_launch",
    "can_launch_cute_layout",
    "can_launch_thd_layout",
    "compressor_input_compact_bwd",
    "compressor_input_compact_fwd",
    "compressor_rank_row",
    "launch_build_attention_indices",
    "launch_compressor_input_compact_backward",
    "launch_compressor_input_compact_forward",
]
