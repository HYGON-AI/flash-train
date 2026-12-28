# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The DeepSeek Sparse Attention operators of the torch binding: compactify, csa_compressor_fwd,
csa_compressor_bwd, dense_attn_score, dense_attn_score_thd, dense_indexer_score, dense_indexer_score_thd,
sparse_indexer_predict, indexer_fwd, indexer_fwd_thd, indexer_topk, indexer_bwd_dense, indexer_bwd_dense_thd,
indexer_bwd_sparse, sparse_attn_fwd, sparse_attn_fwd_indexer, sparse_attn_target, sparse_attn_bwd,
thd_attention_indices, thd_compressor_compact_fwd, thd_compressor_compact_bwd and thd_compressor_rank_row.

A definition's ``make_args`` maps its shape tuple to the call's arguments. The tuple's meaning per family:

* indexer_fwd, dense_indexer_score, dense_attn_score: (Sq, H, D), the query tokens, heads and head dim; the
  presets below hold each triple's batch, key tokens and compression ratio (GLM-5.2 runs ratio 1).
* the ``_thd`` scores: (Tq, H, D), the packed total query tokens; the presets hold the segment lengths, whose
  key side is each length over the ratio, and a score row is max_seqlen_kv wide.
* the indexer backward, dense and packed: the score triples of the forwards they rewind.
* sparse_indexer_predict, sparse_attn_target, indexer_bwd_sparse: (Sq, D, K), the query tokens, head dim and
  top-k; the presets hold each triple's batch, heads and key tokens.
* indexer_topk: (rows, columns, top_k); compactify: (rows, columns, invalid_stride), every third entry -1.
* sparse_attn_fwd, sparse_attn_fwd_indexer, sparse_attn_bwd: (T, H, D), the query tokens, heads and head dim
  of a shared KV; the presets hold the KV length and the top-k, D 512 or 576 and V 512.
* csa_compressor_fwd, csa_compressor_bwd: (T, R, W), the tokens, the compression ratio and the input width
  coff * head_dim; the outputs are one row per complete block of ratio tokens.
* thd_compressor_compact_fwd, thd_compressor_compact_bwd: (rows, width, sequences), one rank's local tokens,
  the hidden width and the sequence count of the padded layout (2 * rows tokens in all, the local ones last).
* thd_compressor_rank_row: (rows, length, sequences), the tokens of a rank and the entries of the
  seq_to_rank_row map; thd_attention_indices: (rows, window, sequences).

The shapes are the DeepSeek-V4-Flash/Pro and GLM-5.2 configurations, the full head counts and the TP=8
local ones; the context-parallel layout triples are the THD presets.
"""

import math

import torch

from .registry import register

_SEED = 2026
_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}

# Model presets of the dense (Sq, H, D) triples: the batch, the key tokens and the compression ratio.
_DENSE_PARAMETERS = {
    (4096, 64, 128): {"batch": 1, "kv_tokens": 1024, "ratio": 4},
    (8192, 64, 128): {"batch": 1, "kv_tokens": 2048, "ratio": 4},
    (16384, 64, 128): {"batch": 1, "kv_tokens": 128, "ratio": 128},
    (4096, 8, 128): {"batch": 2, "kv_tokens": 1024, "ratio": 4},
    (4096, 32, 128): {"batch": 1, "kv_tokens": 4096, "ratio": 1},
    (8192, 4, 128): {"batch": 1, "kv_tokens": 8192, "ratio": 1},
}

# Model presets of the packed (Tq, H, D) triples: the segment lengths; a segment's key side is length // ratio.
_THD_PARAMETERS = {
    (8192, 64, 128): {"segments": [4096, 4096], "ratio": 4},
    (12288, 8, 128): {"segments": [4096, 8192], "ratio": 4},
    (32768, 64, 128): {"segments": [16384, 16384], "ratio": 128},
    (8192, 32, 128): {"segments": [4096, 4096], "ratio": 1},
    (12288, 4, 128): {"segments": [4096, 8192], "ratio": 1},
}

# The attention scores' dense presets: (Sq, H, D) with D 512 or 576.
_ATTN_PARAMETERS = {
    (4096, 64, 512): {"batch": 1, "kv_tokens": 1024, "ratio": 4},
    (4096, 128, 512): {"batch": 1, "kv_tokens": 1024, "ratio": 4},
    (8192, 8, 512): {"batch": 2, "kv_tokens": 2048, "ratio": 4},
    (8192, 16, 512): {"batch": 1, "kv_tokens": 2048, "ratio": 4},
    (16384, 64, 512): {"batch": 1, "kv_tokens": 128, "ratio": 128},
    (4096, 64, 576): {"batch": 1, "kv_tokens": 4096, "ratio": 1},
    (8192, 8, 576): {"batch": 1, "kv_tokens": 8192, "ratio": 1},
}

# The attention scores' packed presets: (Tq, H, D) with D 512 or 576.
_ATTN_THD_PARAMETERS = {
    (8192, 64, 512): {"segments": [4096, 4096], "ratio": 4},
    (12288, 16, 512): {"segments": [4096, 8192], "ratio": 4},
    (32768, 64, 512): {"segments": [16384, 16384], "ratio": 128},
    (8192, 64, 576): {"segments": [4096, 4096], "ratio": 1},
    (12288, 8, 576): {"segments": [4096, 8192], "ratio": 1},
}

# The selected-key variants: (Sq, D, K) with the batch, heads and key tokens of each triple.
_SPARSE_PARAMETERS = {
    (4096, 128, 512): {"batch": 1, "kv_tokens": 1024, "ratio": 4, "heads": 64, "top_k": 512},
    (4096, 128, 1024): {"batch": 1, "kv_tokens": 1024, "ratio": 4, "heads": 64, "top_k": 1024},
    (8192, 128, 512): {"batch": 1, "kv_tokens": 2048, "ratio": 4, "heads": 8, "top_k": 512},
    (16384, 128, 128): {"batch": 1, "kv_tokens": 128, "ratio": 128, "heads": 64, "top_k": 128},
    (4096, 128, 2048): {"batch": 1, "kv_tokens": 4096, "ratio": 1, "heads": 32, "top_k": 2048},
    (8192, 128, 2048): {"batch": 1, "kv_tokens": 8192, "ratio": 1, "heads": 4, "top_k": 2048},
}

# The sparse attention: (T, H, D) with the shared KV length, the top-k and, for the indexer's fusion, the
# candidates of each triple.
_SPARSE_ATTN_PARAMETERS = {
    (4096, 64, 512): {"kv_tokens": 5120, "top_k": 640, "indexer_topk": 512},
    (4096, 128, 512): {"kv_tokens": 5120, "top_k": 1152, "indexer_topk": 1024},
    (8192, 8, 512): {"kv_tokens": 10240, "top_k": 640, "indexer_topk": 512},
    (8192, 16, 512): {"kv_tokens": 10240, "top_k": 1152, "indexer_topk": 1024},
    (16384, 8, 512): {"kv_tokens": 16512, "top_k": 256},
    (4096, 64, 576): {"kv_tokens": 4096, "top_k": 2048, "indexer_topk": 2048},
    (8192, 8, 576): {"kv_tokens": 8192, "top_k": 2048, "indexer_topk": 2048},
    (4096, 8, 576): {"kv_tokens": 4096, "top_k": 2048, "indexer_topk": 2048},
}

# The CSA compressor: (T, R, W) with the grouping depth coff and the head dim of each triple.
_CSA_PARAMETERS = {
    (4096, 4, 256): {"coff": 2, "head_dim": 128},
    (4096, 4, 1024): {"coff": 2, "head_dim": 512},
    (4096, 128, 128): {"coff": 1, "head_dim": 128},
    (4096, 128, 512): {"coff": 1, "head_dim": 512},
    (8192, 4, 256): {"coff": 2, "head_dim": 128},
    (8192, 4, 1024): {"coff": 2, "head_dim": 512},
    (8192, 128, 128): {"coff": 1, "head_dim": 128},
    (8192, 128, 512): {"coff": 1, "head_dim": 512},
    (16384, 4, 256): {"coff": 2, "head_dim": 128},
    (16384, 4, 1024): {"coff": 2, "head_dim": 512},
    (16384, 128, 128): {"coff": 1, "head_dim": 128},
    (16384, 128, 512): {"coff": 1, "head_dim": 512},
}


def _generator():
    return torch.Generator(device="cuda").manual_seed(_SEED)


def _rand(shape, dtype, generator):
    return (torch.rand(shape, device="cuda", generator=generator) * 0.2 - 0.1).to(dtype)


def _check(shape, dimensions=3):
    if len(shape) != dimensions or min(shape) <= 0:
        raise ValueError(f"shape expects {dimensions} positive dimensions")


# ----------------------------------------------------------------------------- torch references
def _mask(rows, columns, device, ratio=1):
    return torch.arange(columns, device=device)[None, :] < (torch.arange(rows, device=device)[:, None] + 1) // ratio


def _dense_indexer(q, k, w, scale, ratio=1):
    packed = q.ndim == 3
    if packed:
        q, k, w = q[None], k[None], w[None]
    # einsum broadcasts singleton head axes; K can share one head across all Q heads.
    logits = torch.einsum("bqhd,bkhd->bqhk", q.float(), k.float()) * scale
    scores = (logits.relu() * w.float().unsqueeze(-1)).sum(2)
    scores = scores.masked_fill(~_mask(q.shape[1], k.shape[1], q.device, ratio)[None], -torch.inf)
    lse = torch.logsumexp(scores, -1)
    return (scores[0], lse[0]) if packed else (scores, lse)


def _dense_attn(q, k, lse, scale, ratio=1):
    packed = q.ndim == 3
    if packed:
        q, k, lse = q[None], k[None], lse[None]
    logits = torch.einsum("bqhd,bkhd->bqhk", q.float(), k.float()) * scale
    values = (logits - lse.float().unsqueeze(-1)).exp().sum(2)
    valid = _mask(q.shape[1], k.shape[1], q.device, ratio)[None]
    denom = values.masked_fill(~valid, 0).sum(-1)
    values = values.masked_fill(~valid, -torch.inf)
    return (values[0], denom[0]) if packed else (values, denom)


def _dense_indexer_backward(q, w, k, teacher, norm, logits, lse, sm_scale, ratio, normalizer):
    packed = q.ndim == 3
    if packed:
        q, w, k, teacher, norm, logits, lse = (t[None] for t in (q, w, k, teacher, norm, logits, lse))
    valid = _mask(q.shape[1], k.shape[1], q.device, ratio)[None]
    target = (teacher / (norm.unsqueeze(-1) + 1e-10)).clamp_min(math.exp(-100))
    log_p = logits - lse.unsqueeze(-1)
    direct = -(target * (log_p >= -100)).masked_fill(~valid, 0) / normalizer
    ds = (direct - log_p.exp() * direct.sum(-1, keepdim=True)).masked_fill(~valid, 0)
    raw = torch.einsum("bqhd,bkd->bqhk", q, k) * sm_scale
    dw = (raw.relu() * ds.unsqueeze(2)).sum(-1)
    dg = ds.unsqueeze(2) * w.unsqueeze(-1) * (raw > 0) * sm_scale
    dq = torch.einsum("bqhk,bkd->bqhd", dg, k)
    dk = torch.einsum("bqhk,bqhd->bkd", dg, q)
    outputs = (ds, dq, dw, dk)
    return tuple(t[0] for t in outputs) if packed else outputs


def _gathered(q, k, indices, scale):
    # Index a 2-D matrix per batch: this HCU torch build mis-shapes a multidimensional fancy index against a
    # batched 3-D matrix.
    keys = torch.stack([k[b].float()[indices[b].long()] for b in range(q.shape[0])])
    logits = torch.einsum("bqhd,bqkd->bqhk", q.float(), keys) * scale
    return keys, logits


def _sparse_predict(q, k, w, indices, scale):
    _, logits = _gathered(q, k, indices, scale)
    return (logits.relu() * w.float().unsqueeze(-1)).sum(2).softmax(-1)


def _sparse_target(q, k, lse, indices, scale):
    targets = []
    for begin in range(0, q.shape[1], 1024):
        _, logits = _gathered(q[:, begin : begin + 1024], k, indices[:, begin : begin + 1024], scale)
        target = (logits - lse[:, begin : begin + 1024].float().unsqueeze(-1)).exp().sum(2)
        targets.append(target / target.sum(-1, keepdim=True))
    return torch.cat(targets, dim=1)


def _sparse_attention(q, kv, sink, indices, scale):
    # Bound the temporary gather and its backward gradient on 64 GiB devices.
    outputs, normalizers, scores = [], [], []
    for begin in range(0, q.shape[0], 1024):
        queries = q[begin : begin + 1024].float()
        keys = kv.float()[indices[begin : begin + 1024].long()]
        logits = torch.einsum("thd,tkd->thk", queries, keys) * scale
        lse = torch.logsumexp(logits, -1)
        weights = torch.cat((logits, sink.float()[None, :, None].expand(queries.shape[0], -1, -1)), -1).softmax(-1)[
            ..., :-1
        ]
        outputs.append(torch.einsum("thk,tkd->thd", weights, keys[..., :512]))
        normalizers.append(lse)
        scores.append(logits)
    return torch.cat(outputs), torch.cat(normalizers), torch.cat(scores)


def _compressor(kv, score, ape, ratio, head_dim, coff):
    groups = kv.shape[0] // ratio
    keys = kv[: groups * ratio].float().reshape(groups, ratio, -1)
    logits = score[: groups * ratio].float().reshape(groups, ratio, -1) + ape.float()[None]
    if coff == 2:
        d = head_dim
        previous_keys = torch.cat((torch.zeros_like(keys[:1, :, :d]), keys[:-1, :, :d]), 0)
        previous_logits = torch.cat((torch.full_like(logits[:1, :, :d], -torch.inf), logits[:-1, :, :d]), 0)
        keys = torch.cat((previous_keys, keys[:, :, d:]), 1)
        logits = torch.cat((previous_logits, logits[:, :, d:]), 1)
    return (keys * logits.softmax(1)).sum(1)


# ----------------------------------------------------------------------------- compactify
def _compactify_args(shape, dtype):
    _check(shape)
    rows, columns, invalid_stride = shape
    indices = torch.arange(columns, device="cuda", dtype=torch.int32).expand(rows, columns).contiguous()
    indices[:, ::invalid_stride] = -1
    return (indices,)


def _compactify_baseline(indices):
    positions = torch.arange(indices.shape[1], device=indices.device).expand_as(indices)
    order = positions.masked_fill(indices < 0, indices.shape[1]).argsort(dim=-1, stable=True)
    output = indices.gather(-1, order)
    length = (indices >= 0).sum(-1).to(torch.int32)
    return output, length


def _ftrain_compactify(indices):
    from flash_train.flash_train_torch import dsa

    return dsa.compactify(indices=indices)


register(
    {
        "name": "compactify",
        "precisions": ["int32"],
        "dtypes": {"int32": torch.int32},
        "make_args": _compactify_args,
        "baseline": {"name": "PyTorch composition", "call": _compactify_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.compactify", "call": _ftrain_compactify},
        "suites": {
            "standard": [
                (4096, 640, 3),
                (4096, 1152, 3),
                (8192, 640, 3),
                (8192, 1152, 3),
                (16384, 256, 3),
                (4096, 2048, 3),
                (8192, 2048, 3),
            ]
        },
    }
)


# ----------------------------------------------------------------------------- csa_compressor
def _csa_args(shape, dtype):
    _check(shape)
    tokens, ratio, width = shape
    config = _CSA_PARAMETERS.get(tuple(shape), {})
    coff = config.get("coff", 1)
    head_dim = config.get("head_dim", width)
    generator = _generator()
    kv = _rand((tokens, width), torch.bfloat16, generator)
    score = _rand((tokens, width), torch.bfloat16, generator)
    ape = _rand((ratio, width), torch.float32, generator)
    cu_seqlens = torch.tensor([0, tokens], device="cuda", dtype=torch.int32)
    cu_seqlens_comp = torch.tensor([0, tokens // ratio], device="cuda", dtype=torch.int32)
    return (kv, score, ape, cu_seqlens, cu_seqlens_comp, ratio, head_dim, coff, tokens // ratio)


def _csa_fwd_baseline(args):
    kv, score, ape, _, _, ratio, head_dim, coff, _ = args
    return _compressor(kv, score, ape, ratio, head_dim, coff).to(kv.dtype)


def _ftrain_csa_fwd(args):
    from flash_train.flash_train_torch import dsa

    kv, score, ape, cu_seqlens, cu_seqlens_comp, ratio, head_dim, coff, total_comp = args
    return dsa.csa_compressor_fwd(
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


register(
    {
        "name": "csa_compressor_fwd",
        "precisions": ["bf16"],
        "dtypes": {"bf16": torch.bfloat16},
        "make_args": _csa_args,
        "baseline": {"name": "PyTorch composition", "call": _csa_fwd_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.csa_compressor_fwd", "call": _ftrain_csa_fwd},
        "suites": {
            "standard": [
                (4096, 4, 256),
                (4096, 4, 1024),
                (4096, 128, 128),
                (4096, 128, 512),
                (8192, 4, 256),
                (8192, 4, 1024),
                (8192, 128, 128),
                (8192, 128, 512),
                (16384, 4, 256),
                (16384, 4, 1024),
                (16384, 128, 128),
                (16384, 128, 512),
            ]
        },
    }
)


def _csa_bwd_args(shape, dtype):
    kv, score, ape, cu_seqlens, cu_seqlens_comp, ratio, head_dim, coff, total_comp = _csa_args(shape, dtype)
    generator = _generator()
    grad_compressed = _rand((total_comp, head_dim), torch.bfloat16, generator)
    leaves = tuple(t.detach().float().requires_grad_() for t in (kv, score, ape))
    output = _compressor(*leaves, ratio, head_dim, coff)
    return (kv, score, ape, cu_seqlens, cu_seqlens_comp, grad_compressed, ratio, head_dim, coff, leaves, output)


def _csa_bwd_baseline(args):
    kv, score, _, _, _, grad_compressed, _, _, _, leaves, output = args
    grads = torch.autograd.grad(output, leaves, grad_compressed.float(), retain_graph=True)
    return grads[0].to(kv.dtype), grads[1].to(score.dtype), grads[2].to(torch.float32)


def _ftrain_csa_bwd(args):
    from flash_train.flash_train_torch import dsa

    kv, score, ape, cu_seqlens, cu_seqlens_comp, grad_compressed, ratio, head_dim, coff, _, _ = args
    return dsa.csa_compressor_bwd(
        kv=kv,
        score=score,
        ape=ape,
        cu_seqlens=cu_seqlens,
        cu_seqlens_comp=cu_seqlens_comp,
        grad_compressed=grad_compressed,
        ratio=ratio,
        head_dim=head_dim,
        coff=coff,
    )


register(
    {
        "name": "csa_compressor_bwd",
        "precisions": ["bf16"],
        "dtypes": {"bf16": torch.bfloat16},
        "make_args": _csa_bwd_args,
        "baseline": {"name": "PyTorch backward (forward excluded)", "call": _csa_bwd_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.csa_compressor_bwd", "call": _ftrain_csa_bwd},
        "suites": {
            "standard": [
                (4096, 4, 256),
                (4096, 4, 1024),
                (4096, 128, 128),
                (4096, 128, 512),
                (8192, 4, 256),
                (8192, 4, 1024),
                (8192, 128, 128),
                (8192, 128, 512),
                (16384, 4, 256),
                (16384, 4, 1024),
                (16384, 128, 128),
                (16384, 128, 512),
            ]
        },
    }
)


# ----------------------------------------------------------------------------- dense indexer scores
def _dense_layout(shape, parameters):
    tokens, heads, head_dim = shape
    batch = parameters.get("batch", 1)
    kv_tokens = parameters.get("kv_tokens", tokens)
    return batch, tokens, heads, head_dim, kv_tokens, parameters.get("ratio", 1)


def _indexer_fwd_args(shape, dtype):
    _check(shape)
    batch, tokens, heads, head_dim, kv_tokens, ratio = _dense_layout(shape, _DENSE_PARAMETERS.get(tuple(shape), {}))
    generator = _generator()
    q = _rand((batch, tokens, heads, head_dim), dtype, generator)
    k = _rand((batch, kv_tokens, 1, head_dim), dtype, generator)
    w = _rand((batch, tokens, heads), dtype, generator)
    return (q, k, w, ratio, 0.25)


def _indexer_fwd_baseline(args):
    q, k, w, ratio, sm_scale = args
    return _dense_indexer(q, k, w, sm_scale, ratio)[0]


def _ftrain_indexer_fwd(args):
    from flash_train.flash_train_torch import dsa

    q, k, w, ratio, sm_scale = args
    return dsa.indexer_fwd(q=q, k=k, w=w, ratio=ratio, sm_scale=sm_scale)


register(
    {
        "name": "indexer_fwd",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _indexer_fwd_args,
        "baseline": {"name": "PyTorch composition", "call": _indexer_fwd_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.indexer_fwd", "call": _ftrain_indexer_fwd},
        "suites": {
            "standard": [
                (4096, 64, 128),
                (8192, 64, 128),
                (16384, 64, 128),
                (4096, 8, 128),
                (4096, 32, 128),
                (8192, 4, 128),
            ]
        },
    }
)


def _dense_indexer_score_args(shape, dtype):
    return _indexer_fwd_args(shape, dtype)


def _dense_indexer_score_baseline(args):
    q, k, w, ratio, sm_scale = args
    return _dense_indexer(q, k, w, sm_scale, ratio)


def _ftrain_dense_indexer_score(args):
    from flash_train.flash_train_torch import dsa

    q, k, w, ratio, sm_scale = args
    return dsa.dense_indexer_score(q=q, k=k, w=w, ratio=ratio, sm_scale=sm_scale)


register(
    {
        "name": "dense_indexer_score",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _dense_indexer_score_args,
        "baseline": {"name": "PyTorch composition", "call": _dense_indexer_score_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.dense_indexer_score", "call": _ftrain_dense_indexer_score},
        "suites": {
            "standard": [
                (4096, 64, 128),
                (8192, 64, 128),
                (16384, 64, 128),
                (4096, 8, 128),
                (4096, 32, 128),
                (8192, 4, 128),
            ]
        },
    }
)


def _thd_layout(shape, parameters):
    tokens, heads, head_dim = shape
    segments = parameters.get("segments", [tokens])
    ratio = parameters.get("ratio", 1)
    cu_q = [0]
    cu_k = [0]
    for length in segments:
        cu_q.append(cu_q[-1] + length)
        cu_k.append(cu_k[-1] + length // ratio)
    max_k = max(length // ratio for length in segments)
    return tokens, heads, head_dim, segments, ratio, cu_q, cu_k, max_k


def _indexer_fwd_thd_args(shape, dtype):
    _check(shape)
    tokens, heads, head_dim, segments, ratio, cu_q, cu_k, max_k = _thd_layout(
        shape, _THD_PARAMETERS.get(tuple(shape), {})
    )
    generator = _generator()
    q = _rand((tokens, heads, head_dim), dtype, generator)
    k = _rand((cu_k[-1], 1, head_dim), dtype, generator)
    w = _rand((tokens, heads), dtype, generator)
    cu_seqlens_q = torch.tensor(cu_q, device="cuda", dtype=torch.int32)
    cu_seqlens_kv = torch.tensor(cu_k, device="cuda", dtype=torch.int32)
    q_causal_offsets = torch.zeros((len(segments),), device="cuda", dtype=torch.int32)
    return (q, k, w, cu_seqlens_q, cu_seqlens_kv, q_causal_offsets, ratio, 0.25, max_k, segments)


def _indexer_fwd_thd_baseline(args):
    q, k, w, _, _, _, ratio, sm_scale, max_k, segments = args
    out = torch.full((q.shape[0], max_k), -torch.inf, device=q.device)
    qs = ks = 0
    for length in segments:
        nk = length // ratio
        out[qs : qs + length, :nk] = _dense_indexer(
            q[qs : qs + length], k[ks : ks + nk], w[qs : qs + length], sm_scale, ratio
        )[0]
        qs += length
        ks += nk
    return out


def _ftrain_indexer_fwd_thd(args):
    from flash_train.flash_train_torch import dsa

    q, k, w, cu_seqlens_q, cu_seqlens_kv, offsets, ratio, sm_scale, max_k, _ = args
    return dsa.indexer_fwd_thd(
        q=q,
        k=k,
        w=w,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        ratio=ratio,
        sm_scale=sm_scale,
        max_seqlen_kv=max_k,
        q_causal_offsets=offsets,
    )


register(
    {
        "name": "indexer_fwd_thd",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _indexer_fwd_thd_args,
        "baseline": {"name": "PyTorch composition", "call": _indexer_fwd_thd_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.indexer_fwd_thd", "call": _ftrain_indexer_fwd_thd},
        "suites": {
            "standard": [
                (8192, 64, 128),
                (12288, 8, 128),
                (32768, 64, 128),
                (8192, 32, 128),
                (12288, 4, 128),
            ]
        },
    }
)


def _dense_indexer_score_thd_args(shape, dtype):
    return _indexer_fwd_thd_args(shape, dtype)


def _dense_indexer_score_thd_baseline(args):
    q, k, w, _, _, _, ratio, sm_scale, max_k, segments = args
    out = torch.full((q.shape[0], max_k), -torch.inf, device=q.device)
    denom = torch.empty(q.shape[0], device=q.device)
    qs = ks = 0
    for length in segments:
        nk = length // ratio
        score, row_denom = _dense_indexer(q[qs : qs + length], k[ks : ks + nk], w[qs : qs + length], sm_scale, ratio)
        out[qs : qs + length, :nk], denom[qs : qs + length] = score, row_denom
        qs += length
        ks += nk
    return out, denom


def _ftrain_dense_indexer_score_thd(args):
    from flash_train.flash_train_torch import dsa

    q, k, w, cu_seqlens_q, cu_seqlens_kv, offsets, ratio, sm_scale, max_k, _ = args
    return dsa.dense_indexer_score_thd(
        q=q,
        k=k,
        w=w,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        ratio=ratio,
        sm_scale=sm_scale,
        max_seqlen_kv=max_k,
        q_causal_offsets=offsets,
    )


register(
    {
        "name": "dense_indexer_score_thd",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _dense_indexer_score_thd_args,
        "baseline": {"name": "PyTorch composition", "call": _dense_indexer_score_thd_baseline},
        "ftrain": {
            "name": "flash_train.flash_train_torch.dense_indexer_score_thd",
            "call": _ftrain_dense_indexer_score_thd,
        },
        "suites": {
            "standard": [
                (8192, 64, 128),
                (12288, 8, 128),
                (32768, 64, 128),
                (8192, 32, 128),
                (12288, 4, 128),
            ]
        },
    }
)


# ----------------------------------------------------------------------------- dense attention scores
def _dense_attn_args(shape, dtype):
    _check(shape)
    batch, tokens, heads, head_dim, kv_tokens, ratio = _dense_layout(shape, _ATTN_PARAMETERS.get(tuple(shape), {}))
    generator = _generator()
    q = _rand((batch, tokens, heads, head_dim), dtype, generator)
    k = _rand((batch, kv_tokens, 1, head_dim), dtype, generator)
    lse = _rand((batch, tokens, heads), torch.float32, generator)
    return (q, k, lse, ratio, 0.125)


def _dense_attn_baseline(args):
    q, k, lse, ratio, softmax_scale = args
    return _dense_attn(q, k, lse, softmax_scale, ratio)


def _ftrain_dense_attn(args):
    from flash_train.flash_train_torch import dsa

    q, k, lse, ratio, softmax_scale = args
    return dsa.dense_attn_score(q=q, k=k, lse=lse, ratio=ratio, softmax_scale=softmax_scale)


register(
    {
        "name": "dense_attn_score",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _dense_attn_args,
        "baseline": {"name": "PyTorch composition", "call": _dense_attn_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.dense_attn_score", "call": _ftrain_dense_attn},
        "suites": {
            "standard": [
                (4096, 64, 512),
                (4096, 128, 512),
                (8192, 8, 512),
                (8192, 16, 512),
                (16384, 64, 512),
                (4096, 64, 576),
                (8192, 8, 576),
            ]
        },
    }
)


def _dense_attn_thd_args(shape, dtype):
    _check(shape)
    tokens, heads, head_dim, segments, ratio, cu_q, cu_k, max_k = _thd_layout(
        shape, _ATTN_THD_PARAMETERS.get(tuple(shape), {})
    )
    generator = _generator()
    q = _rand((tokens, heads, head_dim), dtype, generator)
    k = _rand((cu_k[-1], 1, head_dim), dtype, generator)
    lse = _rand((tokens, heads), torch.float32, generator)
    cu_seqlens_q = torch.tensor(cu_q, device="cuda", dtype=torch.int32)
    cu_seqlens_kv = torch.tensor(cu_k, device="cuda", dtype=torch.int32)
    q_causal_offsets = torch.zeros((len(segments),), device="cuda", dtype=torch.int32)
    return (q, k, lse, cu_seqlens_q, cu_seqlens_kv, q_causal_offsets, ratio, 0.125, max_k, segments)


def _dense_attn_thd_baseline(args):
    q, k, lse, _, _, _, ratio, softmax_scale, max_k, segments = args
    out = torch.full((q.shape[0], max_k), -torch.inf, device=q.device)
    denom = torch.empty(q.shape[0], device=q.device)
    qs = ks = 0
    for length in segments:
        nk = length // ratio
        values, row_denom = _dense_attn(
            q[qs : qs + length], k[ks : ks + nk], lse[qs : qs + length], softmax_scale, ratio
        )
        out[qs : qs + length, :nk], denom[qs : qs + length] = values, row_denom
        qs += length
        ks += nk
    return out, denom


def _ftrain_dense_attn_thd(args):
    from flash_train.flash_train_torch import dsa

    q, k, lse, cu_seqlens_q, cu_seqlens_kv, offsets, ratio, softmax_scale, max_k, _ = args
    return dsa.dense_attn_score_thd(
        q=q,
        k=k,
        lse=lse,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        ratio=ratio,
        softmax_scale=softmax_scale,
        max_seqlen_kv=max_k,
        q_causal_offsets=offsets,
    )


register(
    {
        "name": "dense_attn_score_thd",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _dense_attn_thd_args,
        "baseline": {"name": "PyTorch composition", "call": _dense_attn_thd_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.dense_attn_score_thd", "call": _ftrain_dense_attn_thd},
        "suites": {
            "standard": [
                (8192, 64, 512),
                (12288, 16, 512),
                (32768, 64, 512),
                (8192, 64, 576),
                (12288, 8, 576),
            ]
        },
    }
)


# ----------------------------------------------------------------------------- the selected keys
def _sparse_layout(shape, parameters):
    tokens, head_dim, top_k = shape
    heads = parameters.get("heads", 64)
    batch = parameters.get("batch", 1)
    kv_tokens = parameters.get("kv_tokens", max(tokens // 4, 1))
    top_k = parameters.get("top_k", top_k)
    return batch, tokens, heads, head_dim, kv_tokens, top_k


def _selected(shape, kv_tokens, top_k):
    return (torch.arange(top_k, device="cuda", dtype=torch.int32) % kv_tokens).expand(shape).contiguous()


def _sparse_predict_args(shape, dtype):
    _check(shape)
    batch, tokens, heads, head_dim, kv_tokens, top_k = _sparse_layout(shape, _SPARSE_PARAMETERS.get(tuple(shape), {}))
    generator = _generator()
    q = _rand((batch, tokens, heads, head_dim), dtype, generator)
    k = _rand((batch, kv_tokens, head_dim), dtype, generator)
    w = _rand((batch, tokens, heads), dtype, generator)
    topk_idxs = _selected((batch, tokens, top_k), kv_tokens, top_k)
    return (q, k, w, topk_idxs, 0.25, False)


def _sparse_predict_baseline(args):
    q, k, w, topk_idxs, softmax_scale, _ = args
    return _sparse_predict(q, k, w, topk_idxs, softmax_scale)


def _ftrain_sparse_predict(args):
    from flash_train.flash_train_torch import dsa

    q, k, w, topk_idxs, softmax_scale, topk_indices_global = args
    return dsa.sparse_indexer_predict(
        q=q,
        k=k,
        w=w,
        topk_idxs=topk_idxs,
        softmax_scale=softmax_scale,
        topk_indices_global=topk_indices_global,
    )


register(
    {
        "name": "sparse_indexer_predict",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _sparse_predict_args,
        "baseline": {"name": "PyTorch composition", "call": _sparse_predict_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.sparse_indexer_predict", "call": _ftrain_sparse_predict},
        "suites": {
            "standard": [
                (4096, 128, 512),
                (4096, 128, 1024),
                (8192, 128, 512),
                (16384, 128, 128),
                (4096, 128, 2048),
                (8192, 128, 2048),
            ]
        },
    }
)


def _sparse_target_args(shape, dtype):
    _check(shape)
    batch, tokens, heads, head_dim, kv_tokens, top_k = _sparse_layout(shape, _SPARSE_PARAMETERS.get(tuple(shape), {}))
    generator = _generator()
    q = _rand((batch, tokens, heads, head_dim), dtype, generator)
    k = _rand((batch, kv_tokens, head_dim), dtype, generator)
    lse = _rand((batch, tokens, heads), torch.float32, generator)
    topk_idxs = _selected((batch, tokens, top_k), kv_tokens, top_k)
    return (q, k, lse, topk_idxs, 0.125, False)


def _sparse_target_baseline(args):
    q, k, lse, topk_idxs, softmax_scale, _ = args
    return _sparse_target(q, k, lse, topk_idxs, softmax_scale)


def _ftrain_sparse_target(args):
    from flash_train.flash_train_torch import dsa

    q, k, lse, topk_idxs, softmax_scale, topk_indices_global = args
    return dsa.sparse_attn_target(
        q=q,
        k=k,
        lse=lse,
        topk_idxs=topk_idxs,
        softmax_scale=softmax_scale,
        topk_indices_global=topk_indices_global,
    )


register(
    {
        "name": "sparse_attn_target",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _sparse_target_args,
        "baseline": {"name": "PyTorch composition", "call": _sparse_target_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.sparse_attn_target", "call": _ftrain_sparse_target},
        "suites": {
            "standard": [
                (4096, 512, 512),
                (4096, 512, 1024),
                (8192, 512, 512),
                (16384, 512, 128),
                (4096, 576, 2048),
                (8192, 576, 2048),
            ]
        },
    }
)


# ----------------------------------------------------------------------------- indexer_topk, compactify redo
def _topk_args(shape, dtype):
    _check(shape)
    rows, columns, top_k = shape
    generator = _generator()
    input_values = _rand((rows, columns), dtype, generator)
    seq_lens = torch.full((rows,), columns, device="cuda", dtype=torch.int32)
    return (input_values, seq_lens, top_k, 1, True)


def _topk_baseline(args):
    input_values, _, top_k, _, order_values = args
    selected, indices = input_values.topk(top_k, sorted=True)
    return indices.to(torch.int32), selected if order_values else None


def _ftrain_topk(args):
    from flash_train.flash_train_torch import dsa

    input_values, seq_lens, top_k, next_n, order_values = args
    return dsa.indexer_topk(
        input_values=input_values, seq_lens=seq_lens, top_k=top_k, next_n=next_n, order_values=order_values
    )


register(
    {
        "name": "indexer_topk",
        "precisions": ["fp32"],
        "dtypes": {"fp32": torch.float32},
        "make_args": _topk_args,
        "baseline": {"name": "PyTorch composition", "call": _topk_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.indexer_topk", "call": _ftrain_topk},
        "suites": {
            "standard": [
                (4096, 1024, 512),
                (4096, 1024, 1024),
                (8192, 2048, 512),
                (8192, 2048, 1024),
                (16384, 128, 128),
                (4096, 4096, 2048),
                (8192, 8192, 2048),
            ]
        },
    }
)


# ----------------------------------------------------------------------------- the indexer's backward
def _indexer_bwd_dense_args(shape, dtype):
    _check(shape)
    batch, tokens, heads, head_dim, kv_tokens, ratio = _dense_layout(shape, _DENSE_PARAMETERS.get(tuple(shape), {}))
    generator = _generator()
    index_q = _rand((batch, tokens, heads, head_dim), dtype, generator)
    weights = _rand((batch, tokens, heads), dtype, generator)
    index_k = _rand((batch, kv_tokens, head_dim), dtype, generator)
    index_score, index_lse = _dense_indexer(index_q, index_k.unsqueeze(-2), weights, 0.25, ratio)
    attn_score = _rand((batch, tokens, kv_tokens), torch.float32, generator)
    valid = _mask(tokens, kv_tokens, index_q.device, ratio)
    attn_score = attn_score.abs().masked_fill(~valid, 0)
    attn_l1norm = attn_score.sum(-1)
    grad_loss = torch.ones((), device="cuda", dtype=torch.float32)
    return (
        index_q,
        weights,
        index_k,
        attn_score,
        attn_l1norm,
        index_score,
        index_lse,
        index_score.clone(),
        grad_loss,
        0.25,
        1.0,
        ratio,
    )


def _indexer_bwd_dense_baseline(args):
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, initial, _, sm_scale, _, ratio = args
    # The kernel overwrites this input; the restore counts in both timings.
    index_score.copy_(initial)
    ds, dq, dw, dk = _dense_indexer_backward(
        index_q,
        weights,
        index_k,
        attn_score,
        attn_l1norm,
        index_score,
        index_lse,
        sm_scale,
        ratio,
        index_q.shape[0] * index_q.shape[1],
    )
    return ds, dq.to(index_q.dtype), dw.to(weights.dtype), dk.to(index_k.dtype)


def _ftrain_indexer_bwd_dense(args):
    from flash_train.flash_train_torch import dsa

    (
        index_q,
        weights,
        index_k,
        attn_score,
        attn_l1norm,
        index_score,
        index_lse,
        initial,
        grad_loss,
        sm_scale,
        loss_coeff,
        ratio,
    ) = args
    # The backward kernel overwrites this input; restore it locally.
    index_score.copy_(initial)
    return dsa.indexer_bwd_dense(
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


register(
    {
        "name": "indexer_bwd_dense",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _indexer_bwd_dense_args,
        "baseline": {"name": "PyTorch backward (mean over B*Sq)", "call": _indexer_bwd_dense_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.indexer_bwd_dense", "call": _ftrain_indexer_bwd_dense},
        "suites": {
            "standard": [
                (4096, 64, 128),
                (8192, 64, 128),
                (16384, 64, 128),
                (4096, 8, 128),
                (4096, 32, 128),
                (8192, 4, 128),
            ]
        },
    }
)


def _indexer_bwd_dense_thd_args(shape, dtype):
    _check(shape)
    tokens, heads, head_dim, segments, ratio, cu_q, cu_k, max_k = _thd_layout(
        shape, _THD_PARAMETERS.get(tuple(shape), {})
    )
    generator = _generator()
    index_q = _rand((tokens, heads, head_dim), dtype, generator)
    weights = _rand((tokens, heads), dtype, generator)
    index_k = _rand((cu_k[-1], head_dim), dtype, generator)
    attn_score = _rand((tokens, max_k), torch.float32, generator)
    cu_seqlens_q = torch.tensor(cu_q, device="cuda", dtype=torch.int32)
    cu_seqlens_k = torch.tensor(cu_k, device="cuda", dtype=torch.int32)
    q_causal_offsets = torch.zeros((len(segments),), device="cuda", dtype=torch.int32)
    scores = torch.full((tokens, max_k), -torch.inf, device="cuda")
    lse = torch.empty(tokens, device="cuda")
    qs = ks = 0
    for length in segments:
        nk = length // ratio
        score, row_lse = _dense_indexer(
            index_q[qs : qs + length], index_k[ks : ks + nk, None], weights[qs : qs + length], 0.25, ratio
        )
        scores[qs : qs + length, :nk], lse[qs : qs + length] = score, row_lse
        valid = _mask(length, nk, scores.device, ratio)
        attn_score[qs : qs + length, :nk] = attn_score[qs : qs + length, :nk].abs().masked_fill(~valid, 0)
        attn_score[qs : qs + length, nk:] = 0
        qs += length
        ks += nk
    grad_loss = torch.ones((), device="cuda", dtype=torch.float32)
    return (
        index_q,
        weights,
        index_k,
        attn_score,
        attn_score.sum(-1),
        scores,
        lse,
        scores.clone(),
        grad_loss,
        cu_seqlens_q,
        cu_seqlens_k,
        q_causal_offsets,
        0.25,
        1.0,
        ratio,
        segments,
    )


def _indexer_bwd_dense_thd_baseline(args):
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, initial = args[:8]
    _, cu_seqlens_q, cu_seqlens_k, offsets, sm_scale, loss_coeff, ratio, segments = args[8:]
    # The kernel overwrites this input; the restore counts in both timings.
    index_score.copy_(initial)
    score = torch.zeros_like(index_score)
    dq = torch.zeros_like(index_q)
    dw = torch.zeros_like(weights)
    dk = torch.zeros_like(index_k)
    qs = ks = 0
    for length in segments:
        nk = length // ratio
        ds, part_q, part_w, part_k = _dense_indexer_backward(
            index_q[qs : qs + length],
            weights[qs : qs + length],
            index_k[ks : ks + nk],
            attn_score[qs : qs + length, :nk],
            attn_l1norm[qs : qs + length],
            index_score[qs : qs + length, :nk],
            index_lse[qs : qs + length],
            sm_scale,
            ratio,
            index_q.shape[0],
        )
        score[qs : qs + length, :nk], dq[qs : qs + length] = ds, part_q
        dw[qs : qs + length], dk[ks : ks + nk] = part_w, part_k
        qs += length
        ks += nk
    return (
        score,
        dq.to(index_q.dtype),
        dw.to(weights.dtype),
        dk.to(index_k.dtype),
    )


def _ftrain_indexer_bwd_dense_thd(args):
    from flash_train.flash_train_torch import dsa

    (
        index_q,
        weights,
        index_k,
        attn_score,
        attn_l1norm,
        index_score,
        index_lse,
        initial,
        grad_loss,
        cu_seqlens_q,
        cu_seqlens_k,
        offsets,
        sm_scale,
        loss_coeff,
        ratio,
        _,
    ) = args
    # The backward kernel overwrites this input; restore it locally.
    index_score.copy_(initial)
    return dsa.indexer_bwd_dense_thd(
        index_q=index_q,
        weights=weights,
        index_k=index_k,
        attn_score=attn_score,
        attn_l1norm=attn_l1norm,
        index_score=index_score,
        index_lse=index_lse,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        sm_scale=sm_scale,
        loss_coeff=loss_coeff,
        grad_loss=grad_loss,
        ratio=ratio,
        q_causal_offsets=offsets,
    )


register(
    {
        "name": "indexer_bwd_dense_thd",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _indexer_bwd_dense_thd_args,
        "baseline": {"name": "PyTorch composition", "call": _indexer_bwd_dense_thd_baseline},
        "ftrain": {
            "name": "flash_train.flash_train_torch.indexer_bwd_dense_thd",
            "call": _ftrain_indexer_bwd_dense_thd,
        },
        "suites": {
            "standard": [
                (8192, 64, 128),
                (12288, 8, 128),
                (32768, 64, 128),
                (8192, 32, 128),
                (12288, 4, 128),
            ]
        },
    }
)


def _indexer_bwd_sparse_args(shape, dtype):
    _check(shape)
    batch, tokens, heads, head_dim, kv_tokens, top_k = _sparse_layout(shape, _SPARSE_PARAMETERS.get(tuple(shape), {}))
    generator = _generator()
    index_q = _rand((batch, tokens, heads, head_dim), dtype, generator)
    weights = _rand((batch, tokens, heads), dtype, generator)
    index_k = _rand((batch, kv_tokens, head_dim), dtype, generator)
    attn_score = _rand((batch, tokens, top_k), torch.float32, generator).abs()
    topk_idxs = _selected((batch, tokens, top_k), kv_tokens, top_k)
    index_score = _sparse_predict(index_q, index_k, weights, topk_idxs, 0.25)
    grad_loss = torch.ones((), device="cuda", dtype=torch.float32)
    return (
        index_q,
        weights,
        index_k,
        attn_score,
        index_score,
        topk_idxs,
        attn_score.clone(),
        grad_loss,
        0.25,
        1.0,
        False,
    )


def _indexer_bwd_sparse_baseline(args):
    index_q, weights, index_k, attn_score, index_score, topk_idxs, initial, _, sm_scale, _, _ = args
    # The kernel overwrites this input; the restore counts in both timings.
    attn_score.copy_(initial)
    q, w, k = index_q.float(), weights.float(), index_k.float()
    keys, raw = _gathered(q, k, topk_idxs, sm_scale)
    target, probability = attn_score.float(), index_score.float()
    direct = -target.clamp_min(math.exp(-100)) * (probability >= math.exp(-100)) / (q.shape[0] * q.shape[1])
    ds = direct - probability * direct.sum(-1, keepdim=True)
    dw = (raw.relu() * ds.unsqueeze(2)).sum(-1)
    dg = ds.unsqueeze(2) * w.unsqueeze(-1) * (raw > 0) * sm_scale
    dq = torch.einsum("bqhk,bqkd->bqhd", dg, keys)
    contribution = torch.einsum("bqhk,bqhd->bqkd", dg, q)
    dk = torch.zeros_like(k)
    for b in range(q.shape[0]):
        dk[b].index_add_(0, topk_idxs[b].flatten().long(), contribution[b].flatten(0, 1))
    return ds, dq.to(index_q.dtype), dw.to(weights.dtype), dk.to(index_k.dtype)


def _ftrain_indexer_bwd_sparse(args):
    from flash_train.flash_train_torch import dsa

    index_q, weights, index_k, attn_score, index_score, topk_idxs, initial, grad_loss, sm_scale, loss_coeff, global_ = (
        args
    )
    # The backward kernel overwrites this input; restore it locally.
    attn_score.copy_(initial)
    return dsa.indexer_bwd_sparse(
        index_q=index_q,
        weights=weights,
        index_k=index_k,
        attn_score=attn_score,
        index_score=index_score,
        topk_idxs=topk_idxs,
        sm_scale=sm_scale,
        loss_coeff=loss_coeff,
        grad_loss=grad_loss,
        topk_indices_global=global_,
    )


register(
    {
        "name": "indexer_bwd_sparse",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _indexer_bwd_sparse_args,
        "baseline": {"name": "PyTorch backward (mean over B*Sq)", "call": _indexer_bwd_sparse_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.indexer_bwd_sparse", "call": _ftrain_indexer_bwd_sparse},
        "suites": {
            "standard": [
                (4096, 128, 512),
                (4096, 128, 1024),
                (8192, 128, 512),
                (16384, 128, 128),
                (4096, 128, 2048),
                (8192, 128, 2048),
            ]
        },
    }
)


# ----------------------------------------------------------------------------- the sparse attention
def _sparse_attn_layout(shape, parameters):
    tokens, heads, head_dim = shape
    kv_tokens = parameters.get("kv_tokens", tokens)
    top_k = parameters.get("top_k", 128)
    return tokens, heads, head_dim, kv_tokens, top_k


def _sparse_attn_fwd_args(shape, dtype):
    _check(shape)
    tokens, heads, head_dim, kv_tokens, top_k = _sparse_attn_layout(
        shape, _SPARSE_ATTN_PARAMETERS.get(tuple(shape), {})
    )
    generator = _generator()
    q = _rand((tokens, heads, head_dim), dtype, generator)
    kv = _rand((kv_tokens, head_dim), dtype, generator)
    sink = _rand((heads,), torch.float32, generator)
    topk_idxs = _selected((tokens, top_k), kv_tokens, top_k)
    topk_length = torch.full((tokens,), top_k, device="cuda", dtype=torch.int32)
    return (q, kv, sink, topk_idxs, topk_length, 0.125, 512)


def _sparse_attn_fwd_baseline(args):
    q, kv, sink, topk_idxs, _, softmax_scale, _ = args
    out, lse, _ = _sparse_attention(q, kv, sink, topk_idxs, softmax_scale)
    return out.to(q.dtype), lse


def _ftrain_sparse_attn_fwd(args):
    from flash_train.flash_train_torch import dsa

    q, kv, sink, topk_idxs, topk_length, softmax_scale, d_v = args
    return dsa.sparse_attn_fwd(
        q=q,
        kv=kv,
        attn_sink=sink,
        topk_idxs=topk_idxs,
        softmax_scale=softmax_scale,
        topk_length=topk_length,
        d_v=d_v,
    )


register(
    {
        "name": "sparse_attn_fwd",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _sparse_attn_fwd_args,
        "baseline": {"name": "PyTorch composition", "call": _sparse_attn_fwd_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.sparse_attn_fwd", "call": _ftrain_sparse_attn_fwd},
        "suites": {
            "standard": [
                (4096, 64, 512),
                (4096, 128, 512),
                (8192, 8, 512),
                (8192, 16, 512),
                (16384, 8, 512),
                (4096, 64, 576),
                (8192, 8, 576),
            ]
        },
    }
)


def _sparse_attn_fwd_indexer_args(shape, dtype):
    q, kv, sink, topk_idxs, topk_length, softmax_scale, d_v = _sparse_attn_fwd_args(shape, dtype)
    indexer_topk = _SPARSE_ATTN_PARAMETERS.get(tuple(shape), {}).get("indexer_topk", 32)
    return (q, kv, sink, topk_idxs, topk_length, softmax_scale, d_v, indexer_topk)


def _sparse_attn_fwd_indexer_baseline(args):
    q, kv, sink, topk_idxs, _, softmax_scale, _, indexer_topk = args
    out, lse, scores = _sparse_attention(q, kv, sink, topk_idxs, softmax_scale)
    return (
        out.to(q.dtype),
        scores.amax(-1),
        lse,
        torch.logaddexp(torch.logsumexp(scores[..., :indexer_topk], -1), sink[None]),
    )


def _ftrain_sparse_attn_fwd_indexer(args):
    from flash_train.flash_train_torch import dsa

    q, kv, sink, topk_idxs, topk_length, softmax_scale, d_v, indexer_topk = args
    return dsa.sparse_attn_fwd_indexer(
        q=q,
        kv=kv,
        attn_sink=sink,
        topk_idxs=topk_idxs,
        softmax_scale=softmax_scale,
        topk_length=topk_length,
        d_v=d_v,
        indexer_topk=indexer_topk,
    )


register(
    {
        "name": "sparse_attn_fwd_indexer",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _sparse_attn_fwd_indexer_args,
        "baseline": {"name": "PyTorch composition", "call": _sparse_attn_fwd_indexer_baseline},
        "ftrain": {
            "name": "flash_train.flash_train_torch.sparse_attn_fwd_indexer",
            "call": _ftrain_sparse_attn_fwd_indexer,
        },
        "suites": {
            "standard": [
                (4096, 64, 512),
                (4096, 128, 512),
                (8192, 8, 512),
                (8192, 16, 512),
                (4096, 64, 576),
                (8192, 8, 576),
            ]
        },
    }
)


def _sparse_attn_bwd_args(shape, dtype):
    _check(shape)
    tokens, heads, head_dim, kv_tokens, top_k = _sparse_attn_layout(
        shape, _SPARSE_ATTN_PARAMETERS.get(tuple(shape), {})
    )
    generator = _generator()
    q = _rand((tokens, heads, head_dim), dtype, generator)
    kv = _rand((kv_tokens, head_dim), dtype, generator)
    sink = _rand((heads,), torch.float32, generator)
    topk_idxs = _selected((tokens, top_k), kv_tokens, top_k)
    topk_length = torch.full((tokens,), top_k, device="cuda", dtype=torch.int32)
    softmax_scale = 0.125
    leaves = tuple(t.detach().float().requires_grad_() for t in (q, kv, sink))
    out, lse, _ = _sparse_attention(*leaves, topk_idxs, softmax_scale)
    dout = _rand(out.shape, dtype, generator)
    forward_out = out.detach().to(q.dtype)
    return (
        q,
        kv,
        sink,
        topk_idxs,
        topk_length,
        softmax_scale,
        forward_out,
        dout,
        lse.detach(),
        leaves,
        out,
        dout.float(),
    )


def _sparse_attn_bwd_baseline(args):
    q, kv, sink, _, _, _, _, _, _, leaves, output, dout = args
    grads = torch.autograd.grad(output, leaves, dout, retain_graph=True)
    return grads[0].to(q.dtype), grads[1].to(kv.dtype), grads[2].to(sink.dtype)


def _ftrain_sparse_attn_bwd(args):
    from flash_train.flash_train_torch import dsa

    q, kv, sink, topk_idxs, topk_length, softmax_scale, out, dout, lse, _, _, _ = args
    return dsa.sparse_attn_bwd(
        q=q,
        kv=kv,
        out=out,
        dout=dout,
        lse=lse,
        attn_sink=sink,
        topk_idxs=topk_idxs,
        softmax_scale=softmax_scale,
        topk_length=topk_length,
    )


register(
    {
        "name": "sparse_attn_bwd",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _sparse_attn_bwd_args,
        "baseline": {"name": "PyTorch backward (forward excluded)", "call": _sparse_attn_bwd_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.sparse_attn_bwd", "call": _ftrain_sparse_attn_bwd},
        "suites": {
            "standard": [
                (4096, 64, 512),
                (4096, 128, 512),
                (8192, 8, 512),
                (8192, 16, 512),
                (16384, 8, 512),
            ],
            "bf16_d576": [(4096, 64, 576), (4096, 8, 576)],
        },
    }
)


# ----------------------------------------------------------------------------- the context-parallel THD layout
def _cp_layout(shape):
    _check(shape)
    rows, width, sequences = shape
    cu = (torch.arange(sequences + 1, device="cuda") * (2 * rows) // sequences).to(torch.int32)
    return rows, width, sequences, cu, rows // 2 + 2


def _cp_random(width, rows, dtype):
    return torch.rand((rows, width), device="cuda", dtype=dtype, generator=_generator())


def _prefix(counts):
    return torch.cat((counts.new_zeros((1,)), counts.cumsum(0).to(torch.int32)))


def _cp_local_groups(cu, rows):
    start, end = cu[:-1], cu[1:]
    stop = end.clamp_max(2 * rows)
    first = (rows - start).clamp_min(0) // 2
    count = torch.where(
        stop > torch.maximum(start, torch.full_like(start, rows)), ((stop - start) // 2 - first).clamp_min(0), 0
    )
    return first, _prefix(count), _prefix((end - start) // 2)


def _cp_group_rows(cu, rows, capacity, sequences):
    first, local, global_comp = _cp_local_groups(cu, rows)
    group = torch.arange(capacity, device=cu.device, dtype=torch.int32)
    segment = torch.searchsorted(local[1:], group, right=True).clamp_max(sequences - 1)
    seq_group = group - local[segment] + first[segment]
    token = cu[segment] + 2 * seq_group
    valid = group < local[-1]
    token_rows = torch.stack((token, token + 1), dim=1).flatten()
    return token_rows - rows + 2, valid, seq_group, local, global_comp


def _compact_fwd_args(shape, dtype):
    rows, width, sequences, cu, capacity = _cp_layout(shape)
    hidden = _cp_random(width, rows, dtype)
    halo = _cp_random(width, 2, dtype)
    return (hidden, halo, cu, capacity, rows, width, sequences, dtype)


def _compact_fwd_baseline(args):
    hidden, halo, cu, capacity, rows, _, sequences, _ = args
    indices, valid, seq_group, local, global_comp = _cp_group_rows(cu, rows, capacity, sequences)
    combined = torch.cat((halo, hidden))
    compact = combined.index_select(0, indices.long().clamp(0, combined.size(0) - 1))
    compact = compact.masked_fill(~valid.repeat_interleave(2)[:, None], 0)
    return (
        compact,
        torch.where(valid, seq_group, -1),
        torch.where(valid, 2 * seq_group, 0),
        2 * local,
        local,
        global_comp,
    )


def _ftrain_compact_fwd(args):
    from flash_train.flash_train_torch import dsa

    hidden, halo, cu, capacity, rows, width, _, dtype = args
    compact = torch.empty((2 * capacity, width), device=cu.device, dtype=dtype)
    groups, positions = (torch.empty((capacity,), dtype=cu.dtype, device=cu.device) for _ in range(2))
    prefixes = tuple(torch.empty_like(cu) for _ in range(3))
    # The arguments go by position alone.
    dsa.compressor_input_compact_forward(hidden, halo, cu, compact, groups, positions, *prefixes, rows, 2, 2)
    return (compact, groups, positions, *prefixes)


register(
    {
        "name": "thd_compressor_compact_fwd",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _compact_fwd_args,
        "baseline": {"name": "PyTorch composition", "call": _compact_fwd_baseline},
        "ftrain": {
            "name": "flash_train.flash_train_torch.compressor_input_compact_forward",
            "call": _ftrain_compact_fwd,
        },
        "suites": {"standard": [(513, 128, 1), (4096, 4096, 1), (4096, 512, 64), (16384, 4096, 1)]},
    }
)


def _compact_bwd_args(shape, dtype):
    rows, width, sequences, cu, capacity = _cp_layout(shape)
    grad = _cp_random(width, 2 * capacity, dtype)
    return (grad, cu, rows, width, sequences, dtype)


def _compact_bwd_baseline(args):
    grad, cu, rows, _, sequences, _ = args
    first, local, _ = _cp_local_groups(cu, rows)
    dest = torch.arange(rows + 2, device=cu.device, dtype=torch.int32) + rows - 2
    segment = torch.searchsorted(cu[1:], dest, right=True).clamp_max(sequences - 1)
    offset = dest - cu[segment] - 2 * first[segment]
    row = 2 * local[segment] + offset
    valid = (dest >= cu[segment]) & (offset >= 0) & (row < 2 * local[segment + 1])
    out = grad.index_select(0, row.long().clamp(0, grad.size(0) - 1)).masked_fill(~valid[:, None], 0)
    return out[2:], out[:2]


def _ftrain_compact_bwd(args):
    from flash_train.flash_train_torch import dsa

    grad, cu, rows, width, _, dtype = args
    grad_hidden_local = torch.empty((rows, width), device=cu.device, dtype=dtype)
    grad_boundary_hidden = torch.empty((2, width), device=cu.device, dtype=dtype)
    # The arguments go by position alone.
    dsa.compressor_input_compact_backward(grad, cu, grad_hidden_local, grad_boundary_hidden, rows, 2, 2)
    return grad_hidden_local, grad_boundary_hidden


register(
    {
        "name": "thd_compressor_compact_bwd",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _compact_bwd_args,
        "baseline": {"name": "PyTorch composition", "call": _compact_bwd_baseline},
        "ftrain": {
            "name": "flash_train.flash_train_torch.compressor_input_compact_backward",
            "call": _ftrain_compact_bwd,
        },
        "suites": {"standard": [(513, 128, 1), (4096, 4096, 1), (4096, 512, 64), (16384, 4096, 1)]},
    }
)


def _rank_row_args(shape, dtype):
    rows, width, sequences, cu, capacity = _cp_layout(shape)
    compressed = _prefix((cu[1:] - cu[:-1]) // 2)
    out = torch.empty((width,), dtype=torch.int32, device="cuda")
    return (cu, compressed, out, rows, width, sequences, capacity)


def _rank_row_baseline(args):
    cu, compressed, _, rows, width, sequences, capacity = args
    i = torch.arange(width, dtype=torch.int32, device=cu.device)
    seq = torch.searchsorted(compressed[1:], i, right=True).clamp_max(sequences - 1)
    tail = cu[seq] + 2 * (i - compressed[seq]) + 1
    owner = (tail // rows).clamp(0, 1)
    first_seq = torch.searchsorted(cu[1:], owner * rows, right=True).clamp_max(sequences - 1)
    first_group = (owner * rows - cu[first_seq]).clamp_min(0) // 2
    local = i - compressed[first_seq] - first_group
    mapped = owner * capacity + local
    return torch.where((i < compressed[-1]) & (local >= 0) & (local < capacity), mapped, -1)


def _ftrain_rank_row(args):
    from flash_train.flash_train_torch import dsa

    cu, compressed, out, rows, _, _, capacity = args
    # The arguments go by position alone.
    dsa.compressor_rank_row(cu, compressed, out, rows, 2, 2, 1, capacity)
    return out


register(
    {
        "name": "thd_compressor_rank_row",
        "precisions": ["int32"],
        "dtypes": {"int32": torch.int32},
        "make_args": _rank_row_args,
        "baseline": {"name": "PyTorch composition", "call": _rank_row_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.compressor_rank_row", "call": _ftrain_rank_row},
        "suites": {"standard": [(513, 514, 3), (4096, 4096, 1), (8192, 8192, 64)]},
    }
)


def _attention_indices_args(shape, dtype):
    rows, window, sequences, cu, _ = _cp_layout(shape)
    return (cu, rows, window, sequences)


def _attention_indices_baseline(args):
    cu, rows, window, _ = args
    pos = torch.arange(rows, device=cu.device, dtype=torch.int32) + rows
    seq = torch.searchsorted(cu[1:], pos, right=True)
    first = torch.maximum(cu[seq], pos - window + 1)
    size = pos - first + 1
    column = torch.arange(window, device=cu.device, dtype=torch.int32)
    index = first[:, None] + column - rows + window - 1
    return torch.where(column < size[:, None], index, -1).int(), size.int()


def _ftrain_attention_indices(args):
    from flash_train.flash_train_torch import dsa

    cu, rows, window, _ = args
    topk_idxs = torch.empty((rows, window), dtype=torch.int32, device=cu.device)
    topk_length = torch.empty((rows,), dtype=torch.int32, device=cu.device)
    # The arguments go by position alone; the window-only layout takes no compressed keys.
    dsa.build_attention_indices(
        cu, None, None, None, None, topk_idxs, topk_length, None, None, rows, window - 1, window, 2, 0, 0, 0, True
    )
    return topk_idxs, topk_length


register(
    {
        "name": "thd_attention_indices",
        "precisions": ["int32"],
        "dtypes": {"int32": torch.int32},
        "make_args": _attention_indices_args,
        "baseline": {"name": "PyTorch composition", "call": _attention_indices_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.build_attention_indices", "call": _ftrain_attention_indices},
        "suites": {"standard": [(513, 128, 3), (4096, 128, 64), (16384, 128, 1)]},
    }
)
