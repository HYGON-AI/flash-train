# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Tests of the KDA torch binding and the kimi_delta_attention / chunk_kda layer: output shapes, dtypes, defaults, the saved-set policy, the context-parallel hand-off and rejected inputs."""

import math

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from flash_train.flash_train_torch.kda import kda_backward, kda_forward
from flash_train.pytorch import kda as kda_layer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no visible HCU device")

DEVICE = torch.device("cuda")
F32 = torch.float32
BF16 = torch.bfloat16


def _rand(shape, dtype=F32, seed=0):
    """Uniform values in [-1, 1) of the dtype, drawn from a seeded HCU generator."""
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(seed)
    tensor = torch.rand(shape, generator=generator, device=DEVICE, dtype=F32) * 2 - 1
    return tensor if dtype == F32 else tensor.to(dtype)


def _kda_inputs(t=128, h=2, k=128, v=128, gate=False, dtype=BF16, seed=0):
    """q, k [T, H, K]; v [T, H, V]; beta [T, H] in (0, 1); g the raw gate in BF16 under the
    A_log / dt_bias contract, else the per-token log decay in FP32 (>= -5)."""
    q, k_ = _rand((t, h, k), dtype, seed) * 0.3, _rand((t, h, k), dtype, seed + 1) * 0.3
    v_ = _rand((t, h, v), dtype, seed + 2)
    beta = (_rand((t, h), F32, seed + 3) + 1) * 0.5
    if gate:
        g = _rand((t, h, k), BF16, seed + 4) * 0.3
        a_log, dt_bias = _rand((h,), F32, seed + 5) * 0.5, _rand((h, k), F32, seed + 6) * 0.25
    else:
        g = _rand((t, h, k), F32, seed + 4) * 0.25 - 0.5
        a_log = dt_bias = None
    return q, k_, v_, g, beta, a_log, dt_bias


def _fla_inputs(b, t, h, seed):
    """The Kimi K3 call's [B, T, H, D] tensors: a raw BF16 gate, A_log and a flat dt_bias."""
    k = 128
    return {
        "q": _rand((b, t, h, k), BF16, seed) * 0.3,
        "k": _rand((b, t, h, k), BF16, seed + 1) * 0.3,
        "v": _rand((b, t, h, k), BF16, seed + 2) * 0.3,
        "g": _rand((b, t, h, k), BF16, seed + 3) * 0.3,
        "beta": (_rand((b, t, h), F32, seed + 4) + 1) * 0.5,
        "A_log": torch.log1p(
            15 * torch.rand(h, generator=torch.Generator(device=DEVICE).manual_seed(seed + 5), device=DEVICE)
        ),
        "dt_bias": _rand((h * k,), F32, seed + 6) * 0.1,
    }


def _k3_kwargs(x):
    return dict(
        A_log=x["A_log"],
        dt_bias=x["dt_bias"],
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        safe_gate=True,
        lower_bound=-5.0,
    )


def _forward_binding(
    q,
    k,
    v,
    g,
    beta,
    *,
    gate,
    l2norm=True,
    a_log=None,
    dt_bias=None,
    cu_seqlens=None,
    scale=None,
    lower_bound=0.0,
    **kwargs,
):
    """The binding's forward; returns (o, q_rstd, k_rstd, aqk, akk, qn, kn, h, state, final_state, workspace)."""
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    return kda_forward(
        q,
        k,
        v,
        g,
        beta.float().contiguous(),
        a_log,
        dt_bias,
        cu_seqlens,
        scale,
        float(lower_bound),
        gate,
        l2norm,
        **kwargs,
    )


def _saved_for_backward(q, k, v, g, beta, a_log, dt_bias, cu_seqlens, out):
    """The backward's first 17 arguments over a forward's outputs: q and k as saved."""
    return (
        q,
        k,
        v,
        g,
        beta.float().contiguous(),
        a_log,
        dt_bias,
        cu_seqlens,
        out[1],
        out[2],
        out[3],
        out[4],
        out[5],
        out[6],
        out[7],
        out[8],
    )


def _backward_binding(saved, d_o, *, gate, l2norm=True, scale=0.125, lower_bound=0.0, **kwargs):
    return kda_backward(d_o, *saved, scale, float(lower_bound), gate, l2norm, **kwargs)


# --------------------------------------------------------------------------- the binding's forward
@pytest.mark.parametrize("gate", [False, True], ids=["log-decay", "gate"])
def test_binding_forward_outputs(gate):
    t, h = 128, 2
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(t, h, gate=gate, seed=1)
    lower_bound = -1.0 if gate else 0.0
    out = _forward_binding(q, k, v, g, beta, gate=gate, a_log=a_log, dt_bias=dt_bias, lower_bound=lower_bound)
    assert len(out) == 11
    assert out[0].shape == v.shape and out[0].dtype == q.dtype and out[0].device.type == "cuda"
    assert out[1].shape == (t, h) and out[1].dtype == F32  # q_rstd (l2norm on by default)
    assert out[2].shape == (t, h) and out[2].dtype == F32
    assert out[3].shape == (t, h, 64) and out[3].dtype == q.dtype  # aqk
    assert out[4].shape == (t, h, 64) and out[4].dtype == q.dtype  # akk
    for tensor in out[5:10]:  # qn, kn, h, state and the final state come only when asked for
        assert tensor.numel() == 0
    assert out[10] is None or out[10].dtype == torch.uint8  # the workspace, or none when no primitive asks for one
    out = _forward_binding(
        q, k, v, g, beta, gate=gate, a_log=a_log, dt_bias=dt_bias, lower_bound=lower_bound, output_final_state=True
    )
    assert out[9].shape == (1, h, q.shape[-1], v.shape[-1]) and out[9].dtype == F32


def test_binding_forward_generic_shape():
    # A shape the G2 kernels do not take: the Generic primitive serves it.
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(7, 2, k=16, v=24, gate=True, seed=2)
    out = _forward_binding(q, k, v, g, beta, gate=True, a_log=a_log, dt_bias=dt_bias, lower_bound=-1.0)
    assert out[0].shape == v.shape and out[3].shape == (7, 2, 64)


def test_binding_forward_save_flags():
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(128, 2, gate=True, seed=3)
    base = dict(gate=True, a_log=a_log, dt_bias=dt_bias, lower_bound=-1.0)
    out = _forward_binding(q, k, v, g, beta, **base, l2norm=False, save_qkn=True)
    assert out[1].numel() == 0 and out[2].numel() == 0  # the rstds come only with l2norm
    assert out[5].numel() == 0 and out[6].numel() == 0  # save_qkn applies to the l2norm'd q, kn only
    out = _forward_binding(q, k, v, g, beta, **base, save_h=True)
    assert out[7].numel() > 0  # h is saved for the square 128 state
    out = _forward_binding(q, k, v, g, beta, **base, save_qkn=True)
    assert out[5].shape == q.shape and out[6].shape == k.shape and out[5].dtype == BF16
    assert out[7].numel() == 0  # h comes only when asked for
    out = _forward_binding(q, k, v, g, beta, **base, keep_state=True)
    assert out[8].numel() > 0 and out[7].numel() == 0


def test_binding_save_h_and_state_exclusive():
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(128, 1, gate=True, seed=4)
    with pytest.raises(ValueError, match="keep_state and save_h are exclusive"):
        _forward_binding(
            q, k, v, g, beta, gate=True, a_log=a_log, dt_bias=dt_bias, lower_bound=-1.0, keep_state=True, save_h=True
        )


def test_binding_save_h_needs_k_and_v_128():
    # The saved h holds [K, V] = [128, 128] states: another shape has no implementation.
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(4, 1, k=64, v=64, gate=True, seed=5)
    with pytest.raises(RuntimeError):
        _forward_binding(q, k, v, g, beta, gate=True, a_log=a_log, dt_bias=dt_bias, lower_bound=-1.0, save_h=True)


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan")])
def test_binding_rejects_scale(scale):
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(4, 1, k=16, v=16, seed=6)
    with pytest.raises(RuntimeError):
        _forward_binding(q, k, v, g, beta, gate=False, scale=scale)


def test_binding_rejects_positive_lower_bound_with_gate():
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(4, 1, gate=True, seed=7)
    with pytest.raises(RuntimeError):
        _forward_binding(q, k, v, g, beta, gate=True, a_log=a_log, dt_bias=dt_bias, lower_bound=0.5)


def test_binding_rejects_int_dtypes():
    q, k, v, g, beta, *_ = _kda_inputs(4, 1, k=16, v=16, seed=8)
    with pytest.raises(RuntimeError):  # int32 passes the binding's checks; the SDK has no primitive
        _forward_binding(q.int(), k.int(), v.int(), g, beta, gate=False)
    with pytest.raises(ValueError, match="unsupported dtype"):  # FP64 is not a dtype the binding describes
        _forward_binding(q.to(torch.float64), k, v, g, beta, gate=False)


def test_binding_rejects_cpu_and_ranks():
    q, k, v, g, beta, *_ = _kda_inputs(4, 1, k=16, v=16, seed=9)
    with pytest.raises(ValueError, match="q and v must be tensors on a cuda device"):
        _forward_binding(q.cpu(), k, v, g, beta, gate=False)
    with pytest.raises(ValueError, match="contiguous device tensors"):
        _forward_binding(q, k, v, g.cpu(), beta, gate=False)
    with pytest.raises(ValueError, match="q/k/v must be"):
        _forward_binding(q.reshape(4, 16), k, v, g, beta, gate=False)


def test_binding_rejects_int64_cu_seqlens():
    q, k, v, g, beta, *_ = _kda_inputs(8, 1, k=16, v=16, seed=10)
    cu64 = torch.tensor([0, 8], dtype=torch.int64, device=DEVICE)
    with pytest.raises(ValueError, match="unsupported dtype"):
        _forward_binding(q, k, v, g, beta, gate=False, cu_seqlens=cu64)


def test_binding_rejects_cp_phase():
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(8, 1, k=16, v=16, gate=True, seed=11)
    for phase in (5, 7):
        with pytest.raises(ValueError, match="cp_phase must be 0..4 or 6"):
            _forward_binding(
                q, k, v, g, beta, gate=True, a_log=a_log, dt_bias=dt_bias, lower_bound=-1.0, cp_phase=phase
            )
    saved = _saved_for_backward(
        q,
        k,
        v,
        g,
        beta,
        a_log,
        dt_bias,
        None,
        _forward_binding(q, k, v, g, beta, gate=True, a_log=a_log, dt_bias=dt_bias, lower_bound=-1.0),
    )
    with pytest.raises(ValueError, match="cp_phase must be 0, 1, 3 or 4"):
        _backward_binding(saved, _rand(v.shape, BF16, 12), gate=True, lower_bound=-1.0, cp_phase=2)


def test_binding_backward_needs_q_or_qn():
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(8, 1, k=16, v=16, gate=True, seed=13)
    out = _forward_binding(q, k, v, g, beta, gate=True, a_log=a_log, dt_bias=dt_bias, lower_bound=-1.0)
    saved = (
        None,
        None,
        v,
        g,
        beta.float().contiguous(),
        a_log,
        dt_bias,
        None,
        out[1],
        out[2],
        out[3],
        out[4],
        None,
        None,
        out[7],
        out[8],
    )
    with pytest.raises(ValueError, match="backward needs q/k or qn/kn"):
        _backward_binding(saved, _rand(v.shape, BF16, 14), gate=True, lower_bound=-1.0)


def test_binding_backward_rejects_bad_cp_outs():
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(8, 1, k=16, v=16, gate=True, seed=15)
    out = _forward_binding(q, k, v, g, beta, gate=True, a_log=a_log, dt_bias=dt_bias, lower_bound=-1.0)
    saved = _saved_for_backward(q, k, v, g, beta, a_log, dt_bias, None, out)
    with pytest.raises(ValueError, match="cp_outs must be"):
        _backward_binding(saved, _rand(v.shape, BF16, 16), gate=True, lower_bound=-1.0, cp_phase=3, cp_outs=[out[0]])


# --------------------------------------------------------------------------- the binding's backward
@pytest.mark.parametrize("gate", [False, True], ids=["log-decay", "gate"])
def test_binding_backward_outputs(gate):
    t, h = 128, 2
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(t, h, gate=gate, seed=17)
    lower_bound = -1.0 if gate else 0.0
    out = _forward_binding(q, k, v, g, beta, gate=gate, a_log=a_log, dt_bias=dt_bias, lower_bound=lower_bound)
    saved = _saved_for_backward(q, k, v, g, beta, a_log, dt_bias, None, out)
    dq, dk, dv, dg, dbeta, da_log, ddt_bias, dh0, ws, dqk = _backward_binding(
        saved, _rand(v.shape, BF16, 18), gate=gate, lower_bound=lower_bound, output_dh0=True
    )
    assert dq.shape == q.shape and dq.dtype == q.dtype
    assert dk.shape == k.shape and dv.shape == v.shape and dv.dtype == v.dtype
    assert dg.shape == g.shape and dg.dtype == g.dtype
    assert dbeta.shape == beta.shape and dbeta.dtype == F32
    assert dh0.shape == (1, h, q.shape[-1], v.shape[-1]) and dh0.dtype == F32
    assert ws is None or ws.dtype == torch.uint8  # the workspace, or none when no primitive asks for one
    # dq | dk are views of one buffer.
    assert dk.data_ptr() == dq.data_ptr() + dq.numel() * dq.element_size()
    if gate:
        assert da_log.shape == (h,) and da_log.dtype == F32
        assert ddt_bias.shape == (h, q.shape[-1]) and ddt_bias.dtype == F32
    else:
        assert da_log.numel() == 0 and ddt_bias.numel() == 0


def test_binding_backward_from_qn_and_kn():
    # The forward saved the l2-normalized qn / kn: the backward takes them instead of q and k.
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(128, 2, gate=True, seed=19)
    out = _forward_binding(q, k, v, g, beta, gate=True, a_log=a_log, dt_bias=dt_bias, lower_bound=-1.0, save_qkn=True)
    saved = (
        None,
        None,
        v,
        g,
        beta.float().contiguous(),
        a_log,
        dt_bias,
        None,
        out[1],
        out[2],
        out[3],
        out[4],
        out[5],
        out[6],
        out[7],
        out[8],
    )
    dq, dk, dv, dg, dbeta = _backward_binding(saved, _rand(v.shape, BF16, 20), gate=True, lower_bound=-1.0)[:5]
    assert dq.shape == q.shape and dk.shape == k.shape and dv.shape == v.shape
    assert dbeta.dtype == F32


# --------------------------------------------------------------------------- the context-parallel hand-off
def test_binding_forward_cp_phases():
    # Phase 1 runs the preprocessing plus a state-only recurrence; phases 2 and 3 reuse its
    # workspace and o buffer; phase 6 carries [S_loc; M] in one pass. Each phase's outputs match
    # the whole call's bit for bit -- an API contract of the hand-off.
    t, h, dim = 128, 1, 128
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(t, h, dim, dim, gate=True, seed=21)
    scale, lower_bound = 1.0 / math.sqrt(dim), -1.0
    args = dict(gate=True, a_log=a_log, dt_bias=dt_bias, scale=scale, lower_bound=lower_bound)
    whole = _forward_binding(q, k, v, g, beta, **args, save_qkn=True)
    eye = torch.eye(dim, device=DEVICE, dtype=F32).expand(1, h, dim, dim).contiguous()
    f6 = _forward_binding(q, k, v, g, beta, **args, initial_state=eye, output_final_state=True, cp_phase=6)
    assert f6[9].shape == (2, h, dim, dim)  # [S_loc; M]: two [N, H, K, V] states, N = 1
    p1 = _forward_binding(q, k, v, g, beta, **args, output_final_state=True, cp_phase=1)
    assert torch.equal(p1[9], f6[9][:1])  # the summary is the final state from zero
    p2 = _forward_binding(
        q,
        k,
        v,
        g,
        beta,
        **args,
        initial_state=eye,
        output_final_state=True,
        cp_phase=2,
        cp_workspace=p1[10],
        cp_out=p1[0],
    )
    assert torch.equal(p2[9], f6[9][1:])  # the transition matrix is phase 6's M
    f3 = _forward_binding(q, k, v, g, beta, **args, cp_phase=3, cp_workspace=p1[10], cp_out=p1[0])
    assert torch.equal(f3[0], whole[0])  # the whole forward again, on the phase-1 preprocessing
    p4 = _forward_binding(q, k, v, g, beta, **args, cp_phase=4, save_qkn=True)
    for got, want in ((p4[3], whole[3]), (p4[4], whole[4]), (p4[5], whole[5]), (p4[6], whole[6])):
        assert torch.equal(got, want)  # phase 4 writes nothing but the preprocessing


def test_binding_backward_cp_phases():
    # The backward's phase 1 gives dh0 from a zero dht; its phase 3 runs the gradients on phase
    # 1's workspace and gradient buffers, equal to the whole call's bit for bit.
    t, h, dim = 128, 1, 128
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(t, h, dim, dim, gate=True, seed=22)
    scale, lower_bound = 1.0 / math.sqrt(dim), -1.0
    args = dict(gate=True, a_log=a_log, dt_bias=dt_bias, scale=scale, lower_bound=lower_bound)
    out = _forward_binding(q, k, v, g, beta, **args)
    saved = _saved_for_backward(q, k, v, g, beta, a_log, dt_bias, None, out)
    d_o = _rand(v.shape, BF16, 23)
    whole = _backward_binding(saved, d_o, gate=True, scale=scale, lower_bound=lower_bound, output_dh0=True)
    b1 = _backward_binding(saved, d_o, gate=True, scale=scale, lower_bound=lower_bound, output_dh0=True, cp_phase=1)
    assert torch.equal(b1[7], whole[7])  # this rank's D: dh0 from a zero dht
    b3 = _backward_binding(
        saved,
        d_o,
        gate=True,
        scale=scale,
        lower_bound=lower_bound,
        output_dh0=False,
        cp_phase=3,
        cp_workspace=b1[8],
        cp_outs=[b1[9], b1[2], b1[3], b1[4], b1[5], b1[6]],
    )
    for got, want in zip(b3[:7], whole[:7]):
        assert torch.equal(got, want)


def test_binding_on_side_stream():
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(128, 2, gate=True, seed=24)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        out = _forward_binding(q, k, v, g, beta, gate=True, a_log=a_log, dt_bias=dt_bias, lower_bound=-1.0)
        saved = _saved_for_backward(q, k, v, g, beta, a_log, dt_bias, None, out)
        grads = _backward_binding(saved, _rand(v.shape, BF16, 25), gate=True, lower_bound=-1.0)
    stream.synchronize()
    assert out[0].shape == v.shape and grads[0].shape == q.shape


# --------------------------------------------------------------------------- kimi_delta_attention
@pytest.mark.parametrize("gate", [False, True], ids=["log-decay", "gate"])
def test_kda_outputs(gate):
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(128, 2, gate=gate, seed=26)
    lower_bound, a_args = (-1.0, dict(A_log=a_log, dt_bias=dt_bias)) if gate else (0.0, {})
    o = kda_layer.kimi_delta_attention(q, k, v, g, beta, lower_bound=lower_bound, **a_args)
    assert o.shape == v.shape and o.dtype == BF16 and o.device.type == "cuda"
    o, ht = kda_layer.kimi_delta_attention(q, k, v, g, beta, lower_bound=lower_bound, **a_args, output_final_state=True)
    assert ht.shape == (1, 2, 128, 128) and ht.dtype == F32


def test_kda_accepts_batched_thd():
    # A [1, T, H, D] call is the dense THD layout.
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(128, 2, gate=True, seed=27)
    o = kda_layer.kimi_delta_attention(
        q.unsqueeze(0),
        k.unsqueeze(0),
        v.unsqueeze(0),
        g.unsqueeze(0),
        beta.unsqueeze(0),
        A_log=a_log,
        dt_bias=dt_bias,
        lower_bound=-1.0,
    )
    assert o.shape == v.shape


def test_kda_generic_shape():
    # K and V other than 128 go through the Generic primitive; the layer saves no h or state there.
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(64, 2, k=16, v=24, gate=True, seed=28)
    leaves = tuple(t.detach().requires_grad_(True) for t in (q, k, v, g, beta, a_log, dt_bias))
    o, ht = kda_layer.kimi_delta_attention(
        *leaves[:5], A_log=leaves[5], dt_bias=leaves[6], lower_bound=-1.0, output_final_state=True
    )
    assert o.shape == v.shape and o.dtype == BF16 and ht.shape == (1, 2, 16, 24)
    torch.autograd.backward((o, ht), (_rand(v.shape, BF16, 29), _rand(ht.shape, F32, 30) * 0.1))
    assert all(leaf.grad is not None and leaf.grad.shape == leaf.shape for leaf in leaves)
    assert leaves[0].grad.dtype == BF16


def test_kda_rejects_b_greater_than_one():
    q, k, v, g, beta, *_ = _kda_inputs(64, 2, seed=31)
    with pytest.raises(ValueError, match="use packed THD"):
        kda_layer.kimi_delta_attention(
            torch.stack([q, q]),
            torch.stack([k, k]),
            torch.stack([v, v]),
            torch.stack([g, g]),
            torch.stack([beta, beta]),
        )


def test_kda_rejects_a_log_without_dt_bias():
    q, k, v, g, beta, a_log, _ = _kda_inputs(64, 2, gate=True, seed=32)
    with pytest.raises(ValueError, match="A_log requires dt_bias"):
        kda_layer.kimi_delta_attention(q, k, v, g, beta, A_log=a_log)


def test_kda_rejects_decay_below_bound():
    q, k, v, g, beta, *_ = _kda_inputs(64, 2, seed=33)
    with pytest.raises(ValueError, match="outside the supported range"):
        kda_layer.kimi_delta_attention(q, k, v, g - 10.0, beta)
    o = kda_layer.kimi_delta_attention(q, k, v, g - 10.0, beta, check_decay=False)
    assert o.shape == v.shape  # the range is then the caller's contract


def test_kda_rejects_wrong_rank():
    q, k, v, g, beta, *_ = _kda_inputs(4, 1, k=16, v=16, seed=34)
    with pytest.raises(ValueError, match="q/k/v must be"):
        kda_layer.kimi_delta_attention(q.reshape(4, 16), k, v, g, beta)


def test_kda_accepts_int64_and_device_cu_seqlens():
    # The layer converts cu_seqlens to int32 on the device itself.
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(384, 2, gate=True, seed=35)
    cu32 = torch.tensor([0, 128, 192, 384], dtype=torch.int32, device=DEVICE)
    o32 = kda_layer.kimi_delta_attention(
        q, k, v, g, beta, A_log=a_log, dt_bias=dt_bias, lower_bound=-1.0, cu_seqlens=cu32
    )
    o64 = kda_layer.kimi_delta_attention(
        q, k, v, g, beta, A_log=a_log, dt_bias=dt_bias, lower_bound=-1.0, cu_seqlens=cu32.to(torch.int64)
    )
    assert torch.equal(o32, o64)


def test_kda_flat_dt_bias():
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(128, 2, gate=True, seed=36)
    o2d = kda_layer.kimi_delta_attention(q, k, v, g, beta, A_log=a_log, dt_bias=dt_bias, lower_bound=-1.0)
    o1d = kda_layer.kimi_delta_attention(q, k, v, g, beta, A_log=a_log, dt_bias=dt_bias.reshape(-1), lower_bound=-1.0)
    assert torch.equal(o2d, o1d)


def test_kda_packed_sequences():
    cu = torch.tensor([0, 128, 192, 384], dtype=torch.int32, device=DEVICE)
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(384, 2, gate=True, seed=37)
    o, ht = kda_layer.kimi_delta_attention(
        q, k, v, g, beta, A_log=a_log, dt_bias=dt_bias, lower_bound=-1.0, cu_seqlens=cu, output_final_state=True
    )
    assert o.shape == (384, 2, 128) and o.dtype == BF16
    assert ht.shape == (3, 2, 128, 128) and ht.dtype == F32


def test_kda_packed_equals_separate():
    # Sequences in one packed call are independent: bit-identical to separate calls.
    lengths = [128, 64, 192]
    t, h = sum(lengths), 2
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(t, h, gate=True, seed=38)
    cu = torch.tensor([0, 128, 192, 384], dtype=torch.int32, device=DEVICE)
    o, ht = kda_layer.kimi_delta_attention(
        q, k, v, g, beta, A_log=a_log, dt_bias=dt_bias, lower_bound=-1.0, cu_seqlens=cu, output_final_state=True
    )
    start = 0
    for n, index in zip(lengths, range(len(lengths))):
        part_o, part_ht = kda_layer.kimi_delta_attention(
            q[start : start + n],
            k[start : start + n],
            v[start : start + n],
            g[start : start + n],
            beta[start : start + n],
            A_log=a_log,
            dt_bias=dt_bias,
            lower_bound=-1.0,
            output_final_state=True,
        )
        assert torch.equal(part_o, o[start : start + n])
        assert torch.equal(part_ht, ht[index : index + 1])
        start += n


def test_kda_dense_equals_single_cu():
    # One sequence given as cu_seqlens runs on the dense layout, bit-identically.
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(128, 2, gate=True, seed=39)
    dense_o, dense_ht = kda_layer.kimi_delta_attention(
        q, k, v, g, beta, A_log=a_log, dt_bias=dt_bias, lower_bound=-1.0, output_final_state=True
    )
    cu_o, cu_ht = kda_layer.kimi_delta_attention(
        q,
        k,
        v,
        g,
        beta,
        A_log=a_log,
        dt_bias=dt_bias,
        lower_bound=-1.0,
        cu_seqlens=torch.tensor([0, 128], dtype=torch.int32, device=DEVICE),
        output_final_state=True,
    )
    assert torch.equal(dense_o, cu_o) and torch.equal(dense_ht, cu_ht)


def test_kda_empty_sequence_passes_state_through():
    cu = torch.tensor([0, 0, 63, 127, 127, 200], dtype=torch.int32, device=DEVICE)
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(200, 3, gate=True, seed=40)
    h0 = _rand((5, 3, 128, 128), F32, 41) * 0.1
    _, ht = kda_layer.kimi_delta_attention(
        q,
        k,
        v,
        g,
        beta,
        A_log=a_log,
        dt_bias=dt_bias,
        lower_bound=-1.0,
        cu_seqlens=cu,
        initial_state=h0,
        output_final_state=True,
    )
    assert torch.equal(ht[0], h0[0]) and torch.equal(ht[3], h0[3])


def test_kda_state_gradients():
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(128, 2, gate=True, seed=42)
    leaves = tuple(t.detach().requires_grad_(True) for t in (q, k, v, g, beta, a_log, dt_bias))
    h0 = _rand((1, 2, 128, 128), F32, 43).requires_grad_(True)
    o, ht = kda_layer.kimi_delta_attention(
        *leaves[:5], A_log=leaves[5], dt_bias=leaves[6], lower_bound=-1.0, initial_state=h0, output_final_state=True
    )
    torch.autograd.backward((o, ht), (_rand(v.shape, BF16, 44), _rand(ht.shape, F32, 45) * 0.1))
    assert leaves[0].grad.dtype == BF16 and leaves[1].grad.dtype == BF16 and leaves[2].grad.dtype == BF16
    assert leaves[3].grad.dtype == BF16 and leaves[4].grad.dtype == F32  # beta arrives as FP32
    assert leaves[5].grad.shape == (2,) and leaves[5].grad.dtype == F32
    assert leaves[6].grad.shape == (2, 128) and leaves[6].grad.dtype == F32
    assert h0.grad is not None and h0.grad.shape == h0.shape and h0.grad.dtype == F32


def test_kda_grads_only_for_leaves():
    q, k, v, g, beta, *_ = _kda_inputs(64, 2, seed=46)
    v = v.detach().requires_grad_(True)
    o = kda_layer.kimi_delta_attention(q, k, v, g, beta)
    o.float().sum().backward()
    assert v.grad is not None and v.grad.shape == v.shape
    for tensor in (q, k, g, beta):
        assert tensor.grad is None


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_kda_checkpoint(use_reentrant):
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(128, 2, gate=True, seed=47)
    leaves = tuple(t.detach().requires_grad_(True) for t in (q, k, v, g, beta, a_log, dt_bias))

    def run(q_, k_, v_, g_, beta_, a_log_, dt_bias_):
        return kda_layer.kimi_delta_attention(q_, k_, v_, g_, beta_, A_log=a_log_, dt_bias=dt_bias_, lower_bound=-1.0)

    o = checkpoint(run, *leaves, use_reentrant=use_reentrant)
    o.float().sum().backward()
    assert all(leaf.grad is not None and leaf.grad.shape == leaf.shape for leaf in leaves)
    assert leaves[0].grad.dtype == BF16


def test_kda_on_side_stream():
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(128, 2, gate=True, seed=48)
    leaves = tuple(t.detach().requires_grad_(True) for t in (q, k, v, g, beta, a_log, dt_bias))
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        o = kda_layer.kimi_delta_attention(*leaves[:5], A_log=leaves[5], dt_bias=leaves[6], lower_bound=-1.0)
        o.float().sum().backward()
    stream.synchronize()
    assert leaves[0].grad is not None


# --------------------------------------------------------------------------- the saved-set policy
def _spy_saves(monkeypatch):
    seen = []
    real = kda_layer._kda_forward

    def spy(*args, **kwargs):
        seen.append(args[-3:])  # keep_state, save_qkn, save_h
        return real(*args, **kwargs)

    monkeypatch.setattr(kda_layer, "_kda_forward", spy)
    return seen


@pytest.mark.parametrize(
    ("heads", "env", "policy", "want"),
    [
        (2, {}, None, (False, True, True)),  # the measured policy: h saved at <= 64 heads
        (68, {}, None, (False, True, False)),  # > SAVE_H_MAX_HEADS: no h on a plain call
        (68, {}, True, (False, True, True)),  # disable_recompute=True saves h anywhere
        (2, {}, False, (False, True, False)),  # disable_recompute=False: the minimal set
        (68, {"FTRAIN_KDA_SAVE_H": "1"}, None, (False, True, True)),
        (2, {"FTRAIN_KDA_SAVE_H": "0"}, None, (False, True, False)),
        (2, {"FTRAIN_KDA_SAVE_QKN": "0"}, None, (False, False, True)),  # saved-h stays on
        (2, {"FTRAIN_KDA_KEEP_STATE": "1"}, None, (False, True, True)),  # keep-state yields to saved-h
    ],
)
def test_saved_set_policy(monkeypatch, heads, env, policy, want):
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    seen = _spy_saves(monkeypatch)
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(128, heads, gate=True, seed=49)
    q = q.detach().requires_grad_(True)
    kda_layer.kimi_delta_attention(
        q, k, v, g, beta, A_log=a_log, dt_bias=dt_bias, lower_bound=-1.0, disable_recompute=policy
    )
    assert seen == [want]


def test_saved_set_skipped_off_square128(monkeypatch):
    # A call of another shape saves neither h nor state, whatever the policy asks for.
    seen = _spy_saves(monkeypatch)
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(64, 2, k=16, v=24, gate=True, seed=50)
    q = q.detach().requires_grad_(True)
    kda_layer.kimi_delta_attention(
        q, k, v, g, beta, A_log=a_log, dt_bias=dt_bias, lower_bound=-1.0, disable_recompute=True
    )
    assert seen == [(False, True, False)]


def test_no_grad_saves_nothing(monkeypatch):
    seen = _spy_saves(monkeypatch)
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(128, 2, gate=True, seed=51)
    leaves = tuple(t.detach().requires_grad_(True) for t in (q, k, v, g, beta, a_log, dt_bias))

    def call():
        return kda_layer.kimi_delta_attention(*leaves[:5], A_log=leaves[5], dt_bias=leaves[6], lower_bound=-1.0)

    with torch.no_grad():
        o = call()
    assert o.shape == (128, 2, 128)
    call()
    assert seen == [(False, False, False), (False, True, True)]


# --------------------------------------------------------------------------- chunk_kda
def test_chunk_kda_shapes():
    b, t, h = 2, 64, 2
    x = _fla_inputs(b, t, h, seed=52)
    o, ht = kda_layer.chunk_kda(x["q"], x["k"], x["v"], x["g"], x["beta"], **_k3_kwargs(x))
    assert o.shape == (b, t, h, 128) and o.dtype == BF16 and o.device.type == "cuda"
    assert ht is None


def test_chunk_kda_layout_adapter():
    # B = 1 is bit-identical to kimi_delta_attention on the packed THD tensors.
    x = _fla_inputs(1, 128, 2, seed=53)
    o, _ = kda_layer.chunk_kda(x["q"], x["k"], x["v"], x["g"], x["beta"], **_k3_kwargs(x))
    packed = kda_layer.kimi_delta_attention(
        x["q"][0],
        x["k"][0],
        x["v"][0],
        x["g"][0],
        x["beta"][0],
        A_log=x["A_log"],
        dt_bias=x["dt_bias"],
        lower_bound=-5.0,
        use_qk_l2norm_in_kernel=True,
    )
    assert torch.equal(o[0], packed)


def test_chunk_kda_state_ports():
    x = _fla_inputs(1, 128, 2, seed=54)
    h0 = _rand((1, 2, 128, 128), F32, 55) * 0.1
    o, ht = kda_layer.chunk_kda(
        x["q"], x["k"], x["v"], x["g"], x["beta"], initial_state=h0, output_final_state=True, **_k3_kwargs(x)
    )
    assert o.shape == (1, 128, 2, 128) and ht.shape == (1, 2, 128, 128) and ht.dtype == F32
    o_v_first, ht_v_first = kda_layer.chunk_kda(
        x["q"],
        x["k"],
        x["v"],
        x["g"],
        x["beta"],
        initial_state=h0.transpose(-1, -2),
        output_final_state=True,
        transpose_state_layout=True,
        **_k3_kwargs(x),
    )
    assert ht_v_first.shape == (1, 2, 128, 128)
    assert torch.equal(o_v_first, o)  # the transposed state carries the same values


def test_chunk_kda_b_greater_than_one_packs_sequences():
    x = _fla_inputs(2, 64, 2, seed=56)
    o, ht = kda_layer.chunk_kda(x["q"], x["k"], x["v"], x["g"], x["beta"], use_qk_l2norm_in_kernel=False)
    assert o.shape == (2, 64, 2, 128) and ht is None  # B > 1 becomes B packed sequences of T tokens


def test_chunk_kda_beta_sigmoid():
    x = _fla_inputs(1, 64, 2, seed=57)
    for kwargs in (dict(use_beta_sigmoid_in_kernel=True), dict(use_beta_sigmoid_in_kernel=True, allow_neg_eigval=True)):
        o, ht = kda_layer.chunk_kda(x["q"], x["k"], x["v"], x["g"], x["beta"], use_qk_l2norm_in_kernel=False, **kwargs)
        assert o.shape == (1, 64, 2, 128) and ht is None


def test_chunk_kda_ignores_fla_tuning_knobs():
    x = _fla_inputs(1, 64, 2, seed=58)
    o, ht = kda_layer.chunk_kda(
        x["q"],
        x["k"],
        x["v"],
        x["g"],
        x["beta"],
        chunk_size=32,
        cu_seqlens_cpu=torch.zeros(2, dtype=torch.int32),
        **_k3_kwargs(x),
    )
    assert o.shape == (1, 64, 2, 128) and ht is None


def test_chunk_kda_rejects_bad_arguments():
    x = _fla_inputs(1, 64, 2, seed=59)
    k3 = _k3_kwargs(x)
    args = (x["q"], x["k"], x["v"], x["g"], x["beta"])
    with pytest.raises(ValueError, match="expected"):
        kda_layer.chunk_kda(x["q"][0], *args[1:], **k3)
    x_b2 = _fla_inputs(2, 64, 2, seed=62)
    args_b2 = (x_b2["q"], x_b2["k"], x_b2["v"], x_b2["g"], x_b2["beta"])
    with pytest.raises(ValueError, match="cu_seqlens requires B == 1"):
        kda_layer.chunk_kda(
            *args_b2, cu_seqlens=torch.tensor([0, 64, 128], dtype=torch.int32, device=DEVICE), **_k3_kwargs(x_b2)
        )
    with pytest.raises(NotImplementedError, match="intermediate states"):
        kda_layer.chunk_kda(*args, return_intermediate_states=True, **k3)
    with pytest.raises(ValueError, match="cannot pass both"):
        kda_layer.chunk_kda(*args, state_v_first=True, transpose_state_layout=True, **k3)
    with pytest.raises(TypeError):
        kda_layer.chunk_kda(*args, not_an_fla_argument=1, **k3)


def test_chunk_kda_rejects_bad_gate():
    x = _fla_inputs(1, 64, 2, seed=60)
    args = (x["q"], x["k"], x["v"], x["g"], x["beta"])
    with pytest.raises(ValueError, match="use_gate_in_kernel requires A_log and dt_bias"):
        kda_layer.chunk_kda(*args, use_gate_in_kernel=True, safe_gate=True, lower_bound=-5.0)
    with pytest.raises(NotImplementedError, match="needs lower_bound"):
        kda_layer.chunk_kda(*args, A_log=x["A_log"], dt_bias=x["dt_bias"], use_gate_in_kernel=True)
    with pytest.raises(ValueError, match="require use_gate_in_kernel"):
        kda_layer.chunk_kda(*args, A_log=x["A_log"], dt_bias=x["dt_bias"])


def test_chunk_kda_cp_context_arguments():
    x = _fla_inputs(1, 64, 2, seed=61)
    args = (x["q"], x["k"], x["v"], x["g"], x["beta"])
    stub = type("Cp", (), {"group": None, "cu_seqlens": None, "cu_seqlens_cpu": None})()
    with pytest.raises(ValueError, match="cp_context requires cu_seqlens"):
        kda_layer.chunk_kda(*args, cp_context=stub)
    with pytest.raises(ValueError, match="not supported with cp_context"):
        kda_layer.chunk_kda(*args, cp_context=stub, initial_state=torch.zeros(1, 2, 128, 128, device=DEVICE))
    with pytest.raises(ValueError, match="not supported with cp_context"):
        kda_layer.chunk_kda(*args, cp_context=stub, output_final_state=True)
    # A group-less context falls through to the plain packed call.
    context = type(
        "Cp",
        (),
        {
            "group": None,
            "cu_seqlens": torch.tensor([0, 64], dtype=torch.int32, device=DEVICE),
            "cu_seqlens_cpu": None,
            "layout": "contiguous",
        },
    )()
    o, ht = kda_layer.chunk_kda(*args, cp_context=context, use_qk_l2norm_in_kernel=False)
    assert o.shape == (1, 64, 2, 128) and ht is None


def test_kda_unaligned_slices_stay_on_fast_path(monkeypatch):
    # Contiguous slices with non-16B-aligned base pointers (such as headwise CP2 A_log[2:4],
    # 8B offset) must be cloned to 16B alignment rather than silently falling back from G2 to Generic.
    t, h = 128, 2
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(t, h, gate=True, seed=63)
    cu_aligned = torch.tensor([0, 64, 128], dtype=torch.int32, device=DEVICE)
    d_o = _rand(v.shape, BF16, 64)

    # Build contiguous views whose data_ptr() % 16 != 0 (same values as the aligned tensors).
    a_log_buf = torch.cat([torch.zeros(2, device=DEVICE, dtype=F32), a_log])
    a_log_unaligned = a_log_buf[2:4]
    assert a_log_unaligned.is_contiguous() and (a_log_unaligned.data_ptr() & 15) == 8

    beta_buf = torch.cat([torch.zeros((1, h), device=DEVICE, dtype=F32), beta], dim=0)
    beta_unaligned = beta_buf[1:]
    assert beta_unaligned.is_contiguous() and (beta_unaligned.data_ptr() & 15) == 8

    cu_buf = torch.cat([torch.tensor([99], dtype=torch.int32, device=DEVICE), cu_aligned])
    cu_unaligned = cu_buf[1:]
    assert cu_unaligned.is_contiguous() and (cu_unaligned.data_ptr() & 15) == 4

    workspaces = []
    real_fwd = kda_layer._kda_forward

    def spy_fwd(*args, **kwargs):
        out = real_fwd(*args, **kwargs)
        workspaces.append(out[10])
        return out

    monkeypatch.setattr(kda_layer, "_kda_forward", spy_fwd)

    leaves_a = tuple(x.detach().requires_grad_(True) for x in (q, k, v, g, beta, a_log, dt_bias))
    o_a = kda_layer.kimi_delta_attention(
        *leaves_a[:5], A_log=leaves_a[5], dt_bias=leaves_a[6], cu_seqlens=cu_aligned, lower_bound=-5.0
    )
    o_a.backward(d_o)

    leaves_u = (
        q.detach().requires_grad_(True),
        k.detach().requires_grad_(True),
        v.detach().requires_grad_(True),
        g.detach().requires_grad_(True),
        beta_unaligned.detach().requires_grad_(True),
        a_log_unaligned.detach().requires_grad_(True),
        dt_bias.detach().requires_grad_(True),
    )
    o_u = kda_layer.kimi_delta_attention(
        *leaves_u[:5], A_log=leaves_u[5], dt_bias=leaves_u[6], cu_seqlens=cu_unaligned, lower_bound=-5.0
    )
    o_u.backward(d_o)

    assert torch.equal(o_a, o_u)
    for la, lu in zip(leaves_a, leaves_u):
        assert torch.equal(la.grad, lu.grad)
    # G2 allocates a non-empty workspace whereas Generic allocates none (None): both must select the same path.
    assert len(workspaces) == 2
    assert (workspaces[0] is not None) == (workspaces[1] is not None)
    if workspaces[0] is not None:
        assert workspaces[0].numel() == workspaces[1].numel()


@pytest.mark.parametrize(("k_dim", "v_dim"), [(32, 32), (64, 64), (32, 64)], ids=["32x32", "64x64", "32x64"])
def test_chunk_kda_small_head_dims(k_dim, v_dim):
    # Small head dimensions (such as Megatron-LM head_dim=32 tests) run end-to-end via chunk_kda
    # including gate_in_kernel, l2norm, packed empty sequences, and state_v_first.
    t, h = 96, 2
    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(t, h, k=k_dim, v=v_dim, gate=True, seed=65 + k_dim + v_dim)
    cu = torch.tensor([0, 0, 32, 32, 96], dtype=torch.int32, device=DEVICE)
    h0 = _rand((4, h, k_dim, v_dim), F32, 70) * 0.1

    leaves = tuple(x.detach().requires_grad_(True) for x in (q, k, v, g, beta, a_log, dt_bias, h0))
    o, ht = kda_layer.chunk_kda(
        leaves[0].unsqueeze(0),
        leaves[1].unsqueeze(0),
        leaves[2].unsqueeze(0),
        leaves[3].unsqueeze(0),
        leaves[4].unsqueeze(0),
        initial_state=leaves[7].transpose(-1, -2),
        output_final_state=True,
        state_v_first=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        safe_gate=True,
        lower_bound=-5.0,
        cu_seqlens=cu,
        A_log=leaves[5],
        dt_bias=leaves[6].reshape(-1),
    )
    assert o.shape == (1, t, h, v_dim) and o.dtype == BF16
    assert ht.shape == (4, h, v_dim, k_dim) and ht.dtype == F32
    d_o = _rand(o.shape, BF16, 71)
    d_ht = _rand(ht.shape, F32, 72) * 0.1
    torch.autograd.backward((o, ht), (d_o, d_ht))
    assert all(leaf.grad is not None and leaf.grad.shape == leaf.shape for leaf in leaves)

    ref_leaves = tuple(
        x.detach().to(torch.float64).requires_grad_(True) for x in (q, k, v, g, beta, a_log, dt_bias, h0)
    )
    ref_o, ref_ht = kda_layer.kda_reference(
        *ref_leaves[:5],
        cu_seqlens=cu,
        A_log=ref_leaves[5],
        dt_bias=ref_leaves[6],
        lower_bound=-5.0,
        use_qk_l2norm_in_kernel=True,
        dtype=torch.float64,
        initial_state=ref_leaves[7],
        output_final_state=True,
    )
    torch.autograd.backward((ref_o, ref_ht), (d_o[0].to(torch.float64), d_ht.transpose(-1, -2).to(torch.float64)))
    assert torch.allclose(o[0].float(), ref_o.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(ht.transpose(-1, -2), ref_ht.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(leaves[7].grad, ref_leaves[7].grad.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("policy", [None, True], ids=["auto", "disable_recompute=True"])
def test_cp_saved_set_skipped_off_square128(monkeypatch, policy):
    # _KdaCpFunction must disable save_h / keep_state for K, V != 128 just like _KdaFunction,
    # otherwise the C++ SDK rejects h / state on small head_dim CP calls.
    import torch.distributed as dist

    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "all_gather_into_tensor", lambda out, inp, group=None: out.copy_(inp.unsqueeze(0)))

    seen = []
    real_fwd = kda_layer._kda_forward

    def spy_fwd(*args, **kwargs):
        if kwargs.get("cp_phase") == 3:
            seen.append((kwargs.get("keep_state", False), kwargs.get("save_h", False)))
        return real_fwd(*args, **kwargs)

    monkeypatch.setattr(kda_layer, "_kda_forward", spy_fwd)

    q, k, v, g, beta, a_log, dt_bias = _kda_inputs(64, 2, k=32, v=32, gate=True, seed=75)
    leaves = tuple(x.detach().requires_grad_(True) for x in (q, k, v, g, beta, a_log, dt_bias))
    cp = type(
        "Cp",
        (),
        {
            "group": object(),
            "cu_seqlens": torch.tensor([0, 64], dtype=torch.int32, device=DEVICE),
            "cu_seqlens_cpu": None,
            "layout": "contiguous",
            "is_first_rank": True,
            "is_last_rank": True,
            "pre_num_ranks": 0,
            "post_num_ranks": 0,
        },
    )()
    o, ht = kda_layer.chunk_kda(
        leaves[0].unsqueeze(0),
        leaves[1].unsqueeze(0),
        leaves[2].unsqueeze(0),
        leaves[3].unsqueeze(0),
        leaves[4].unsqueeze(0),
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        safe_gate=True,
        lower_bound=-5.0,
        disable_recompute=policy,
        cp_context=cp,
        A_log=leaves[5],
        dt_bias=leaves[6].reshape(-1),
    )
    assert o.shape == (1, 64, 2, 32) and ht is None
    o.float().sum().backward()
    assert all(leaf.grad is not None and leaf.grad.shape == leaf.shape for leaf in leaves)
    assert seen == [(False, False)]
