# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Tests of the GDN / GDN2 torch binding and the chunk_gated_delta_rule / chunk_gdn2 layer: output shapes, dtypes, defaults, autograd and rejected inputs."""

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from flash_train.flash_train_torch.gdn import gdn2_backward, gdn2_forward, gdn_backward, gdn_forward
from flash_train.pytorch import gdn as gdn_layer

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


def _gdn_inputs(dtype=BF16, b=2, s=8, h=2, hv=4, k=16, v=32, seed=0):
    """q, k [B, S, H, K]; v [B, S, HV, V]; g [B, S, HV] <= 0; beta [B, S, HV] in (0, 1)."""
    q, k = _rand((b, s, h, k), dtype, seed) * 0.25, _rand((b, s, h, k), dtype, seed + 1) * 0.25
    v = _rand((b, s, hv, v), dtype, seed + 2)
    g = _rand((b, s, hv), F32, seed + 3) * 0.25 - 0.5
    beta = (_rand((b, s, hv), F32, seed + 4) + 1) * 0.5
    return q, k, v, g, beta


def _gdn2_inputs(dtype=BF16, b=2, s=8, h=2, hv=4, k=16, v=32, seed=0):
    """q, k [B, S, H, K]; v [B, S, HV, V]; g [B, S, HV, K] <= 0; b in (0, 1); w in (0, 1)."""
    q = _rand((b, s, h, k), dtype, seed) * 0.25
    kt = _rand((b, s, h, k), dtype, seed + 1) * 0.25
    vt = _rand((b, s, hv, v), dtype, seed + 2)
    g = _rand((b, s, hv, k), F32, seed + 3) * 0.25 - 0.5
    b_ = (_rand((b, s, hv, k), F32, seed + 4) + 1) * 0.5
    w_ = (_rand((b, s, hv, v), F32, seed + 5) + 1) * 0.5
    return q, kt, vt, g, b_, w_


def _states(b, hv, k, v, seed=100):
    return _rand((b, hv, k, v), F32, seed) * 0.25


# --------------------------------------------------------------------------- the binding
@pytest.mark.parametrize("dtype", [F32, BF16], ids=["fp32", "bf16"])
def test_gdn_forward_outputs(dtype):
    q, k, v, g, beta = _gdn_inputs(dtype)
    scale = 0.125
    out, ht = gdn_forward(q=q, k=k, v=v, g=g, beta=beta, scale=scale)
    assert out.shape == v.shape and out.dtype == q.dtype and out.device.type == "cuda"
    assert ht is None
    out, ht = gdn_forward(q=q, k=k, v=v, g=g, beta=beta, scale=scale, output_final_state=True)
    assert ht.shape == (q.shape[0], v.shape[2], q.shape[3], v.shape[3]) and ht.dtype == F32


@pytest.mark.parametrize("dtype", [F32, BF16], ids=["fp32", "bf16"])
def test_gdn_forward_default_scale(dtype):
    # scale omitted: the binding's default 1 / sqrt(K).
    q, k, v, g, beta = _gdn_inputs(dtype)
    out, ht = gdn_forward(q=q, k=k, v=v, g=g, beta=beta)
    assert out.shape == v.shape and ht is None


@pytest.mark.parametrize("dtype", [F32, BF16], ids=["fp32", "bf16"])
def test_gdn_forward_with_states(dtype):
    q, k, v, g, beta = _gdn_inputs(dtype)
    h0 = _states(2, 4, 16, 32)
    out, ht = gdn_forward(q=q, k=k, v=v, g=g, beta=beta, initial_state=h0)
    assert out.shape == v.shape
    assert ht is None  # the final state comes only when asked for
    out, ht = gdn_forward(q=q, k=k, v=v, g=g, beta=beta, initial_state=h0, output_final_state=True)
    assert ht.shape == h0.shape and ht.dtype == F32


@pytest.mark.parametrize("dtype", [F32, BF16], ids=["fp32", "bf16"])
def test_gdn_backward_outputs(dtype):
    q, k, v, g, beta = _gdn_inputs(dtype)
    do = _rand(v.shape, dtype, 101)
    grads = gdn_backward(q=q, k=k, v=v, g=g, beta=beta, do=do, scale=0.125)
    assert len(grads) == 6 and grads[5] is None  # dh0 comes only with need_dh0
    for grad, source in zip(grads, (q, k, v, g, beta)):
        assert grad.shape == source.shape and grad.dtype == source.dtype
    h0, dht = _states(2, 4, 16, 32), _states(2, 4, 16, 32, seed=102)
    dq, dk, dv, dg, dbeta, dh0 = gdn_backward(
        q=q, k=k, v=v, g=g, beta=beta, do=do, scale=0.125, h0=h0, dht=dht, need_dh0=True
    )
    assert dh0.shape == h0.shape and dh0.dtype == F32


@pytest.mark.parametrize("dtype", [F32, BF16], ids=["fp32", "bf16"])
def test_gdn2_forward_backward_outputs(dtype):
    q, k, v, g, b_, w_ = _gdn2_inputs(dtype)
    out = gdn2_forward(q=q, k=k, v=v, g=g, b=b_, w=w_, scale=0.125)
    assert out.shape == v.shape and out.dtype == q.dtype
    do = _rand(v.shape, dtype, 103)
    dq, dk, dv, dg, db, dw = gdn2_backward(q=q, k=k, v=v, g=g, b=b_, w=w_, do=do, scale=0.125)
    for grad, source, expected_dtype in zip(
        (dq, dk, dv, dg, db, dw), (q, k, v, g, b_, w_), (q.dtype, k.dtype, v.dtype, g.dtype, q.dtype, q.dtype)
    ):
        assert grad.shape == source.shape and grad.dtype == expected_dtype


def test_gdn2_forward_default_scale():
    q, k, v, g, b_, w_ = _gdn2_inputs()
    out = gdn2_forward(q=q, k=k, v=v, g=g, b=b_, w=w_)
    assert out.shape == v.shape


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan")])
def test_binding_rejects_scale(scale):
    q, k, v, g, beta = _gdn_inputs()
    with pytest.raises(ValueError, match="scale must be finite and positive"):
        gdn_forward(q=q, k=k, v=v, g=g, beta=beta, scale=scale)
    q2, k2, v2, g2, b2, w2 = _gdn2_inputs()
    with pytest.raises(ValueError, match="scale must be finite and positive"):
        gdn2_forward(q=q2, k=k2, v=v2, g=g2, b=b2, w=w2, scale=scale)


def test_binding_rejects_cpu():
    q, k, v, g, beta = _gdn_inputs()
    with pytest.raises(ValueError, match="q must be a tensor on a cuda device"):
        gdn_forward(q=q.cpu(), k=k, v=v, g=g, beta=beta)


def test_binding_rejects_dtypes():
    q, k, v, g, beta = _gdn_inputs()
    with pytest.raises(ValueError, match="unsupported q dtype"):
        gdn_forward(q=q.int(), k=k, v=v, g=g, beta=beta)
    with pytest.raises(ValueError, match="unsupported q dtype"):
        gdn_forward(q=q.to(torch.float64), k=k, v=v, g=g, beta=beta)


def test_binding_rejects_non_contiguous():
    q, k, v, g, beta = _gdn_inputs()
    with pytest.raises(ValueError, match="every operand must be contiguous"):
        gdn_forward(q=q, k=k, v=v[:, :, :, ::2], g=g, beta=beta)


def test_binding_rejects_head_counts():
    # The value heads must be a multiple of the q / k heads.
    q, k, v, g, beta = _gdn_inputs(b=1, s=8, h=2, hv=3)
    with pytest.raises(RuntimeError):
        gdn_forward(q=q, k=k, v=v, g=g, beta=beta)


def test_binding_backward_rejects_do_shape():
    q, k, v, g, beta = _gdn_inputs()
    with pytest.raises(RuntimeError):
        gdn_backward(q=q, k=k, v=v, g=g, beta=beta, do=v[:, :, :, :16].contiguous())


def test_binding_on_side_stream():
    q, k, v, g, beta = _gdn_inputs()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        out, ht = gdn_forward(q=q, k=k, v=v, g=g, beta=beta, output_final_state=True)
        do = _rand(v.shape, BF16, 104)
        grads = gdn_backward(q=q, k=k, v=v, g=g, beta=beta, do=do)
    stream.synchronize()
    assert out.shape == v.shape and ht.shape == (2, 4, 16, 32)
    assert len(grads) == 6 and grads[5] is None


# --------------------------------------------------------------------------- the layer
@pytest.mark.parametrize("dtype", [F32, BF16], ids=["fp32", "bf16"])
def test_chunk_gated_delta_rule_returns(dtype):
    q, k, v, g, beta = _gdn_inputs(dtype)
    out, ht = gdn_layer.chunk_gated_delta_rule(q, k, v, g, beta, scale=0.125)
    assert out.shape == v.shape and out.dtype == dtype and ht is None
    out, ht = gdn_layer.chunk_gated_delta_rule(q, k, v, g, beta, scale=0.125, output_final_state=True)
    assert ht.shape == (2, 4, 16, 32) and ht.dtype == F32


@pytest.mark.parametrize("dtype", [F32, BF16], ids=["fp32", "bf16"])
def test_chunk_gated_delta_rule_gradients(dtype):
    q, k, v, g, beta = (t.detach().requires_grad_(True) for t in _gdn_inputs(dtype))
    h0 = _states(2, 4, 16, 32).requires_grad_(True)
    out, ht = gdn_layer.chunk_gated_delta_rule(q, k, v, g, beta, initial_state=h0, output_final_state=True)
    (out.float().sum() + ht.sum()).backward()
    for tensor in (q, k, v, g, beta, h0):
        assert tensor.grad is not None and tensor.grad.shape == tensor.shape
    assert beta.grad.dtype == beta.dtype
    assert h0.grad.dtype == F32


def test_chunk_gated_delta_rule_grads_only_for_leaves():
    q, k, v, g, beta = _gdn_inputs()
    q = q.detach().requires_grad_(True)
    out, _ = gdn_layer.chunk_gated_delta_rule(q, k, v, g, beta)
    out.float().sum().backward()
    assert q.grad is not None and q.grad.shape == q.shape and q.grad.dtype == q.dtype


def test_chunk_gated_delta_rule_bf16_beta():
    # The layer converts beta to FP32 for the binding; the beta gradient comes back in beta's dtype.
    q, k, v, g, beta = _gdn_inputs()
    beta = beta.detach().to(BF16).requires_grad_(True)
    out, _ = gdn_layer.chunk_gated_delta_rule(q, k, v, g, beta)
    out.float().sum().backward()
    assert beta.grad is not None and beta.grad.shape == beta.shape and beta.grad.dtype == BF16


def test_chunk_gated_delta_rule_fp32_training():
    # FP32 inputs train end to end.
    q, k, v, g, beta = (t.detach().requires_grad_(True) for t in _gdn_inputs(F32))
    out, _ = gdn_layer.chunk_gated_delta_rule(q, k, v, g, beta)
    out.sum().backward()
    assert all(t.grad is not None and t.grad.dtype == t.dtype for t in (q, k, v, g, beta))


def test_chunk_gated_delta_rule_fused_shape():
    # A shape the G2 kernels take: bf16, S a multiple of 64 of at least 512, K = V = 128.
    q, k, v, g, beta = _gdn_inputs(BF16, b=1, s=512, h=2, hv=2, k=128, v=128, seed=110)
    leaves = tuple(t.detach().requires_grad_(True) for t in (q, k, v, g, beta))
    out, ht = gdn_layer.chunk_gated_delta_rule(*leaves, output_final_state=True)
    assert out.shape == v.shape and ht.shape == (1, 2, 128, 128)
    out.float().sum().add(ht.sum()).backward()
    assert all(t.grad is not None and t.grad.dtype == t.dtype for t in leaves)


@pytest.mark.parametrize(
    "option",
    [
        "use_qk_l2norm_in_kernel",
        "use_beta_sigmoid_in_kernel",
        "allow_neg_eigval",
        "state_v_first",
        "cu_seqlens",
        "cu_seqlens_cpu",
        "cp_context",
        "use_gate_in_kernel",
        "A_log",
        "dt_bias",
    ],
)
def test_chunk_gated_delta_rule_rejects_options(option):
    q, k, v, g, beta = _gdn_inputs()
    value = torch.zeros(2, dtype=torch.int32, device=DEVICE) if option.startswith("cu_seqlens") else True
    with pytest.raises(ValueError, match=f"{option} is unsupported"):
        gdn_layer.chunk_gated_delta_rule(q, k, v, g, beta, **{option: value})


def test_chunk_gated_delta_rule_rejects_chunk_size_and_kwargs():
    q, k, v, g, beta = _gdn_inputs()
    with pytest.raises(ValueError, match="chunk_size"):
        gdn_layer.chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=32)
    out, _ = gdn_layer.chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=64)
    assert out.shape == v.shape
    with pytest.raises(TypeError, match="unsupported GDN arguments"):
        gdn_layer.chunk_gated_delta_rule(q, k, v, g, beta, made_up=True)


@pytest.mark.parametrize("dtype", [F32, BF16], ids=["fp32", "bf16"])
def test_chunk_gdn2_returns_and_gradients(dtype):
    q, k, v, g, b_, w_ = (t.detach().requires_grad_(True) for t in _gdn2_inputs(dtype))
    out = gdn_layer.chunk_gdn2(q, k, v, g, b_, w_, scale=0.125)
    assert out.shape == v.shape and out.dtype == dtype
    out.sum().backward()
    for tensor, name in zip((q, k, v, g, b_, w_), ("q", "k", "v", "g", "b", "w")):
        assert tensor.grad is not None and tensor.grad.shape == tensor.shape, name
    assert g.grad.dtype == g.dtype and b_.grad.dtype == b_.dtype and w_.grad.dtype == w_.dtype


def test_chunk_gdn2_bf16_gates():
    # The layer converts g, b and w to FP32 for the binding and hands the gradients back in their dtypes.
    q, k, v, g, b_, w_ = _gdn2_inputs()
    g, b_, w_ = (t.detach().to(BF16).requires_grad_(True) for t in (g, b_, w_))
    out = gdn_layer.chunk_gdn2(q, k, v, g, b_, w_)
    out.float().sum().backward()
    assert g.grad.dtype == BF16 and b_.grad.dtype == BF16 and w_.grad.dtype == BF16


def test_chunk_gdn2_fused_shape():
    q, k, v, g, b_, w_ = _gdn2_inputs(BF16, b=1, s=128, h=2, hv=2, k=128, v=128, seed=111)
    leaves = tuple(t.detach().requires_grad_(True) for t in (q, k, v, g, b_, w_))
    out = gdn_layer.chunk_gdn2(*leaves)
    assert out.shape == v.shape
    out.float().sum().backward()
    assert leaves[0].grad is not None


@pytest.mark.parametrize(
    "option",
    [
        "initial_state",
        "output_final_state",
        "use_qk_l2norm_in_kernel",
        "use_gate_in_kernel",
        "cu_seqlens",
        "cu_seqlens_cpu",
        "safe_gate",
        "lower_bound",
        "disable_recompute",
        "return_intermediate_states",
        "state_v_first",
    ],
)
def test_chunk_gdn2_rejects_options(option):
    q, k, v, g, b_, w_ = _gdn2_inputs()
    if option == "initial_state":
        value = torch.zeros(2, 4, 16, 32, device=DEVICE)
    elif option == "cu_seqlens":
        value = torch.zeros(2, dtype=torch.int32, device=DEVICE)
    elif option == "lower_bound":
        value = -5.0
    else:
        value = True
    with pytest.raises(ValueError, match=f"{option} is unsupported"):
        gdn_layer.chunk_gdn2(q, k, v, g, b_, w_, **{option: value})


def test_chunk_gdn2_rejects_chunk_size_and_kwargs():
    q, k, v, g, b_, w_ = _gdn2_inputs()
    with pytest.raises(ValueError, match="chunk_size"):
        gdn_layer.chunk_gdn2(q, k, v, g, b_, w_, chunk_size=32)
    with pytest.raises(TypeError, match="unsupported GDN2 arguments"):
        gdn_layer.chunk_gdn2(q, k, v, g, b_, w_, made_up=True)


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_gdn_checkpoint(use_reentrant):
    q, k, v, g, beta = _gdn_inputs()
    q, beta = q.detach().requires_grad_(True), beta.detach().requires_grad_(True)

    def run(q_, beta_):
        out, _ = gdn_layer.chunk_gated_delta_rule(q_, k, v, g, beta_)
        return out

    checkpoint(run, q, beta, use_reentrant=use_reentrant).float().sum().backward()
    assert q.grad is not None and q.grad.dtype == q.dtype
    assert beta.grad is not None and beta.grad.dtype == beta.dtype


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_gdn2_checkpoint(use_reentrant):
    args = tuple(t.detach().requires_grad_(True) for t in _gdn2_inputs())

    def run(*values):
        return gdn_layer.chunk_gdn2(*values)

    checkpoint(run, *args, use_reentrant=use_reentrant).float().sum().backward()
    assert all(t.grad is not None and t.grad.dtype == t.dtype for t in args)


def test_layer_on_side_stream():
    q, k, v, g, beta = _gdn_inputs()
    gdn2_inputs = _gdn2_inputs()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        out, ht = gdn_layer.chunk_gated_delta_rule(q, k, v, g, beta, output_final_state=True)
        leaves = tuple(t.detach().requires_grad_(True) for t in gdn2_inputs)
        out2 = gdn_layer.chunk_gdn2(*leaves)
        out2.float().sum().backward()
    stream.synchronize()
    assert out.shape == v.shape and ht.shape == (2, 4, 16, 32)
    assert all(t.grad is not None and t.grad.shape == t.shape for t in leaves)
