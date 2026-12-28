# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The timing of one call: the host's launch cost, the kernel's time, and the whole of a call."""

import time

import torch


def measure(call, warmup=10, iters=50):
    """Times ``call`` on torch's current stream and returns the milliseconds of its three parts.

    The calls first go back to back, the stream never waiting on the host: the wall time of one is what
    launching it costs there. Then every call is followed by a synchronization: the wall time of one is the
    whole of a call, and what it adds to the launch is the kernel's time. ``warmup`` calls precede both.
    """
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(iters):
        call()
    launch_ms = (time.perf_counter() - start) * 1e3 / iters
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(iters):
        call()
        torch.cuda.synchronize()
    total_ms = (time.perf_counter() - start) * 1e3 / iters
    return {
        "launch_ms": round(launch_ms, 6),
        "kernel_ms": round(max(total_ms - launch_ms, 0.0), 6),
        "total_ms": round(total_ms, 6),
        "iters": iters,
    }
