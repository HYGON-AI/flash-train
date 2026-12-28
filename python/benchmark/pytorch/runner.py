# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The benchmark run: an operator's shapes, its call and its baseline when it has one, timed alike and written
as JSON (schema ftrain-benchmark/1)."""

import argparse
import importlib.metadata
import json
import os
import time

import torch

from . import timing
from .registry import get_op, registry

SCHEMA = "ftrain-benchmark/1"

TIMING_POLICY = {"warmup": 10, "iters": 50, "kernel": "the synced call less the asynchronous launch"}


def _parse_shapes(text):
    shapes = []
    for part in text.split(","):
        try:
            dims = tuple(int(x) for x in part.strip().lower().split("x"))
        except ValueError:
            raise SystemExit(f"bad shape: {part!r} (expected integers separated by x)") from None
        if not dims or any(d <= 0 for d in dims):
            raise SystemExit(f"bad shape: {part!r} (expected positive dimensions)")
        shapes.append(dims)
    return shapes


def _shape_label(shape):
    return "x".join(str(d) for d in shape)


def _environment():
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    try:
        version = importlib.metadata.version("flash-train")
    except importlib.metadata.PackageNotFoundError:
        version = ""
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device": {"name": torch.cuda.get_device_name(), "arch": getattr(properties, "gcnArchName", "")},
        "torch_version": torch.__version__,
        "wheel_version": version,
    }


def _print_row(row):
    label = _shape_label(row["shape"])
    if "error" in row:
        print(f"{label:>24}  ERROR  {row['error']}")
        return
    measured = row["ftrain"]
    line = (
        f"{label:>24}  launch {measured['launch_ms']:>9.3f} ms   kernel {measured['kernel_ms']:>10.3f} ms"
        f"   whole {measured['total_ms']:>10.3f} ms"
    )
    if "baseline" in row:
        line += f"   baseline {row['baseline']['kernel_ms']:>10.3f} ms   x{row['speedup']:.2f}"
    print(line)


def _measure_shape(op, shape, dtype, warmup, iters):
    """One shape's measurements, the baseline first; the arguments die with the call."""
    args = op["make_args"](shape, dtype)
    row = {}
    if "baseline" in op:
        baseline = timing.measure(lambda: op["baseline"]["call"](args), warmup, iters)
        row["baseline"] = {"name": op["baseline"]["name"], **baseline}
    row["ftrain"] = timing.measure(lambda: op["ftrain"]["call"](args), warmup, iters)
    if "baseline" in row:
        row["speedup"] = round(row["baseline"]["kernel_ms"] / max(row["ftrain"]["kernel_ms"], 1e-9), 3)
    return row


def run(op_name, suite, shapes_text, precision, out_dir, *, warmup, iters):
    op = get_op(op_name)
    if precision is None:
        precision = op["precisions"][0]
    if precision not in op["dtypes"]:
        raise SystemExit(f"unsupported precision: {precision} (available: {', '.join(op['precisions'])})")
    if shapes_text:
        shapes = _parse_shapes(shapes_text)
    elif suite in op["suites"]:
        shapes = list(op["suites"][suite])
    else:
        raise SystemExit(f"unknown suite: {op_name}/{suite} (available: {', '.join(sorted(op['suites']))})")
    dtype = op["dtypes"][precision]

    meta = _environment()
    meta["timing"] = {**TIMING_POLICY, "warmup": warmup, "iters": iters}
    meta["suite"] = "custom" if shapes_text else suite
    print(f"# {op_name} [{precision}]: {op['ftrain']['name']}")
    print(f"# device={meta['device']['name']} arch={meta['device']['arch']} torch={meta['torch_version']}")
    print(f"# shapes={len(shapes)} from {meta['suite']}")

    results = []
    for shape in shapes:
        row = {
            "op": op_name,
            "precision": precision,
            "shape": list(shape),
            "impl": op["ftrain"]["name"],
        }
        try:
            row.update(_measure_shape(op, shape, dtype, warmup, iters))
        except Exception as error:  # one shape's failure does not end the round: it goes into the results
            row["error"] = f"{type(error).__name__}: {error}"
        results.append(row)
        _print_row(row)
        torch.cuda.empty_cache()

    os.makedirs(out_dir, exist_ok=True)
    stamp = meta["timestamp"].split("+")[0].replace("-", "").replace(":", "")
    path = os.path.join(out_dir, f"{op_name}-{precision}-{stamp}.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"schema": SCHEMA, "meta": meta, "results": results}, handle, indent=2)
    print(f"# written: {path}")
    return path


def list_ops():
    for name, op in sorted(registry().items()):
        print(f"{name}: {', '.join(op['precisions'])}; suites:")
        for suite, shapes in op["suites"].items():
            print(f"    {suite}: {', '.join(_shape_label(shape) for shape in shapes)}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="benchmark.pytorch", description="the torch binding's benchmarks")
    commands = parser.add_subparsers(dest="command", required=True)
    run_command = commands.add_parser("run", help="one operator's shapes, timed and written as JSON")
    run_command.add_argument("--op", required=True, help="the operator's name, as list shows")
    run_command.add_argument("--suite", default="standard", help="the shape suite's name (standard by default)")
    run_command.add_argument("--shapes", default=None, help="custom shapes, a comma-separated list like 4096x12")
    run_command.add_argument("--precision", default=None, help="the operator's first precision by default")
    run_command.add_argument("--out", default="results", help="the directory the JSON goes to")
    run_command.add_argument("--warmup", type=int, default=10, help="the calls before either timing")
    run_command.add_argument("--iters", type=int, default=50, help="the calls each timing averages over")
    commands.add_parser("list", help="the operators, their precisions and their shape suites")
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args.op, args.suite, args.shapes, args.precision, args.out, warmup=args.warmup, iters=args.iters)
    else:
        list_ops()


if __name__ == "__main__":
    main()
