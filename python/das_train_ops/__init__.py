# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""das-train-ops python package: operator bindings for training workloads."""

import importlib
import typing


def __getattr__(name: str) -> typing.Any:
    # `from . import pytorch` here would probe this attribute through the
    # import machinery's hasattr check and recurse forever.
    if name == "pytorch":
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["pytorch"]
