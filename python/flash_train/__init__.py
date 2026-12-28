# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""flash-train python package: operator bindings for training workloads."""

import ctypes
import importlib
import os
import sys
import typing

if sys.platform == "linux":
    _native_library = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libflash_train.so")
    if os.path.exists(_native_library):
        ctypes.CDLL(_native_library)
else:
    raise RuntimeError(
        f"flash_train loads libflash_train on Linux only, not on {sys.platform}; "
        "add the loading rule for this platform in flash_train/__init__.py"
    )


def __getattr__(name: str) -> typing.Any:
    # `from . import pytorch` here would probe this attribute through the
    # import machinery's hasattr check and recurse forever.
    if name == "pytorch":
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["pytorch"]
