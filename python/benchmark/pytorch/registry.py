# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The operators' benchmark registry: each declares its arguments, its call, its shape suites and, where the
layer has one, a PyTorch baseline built on the same arguments."""

_REGISTRY = {}


def register(defn):
    """Registers an operator's definition under its name; the definition is returned for the module's use."""
    _REGISTRY[defn["name"]] = defn
    return defn


def get_op(name):
    if name not in _REGISTRY:
        raise SystemExit(f"unknown op: {name} (available: {', '.join(sorted(_REGISTRY))})")
    return _REGISTRY[name]


def registry():
    return dict(_REGISTRY)


# The definitions import the registry's functions: they come after them.
from . import dsa, gdn, kda, mhc  # noqa: E402,F401
