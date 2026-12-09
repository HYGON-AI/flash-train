# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""das-train-ops PyTorch bindings."""

import ctypes
import os
import sys

import torch

_package_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if sys.platform == "linux":
    _native_library = os.path.join(_package_root, "libdas_train_ops.so")
    if os.path.exists(_native_library):
        ctypes.CDLL(_native_library)
else:
    raise RuntimeError(
        f"das_train_ops.pytorch loads libdas_train_ops on Linux only, not on {sys.platform}; "
        "add the loading rule for this platform in das_train_ops/pytorch/__init__.py"
    )

from .das_train_ops_torch import TensorLayout
from .das_train_ops_torch import AGDispatchGroupGemm, GroupGemmCombineRS, A2ADispatchGroupGemm, GroupGemmCombineRSA2A

