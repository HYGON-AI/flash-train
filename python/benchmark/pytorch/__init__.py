# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The torch binding's benchmarks: the best Primitive of each operator's Plan on the shapes of the model configurations each operator declares.

The torch binding runs the Plan's best Primitive, the one after the generic implementation when the Plan holds
another, else the generic one; the finds stay on, so a Plan holds what the selection found. Every operator
declares its arguments, its call and its shape suites in a group's module; ``python -m benchmark.pytorch run
--op kda`` measures them and writes the results as JSON.
"""
