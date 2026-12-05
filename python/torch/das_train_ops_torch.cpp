// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <pybind11/pybind11.h>

namespace py = pybind11;

void bindMoe(py::module_& module);

PYBIND11_MODULE(das_train_ops_torch, m) {
    m.doc() = "das-train-ops PyTorch bindings";
    bindMoe(m);
}
