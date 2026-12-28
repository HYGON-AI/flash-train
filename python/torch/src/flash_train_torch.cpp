// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <pybind11/pybind11.h>

namespace py = pybind11;

void bindDSA(py::module_& module);
void bindGDN(py::module_& module);
void bindKDA(py::module_& module);
void bindMHC(py::module_& module);

PYBIND11_MODULE(flash_train_torch, m) {
    m.doc() = "flash-train PyTorch bindings";
    bindDSA(m);
    bindGDN(m);
    bindKDA(m);
    bindMHC(m);
}
