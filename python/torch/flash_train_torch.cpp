// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <pybind11/pybind11.h>

namespace py = pybind11;

void bindMoe(py::module_& module);

PYBIND11_MODULE(flash_train_torch, m) {
    m.doc()         = "flash-train PyTorch bindings";
    py::module_ moe = m.def_submodule("moe", "MoE experts");
    bindMoe(moe);
}
