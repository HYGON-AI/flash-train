# flash-train SDK 开发规范与契约

本文规定 `library/` 下 C SDK 的结构和各部分的契约，所有开发者和 Agent 共同遵守。IndexerFwd 是范例：Problem、注册、选优和 Plan 在 `library/src/dsa/indexer_fwd.cpp`，各实现的 `.hpp` 在 `library/src/include/flash_train/dsa/indexer_fwd/`，`.cpp` 和 `.hip` 在 `library/src/dsa/indexer_fwd/`。其他算子照此实现。

代码风格、头文件声明和提交约定见仓库根的 [CONTRIBUTING.md](https://github.com/HYGON-AI/flash-train/blob/develop/CONTRIBUTING.md)；本文只写注释规则。

## 1. 一个算子的组成

C API 的参数构造出 Problem；每个实现按名字注册；选优从注册表里挑出适用的实现；Plan 持有 Generic 和选出的实现。

| 位置 | 负责什么 | 典型内容 |
| --- | --- | --- |
| Problem | 算法原理的限制和算子契约 | 形状之间、类型之间的关系，memory 非空 |
| Primitive 的 `isApplicable` | 本实现的限制 | 设备架构、对齐方式、tile 覆盖、结果是否确定 |
| `findHandSelectedPrims` | 选优 | 按数据类型和形状给出候选 |
| Primitive 的 `execute` | 启动 kernel | 填参数、选模板参数、启动一个或多个 kernel |

算子之间共用的代码：`FTRAIN_DSA_SUPPORTED_DEVICE` 和 `supportsArchitecture` 在 `library/src/include/flash_train/dsa/mmac_device.hpp`；多个算子共用的 wide kernel 在 `library/src/include/flash_train/dsa/dense_indexer_score/fp32_dense_indexer_score.{hpp,hip}`，函数在 `ftrain::dsa` 里，用到的算子 include 它。稀疏 indexer 反向（IndexerBwdSparse）四个数据类型的有序实现 OrderedHash、OrderedSorted 共用基类 `IndexerBwdSparseOrderedBase` 和有序 kernel，两者在 `library/src/dsa/indexer_bwd_sparse/bf16_indexer_bwd_sparse.{hpp,cpp,hip}`，FP16、FP32、Mixed 的 `.hip` include 这个头。

## 2. Problem 契约

1. 一次调用对应一个 Problem，由 C API 的参数构造。
2. 构造时把参数检查做完：参数不一致抛 `FTRAIN_STATUS_INVALID_ARGUMENT`，字节大小溢出抛 `FTRAIN_STATUS_OVERFLOW`。Problem 构造成功，参数就是合法的。
3. Problem 里只写与具体实现无关的约束；实现特有的限制不写在这里。
4. 实现只通过 getter 读 Problem。getter 的全体就是实现的“支持清单”，实现不回去读 C API 的原始参数。
5. Problem 携带 Device（架构、每个 block 的共享内存、每个 CU 的共享内存、网格第一维的最大 block 数）和 Restrictions（进程级开关）。实现判断是否适用时只用这两样，不自己查 HIP，也不自己读环境变量。

## 3. Primitive 契约

1. `isApplicable(problem)` 只回答“本实现是否支持这个问题域”。返回 true 的实现必须能被 `execute` 正确执行。
2. `execute(workspace, workspace_bytes, stream)` 只负责启动 kernel。
   - 可以启动多个 kernel。
   - 按参数决定启动哪个 kernel、填 kernel 的参数或模板参数，都不算选优。
   - 选优指在都能胜任的实现之间按偏好挑一个，不在这里做。
3. `getRequiredWorkspaceBytes()` 是 `execute` 需要的字节数。调用方保证 workspace 至少有这么多字节，非零时指针非空。不保证对齐，需要特殊对齐的实现自己在 workspace 里处理。
4. `getName()` 在算子内唯一。
5. `execute` 只入队、不同步。调用方保证 Primitive、张量内存和 workspace 在异步工作完成前有效；同一个 Primitive 的并发 `execute` 由调用方同步。

## 4. 选优

1. 每个实现（Generic 除外）按名字注册到 `all_prims`。重名在程序启动时以 `FTRAIN_STATUS_INTERNAL_ERROR` 结束。
2. `findHandSelectedPrims` 用算子的 finder 给出候选（如 IndexerFwd 的 `IndexerFwdRegistrationOrderFinder::findCandidates`）：按 q、k、w 的数据类型选一条链路，BF16 链路再按形状定首选，首选在前。它返回候选里适用的实现，顺序即候选顺序。
3. 候选里没有适用的实现时，`findApplicablePrims` 列出全部适用的实现。
4. Plan 的第 0 个固定是 Generic，其后是选出的实现，顺序即偏好顺序。Plan 里没有空指针。
5. 每个算子有一个 Generic 实现。它不注册，必须支持 Problem 接受的任何问题；Plan 构造时检查这一点，不支持时抛 `FTRAIN_STATUS_UNSUPPORTED`。

## 5. 开关

开关是环境变量，进程内读一次，取值规则见 `library/include/flash_train/env.h`。

- `FTRAIN_FORCE_DETERMINISTIC`：只约束 kernel 里有原子加等不确定操作的实现。打开时这些实现的 `isApplicable` 返回 false；没有这类操作的实现不受影响。一个 Primitive 里确定和不确定的路径都有时（如 `MixedFp32IndexerFwd`），打开后只有确定的路径适用。
- `FTRAIN_SKIP_FINDS`：Plan 不做选优，Generic 之后列出全部适用的实现。
- `FTRAIN_LOW_MEMORY_WORKSPACE`：workspace 规模的偏好。一个 Primitive 里有大小两种 workspace 调度时（如 `Bf16SparseAttnBwd`），打开后选小的那种；没有两种调度的实现不受影响。
- 新增影响“实现能否被选中”的开关时，逐个实现检查它的 `isApplicable`。

## 6. 参数检查

1. 检查写在真正使用参数的地方，不写在只负责传递的地方。
2. 只把参数原样往下传不算使用；解引用它、读它的内容或属性、拿它参与运算才算。
3. 同一条约束只在一处检查，下层检查过的上层不再重复。例如 Problem 已保证每个张量的 memory 非空，各实现的 `isApplicable` 就不再判空。

## 7. 注释

- 不给显而易见的逻辑写注释。
- 不写思考或决策过程。
- 不写代码已直接呈现的事实，如文件布局。
- 不解释语法或机制。
- 被否决的方案不注释、不落盘。

## 8. 代码量

- 控制代码量：代码多了，难以维护和审计。
- 精简要谨慎。太深的继承、太长的调用流和路径，都会影响可理解性和可维护性；抽象层次越高，越不容易适应新需求或需求变更。
- 不为了简洁精炼放弃可读性、可理解性和可维护性。

## 9. 编译

SDK 的根是 `library/CMakeLists.txt`，构建目录放在项目根：`cmake -S library -B build && cmake --build build`。它默认找 DTK 的 aicc 作 HIP 编译器、aillvm 的 `clang++` 作 C++ 编译器（`CMAKE_HIP_COMPILER`、`CMAKE_CXX_COMPILER` 可另行指定）；`FTRAIN_HCU_ARCHS`（默认 `gfx936;gfx938;gfx946`，DTK 26.10 没有 gfx946 的设备库，在其上要指定 `gfx936;gfx938`）是 `gfx936/`、`gfx938/` 目录之外的源码的架构，这两个目录下的内核各编自己的架构。选项：`FTRAIN_BUILD_SHARED_LIBS`（默认 ON）、`FTRAIN_INSTALL`（顶层默认 ON）、`FTRAIN_BUILD_TESTS`（默认 OFF）。

顶层构建时构建目录本身就是一个 CMake 包：接入方 `find_package(flash_train CONFIG)`，以构建目录（`build/`）或 `cmake --install` 的前缀作 `CMAKE_PREFIX_PATH`，链接 `flash_train::flash_train`。对外头文件只有 `library/include/flash_train/` 下的 `.h`；`library/src/include/` 是 SDK 内部的，不安装，接入方不得引用。

脱离 CMake 单独编译各 `.hip` 时，`library/src/dsa/sparse_attn_bwd/bf16_sparse_attn_bwd.hip` 必须带寄存器分配选项，否则后端在该文件的 inline assembly 上报 `inline assembly requires more registers than available`；CMakeLists.txt 已按源文件带上：

- aicc：`-mllvm -enable-num-vgprs-768=true -mllvm -max-vgprs=256`；gfx938 再加 `-mllvm -lcr-max-depth=1 -mllvm -exhaustive-register-search=false`。
- hipcc：`-mllvm -enable-num-vgprs-512=true`。

GDN、GDN2 的 gfx938 设备代码（`library/src/gdn/gfx938/`、`library/src/gdn2/gfx938/`）用到 gfx938 的 mmop2 指令：aicc 默认打开；hipcc 要带 `-Xclang -target-feature -Xclang +mmop2-insts`。host 源里引用这两个目录下的内核头文件，CMakeLists.txt 已加 `-I library/src/gdn -I library/src/gdn2`，单独编译时要自己带。`library/src/gdn/gfx936/` 是 gfx936 的同名实现，只做过编译检查（aicc `--offload-arch=gfx936`），没有 gfx936 机器可跑。

KDA 的 G2 设备代码 `library/src/kda/g2_kernels.hip`（含 `g2/` 下的内核）是 gfx936 与 gfx938 共用的一份源码。在 gfx938 上它需要编译器提供 gfx938 的原生 MMAC 内建函数（`__builtin_hcu_mmac_*_lit_lts`，DTK 26.10 起有）：更老的 DTK 会把 gfx938 的分支编成 trap，运行时探针 `g2_kernels_usable` 随即让 G2 在该设备上不适用，只剩 Generic。

## 10. 测试与 benchmark

- `library/tests/` 是各算子的精度验收测试（googletest）：`cmake -S library -B build -DFTRAIN_BUILD_TESTS=ON` 后 `ctest --test-dir build`。每个 `_test.cpp` 一个可执行文件、一个 ctest 用例，按 `dsa`、`mhc`、`gdn`、`kda` 分组，串行跑。
- 公共支撑在 `library/tests/support/`。`checkPlan` 在 `FTRAIN_SKIP_FINDS=1` 下逐个跑 Plan 里的 Primitive：Generic（下标 0）对宿主参考，其余对 Generic 的输出；每次运行前清空输出与 workspace，运行后查 workspace 守卫。反向的用例带一个 prepare 步骤：先跑前向 Plan 里同下标的 Primitive 写出保存张量，反向再读，`h`、`state` 不透明，只有写它的实现能读。`Tolerance` 的 `normalized` 是对输出最大幅值的预算，GDN 与 KDA 的 G2 对 Generic 用它；不透明的输出（KDA 前向的 `h`、`state`）只判 Generic。
- python 层只测接口与边界（`python/tests/pytorch`，`ctest --test-dir build-python`）。benchmark 在 `python/benchmark/pytorch`：装好包后从项目根运行 `PYTHONPATH=python python -m benchmark.pytorch list`、`PYTHONPATH=python python -m benchmark.pytorch run --op <算子名>`（在 `python/` 下运行时源码目录会遮蔽已安装的包）。构建见 `python/CMakeLists.txt` 和 `python/pyproject.toml`。
