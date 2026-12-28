# 参与贡献

欢迎以任何形式参与 flash-train：请求支持新算子、报告问题、提交代码。

## 请求支持新算子

使用[新算子请求 issue 模板](.github/ISSUE_TEMPLATE/new-operator-request.yml)提交，附上算子名称、来源模型/论文与参考实现链接。新算子的支持优先级参考社区需求热度。

## 报告问题

使用 [Bug 报告 issue 模板](.github/ISSUE_TEMPLATE/bug-report.yml)提交，请附最小复现步骤与环境信息（DTK 版本、卡型、库版本）。

## 提交代码

### 开发环境

- HCU 环境：DTK（含 HIP 工具链与 aicc）与 HCU 卡
- CMake ≥ 3.29、Ninja
- Python ≥ 3.10 与 HCU 版 PyTorch（构建 PyTorch 绑定）

### 构建与测试

```bash
# C SDK 与精度验收测试
cmake -S library -B build -DFTRAIN_BUILD_TESTS=ON
cmake --build build
ctest --test-dir build

# PyTorch 绑定：从兄弟目录 build/ 找到 SDK；ctest 跑接口与边界测试
cmake -S python -B build-python
cmake --build build-python
ctest --test-dir build-python

# 一条命令构建 SDK 并打 wheel（--build-tests 同时编译 SDK 的测试）
PYTHON=python3 bash build_wheel.sh --build-tests
```

SDK 的默认 HIP 编译器是 DTK 的 aicc；架构用 `FTRAIN_HCU_ARCHS` 指定，默认 `gfx936;gfx938;gfx946`（DTK 26.10 没有 gfx946 的设备库，要指定 `gfx936;gfx938`）。其他安装位置的 SDK 用 `FTRAIN_ROOT`、`CMAKE_PREFIX_PATH` 或 `flash_train_DIR` 指给绑定层。基准工具在 `python/benchmark/pytorch`，测试与基准的约定见[开发指南](library/docs/development.md)第 10 节。

### 分支与 PR 流程

- 从 `develop` 拉取特性分支；
- PR 目标分支为 `develop`，所有 CI 检查通过后合入；
- HCU CI 由协作者审查当前提交并添加 `ready-hcu` 后启动。推送新提交后，需重新审查、移除旧标签并再次添加；
- 提交信息遵循 `type(scope): subject` 约定式格式（`feat` / `fix` / `docs` / `refactor` / `ci` / `test` 等）。

### 代码规范

- 新建源码文件顶部加两行声明（C/C++ 用 `//`，CMake/Python 用 `#`；markdown 等不加）：

  ```
  // Copyright (c) 2026 Hygon Information Technology Co., Ltd.
  // SPDX-License-Identifier: Apache-2.0
  ```

- 平台名统一使用 HCU；
- 提交前对改动文件运行 clang-format（配置见仓库根 `.clang-format`）；Python 代码用 ruff 格式化和检查（配置见仓库根 `ruff.toml`），只对 `python/` 运行；
- 头文件包含分组：C++ 标准库块在前，项目头按依赖层次从低到高排列，文件自己的头放在项目头块最后。

### 测试要求

新算子与新实现需同时提供：

- **SDK 的精度验收测试**（`library/tests/`）：Generic 实现对宿主参考，其余实现对 Generic 的输出，形状与精度标准与同目录的测试一致；
- **python 层的接口与边界测试**（`python/tests/pytorch`）：参数检查、设备与布局要求、autograd 的返回与梯度。

### 新算子接入指引

算子的组成、Problem 与 Primitive 的契约见[开发指南](library/docs/development.md)。
