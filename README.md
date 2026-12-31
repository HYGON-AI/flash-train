# Flash Train

[![CI (HCU)](https://github.com/HYGON-AI/flash-train/actions/workflows/ci.yml/badge.svg)](https://github.com/HYGON-AI/flash-train/actions/workflows/ci.yml)

Flash Train（`flash-train`）是 HCU 上的训练算子库：`library/` 是 C SDK，`python/` 是 PyTorch 绑定。

## 算子目录

| 算子 | 来源 | 状态 | vs PyTorch 组合实现 | 验证/调优卡型 |
|---|---|---|---|---|
| KDA（Kimi Delta Attention，BF16，K=V=128，前向+反向，变长） | Kimi K3 | 可用 | ×216–327（前向+反向，T=4K–32K） | gfx936, gfx938 |
| DSA（稀疏注意力、索引器、Top-K、CSA 与 THD 布局） | DeepSeek V4-Flash | 可用 | ×91.53（CSA + DSA 训练组合，BF16，4096 token，64 头，Top-512 + 窗口 128） | gfx936 |
| mHC（Sinkhorn、流聚合、残差更新与投影归一化，前向+反向） | DeepSeek V4-Flash | 可用 | ×8.96（mHC 训练组合，BF16 激活 / FP32 权重，4096 token × 4 路 × 4096 隐藏维） | gfx936 |
| GDN / GDN2（门控 delta 规则，前向+反向） | — | 可用 | — | gfx938 |

DSA 和 mHC 的数字来自同形状的前向、反向组合与 PyTorch 组合对比。源码默认按 gfx936、gfx938、gfx946 编译，`--arch` 或 `FTRAIN_HCU_ARCHS` 可指定其他架构（DTK 26.10 没有 gfx946 的设备库，构建时要指定 `--arch gfx936,gfx938`）；表中只列出已完成正确性验证与性能调优的卡型。

HIP 内核和汇编随本仓库构建进 `libflash_train.so`，不依赖独立 `.co` 文件、外部算子包或 Torch。

## 性能

基准工具在 `python/benchmark/pytorch`：装好包后从项目根运行

```bash
PYTHONPATH=python python -m benchmark.pytorch list                  # 算子与各自的形状
PYTHONPATH=python python -m benchmark.pytorch run --op kda          # 计时并写 JSON
```

每个算子只测 Plan 选出的最优实现：先异步执行若干次取平均作为 host 端启动耗时，再每次执行后同步若干次取平均，两者之差是 kernel 耗时；有 PyTorch 组合基线的算子一并计时。

## 快速上手

在 HCU 环境（DTK + AICC + HCU PyTorch）中构建并安装 wheel：

```bash
python3 -m pip install "scikit-build-core>=1.0" "cmake>=3.29" ninja pybind11
PYTHON=python3 bash build_wheel.sh                    # DTK 26.10：加 --arch gfx936,gfx938
python3 -m pip install --no-deps --force-reinstall dist/flash_train-*.whl
```

`build_wheel.sh` 先把 SDK 编到项目根的 `build/`，再从 `python/` 打 wheel 到 `dist/`；编译入口是 `.github/scripts/_build_hcu_wheel.sh`：`--arch LIST` 指定 SDK 的架构，`--out-dir DIR` 指定产物目录，`--build-tests` 同时编译 SDK 的测试，`--check-only` 只检查环境，`--help` 列出全部选项和环境变量。CI 矩阵为 DTK 26.10（Torch 2.11.0、2.13.0，跑 SDK 与 Python 测试）和 DTK 27.04（Torch 2.13.0，只构建），Python 3.12，定义在 `.github/workflows/ci.yml`：PR 和手动触发执行测试，develop 推送构建并发布 NIGHTLY。

计算 Kimi Delta Attention 和 mHC 的 Sinkhorn：

```python
import torch
from flash_train.pytorch import kda, mhc

# Kimi Delta Attention：一个序列，T 个 token，H 个头，K = V = 128
t, h = 4096, 12
q = torch.randn(t, h, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(t, h, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
v = torch.randn(t, h, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
g = (torch.rand(t, h, 128, device="cuda", dtype=torch.float32) - 1.0).requires_grad_()  # 逐 token 的 log 衰减，取 [-1, 0)
beta = torch.rand(t, h, device="cuda", dtype=torch.float32, requires_grad=True)  # 激活后的 beta
o, final_state = kda.kimi_delta_attention(q, k, v, g, beta, output_final_state=True)
o.float().sum().backward()  # 梯度回到 q、k、v、g、beta

# mHC 的 Sinkhorn：把 logits 投影成双随机矩阵
logits = torch.randn(4, 64, 64, device="cuda", dtype=torch.bfloat16)
doubly_stochastic = mhc.fused_sinkhorn(logits, num_iterations=20)
```

各层函数的参数与限制见其 docstring；用法概览见[文档站](https://hygon-ai.github.io/flash-train/)。

## 架构一瞥

- **C SDK**（`library/`）：每个算子一组 C API，头文件在 `library/include/flash_train/plan/`。调用方填参数（Args）、创建 Plan，再执行 Plan 里的实现（Primitive）：下标 0 是 Generic 实现，其后是按数据类型和形状选出的实现。Plan 建好后在训练热循环中复用。
- **PyTorch 绑定**（`python/`）：`python/torch` 用 pybind11 把每个 C API 包成函数，`python/flash_train/pytorch` 在其上提供带 autograd 的层函数。

结构与契约见[开发指南](library/docs/development.md)。

## 目录

- `library/`：C SDK。`include/flash_train/` 对外头文件，`src/` 实现，`tests/` 精度验收测试（googletest），`docs/` 开发指南，`CMakeLists.txt` 构建根。
- `python/`：PyTorch 绑定与 wheel 打包。`flash_train/` 包，`torch/` 绑定源码，`tests/pytorch` 接口与边界测试，`benchmark/pytorch` 基准，`pyproject.toml`。
- `build_wheel.sh`：构建入口。

## 参与贡献

- 请求支持新算子或报告问题：提 [issue](https://github.com/HYGON-AI/flash-train/issues)。
- 构建、测试与代码规范见 [CONTRIBUTING.md](CONTRIBUTING.md)；算子的组成与契约见[开发指南](library/docs/development.md)。

## 许可证

本项目以 [Apache License 2.0](LICENSE.txt) 发布，Copyright (c) 2026 Hygon Information Technology Co., Ltd.。各源文件头部带有对应的 SPDX 标识。

运行期第三方组件见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
