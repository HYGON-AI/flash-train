# Flash Train

Flash Train 是 HCU 上的训练算子库，分两层：

- `library/`：C SDK。每个算子一组 C API：填参数（Args）、建 Plan、按 Plan 里的实现（Primitive）执行；`library/include/flash_train/` 是对外头文件，SDK 也可以直接被其他项目以 CMake 包的方式依赖。
- `python/`：PyTorch 绑定。wheel 包名 `flash-train`，导入名 `flash_train`；`flash_train.pytorch` 下是带 autograd 的层函数，`flash_train.flash_train_torch` 是原始绑定。

## 安装

在 HCU 环境（DTK、AICC、HCU 版 PyTorch）里从源码构建：

```bash
python3 -m pip install "scikit-build-core>=1.0" "cmake>=3.29" ninja pybind11
PYTHON=python3 bash build_wheel.sh                    # DTK 26.10：加 --arch gfx936,gfx938
python3 -m pip install --no-deps --force-reinstall dist/flash_train-*.whl
```

`build_wheel.sh` 先把 SDK 编到项目根的 `build/`，再从 `python/` 打 wheel 到 `dist/`。`DTK_ROOT`、`FTRAIN_AICC` 指定工具链位置；`--arch LIST`（或环境变量 `FTRAIN_HCU_ARCHS`）指定架构，默认 `gfx936;gfx938;gfx946`，DTK 26.10 没有 gfx946 的设备库，要指定 `--arch gfx936,gfx938`；`--check-only` 只检查环境，`--help` 列出全部选项和环境变量。

## 算子

| 模块 | 内容 |
|---|---|
| `flash_train.pytorch.kda` | Kimi Delta Attention：`kimi_delta_attention`、`chunk_kda`，前向与反向，支持变长序列和初始/终状态 |
| `flash_train.pytorch.dsa` | DeepSeek 稀疏注意力：稀疏注意力前向/反向、索引器、Top-K、CSA 压缩、THD 打包布局 |
| `flash_train.pytorch.mhc` | mHC：Sinkhorn、流聚合、残差更新（BDA）、投影归一化，前向与反向 |
| `flash_train.pytorch.gdn` | 门控 delta 规则：`chunk_gated_delta_rule`、`chunk_gdn2` |

各函数的参数与限制见其 docstring。

## 快速上手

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

## 开发

SDK 的结构、各部分的契约、编译与测试见[开发指南](development.md)。
