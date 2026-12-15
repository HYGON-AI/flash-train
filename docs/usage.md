# flash-train 使用指南

本库面向三类使用者，按接入成本从低到高排列。三类入口最终执行同一套引擎选择与内核调度，只是封装层次不同。

| 你是谁 | 用哪套接口 | 一次调用的成本 | 适合场景 |
|---|---|---|---|
| PyTorch 用户 | `flash_train.torch`（wheel） | 每次调用含参数组装与计划缓存查询 | 快速接入、原型验证 |
| C/C++ 调用方（图省事） | `flash_train.h` 便利 API | 同上 | 偶发调用、不建 Plan 的场景 |
| C/C++ 调用方（追求性能） | `common.h` 分阶段 API | Plan 复用后仅剩执行 | 训练热循环 |

---

## 1. PyTorch 用户

### 安装

在 HCU 环境（DTK + PyTorch）中从源码构建 wheel 并安装：

```bash
pip wheel . --no-deps -w dist
pip install --no-deps dist/flash_train-*.whl
```

### 计算 GEMM

```python
import torch, flash_train.torch

a = torch.randn(128, 64,  device="cuda")   # m×k
b = torch.randn(64, 96,   device="cuda")   # k×n
c = torch.randn(128, 96,  device="cuda")   # m×n，可选

d = flash_train.torch.gemm(a, b, c, alpha=1.5, beta=0.25)   # d = α·(a@b) + β·c
d = flash_train.torch.gemm(a, b)                           # c=None 时 β·c 项被跳过
```

要点：

- 参数约束：`a/b/c` 为 **FP32、二维、连续、设备**张量，`a.size(1) == b.size(0)`，`c` 形状为 `m×n`；不满足抛 `RuntimeError`。
- 输出 `d` 由库分配并返回；计算提交在 **torch 当前流** 上，与相邻算子自然保序。
- `alpha`/`beta` 是 Python 标量，按 FP32 传入内核。
- 热循环请改用分阶段 API 复用 Plan（见第 3 节）；本接口每次调用有微秒级的参数组装开销。

### 计算 KDA（Kimi Delta Attention）

```python
import torch, flash_train.torch as ft

T, H = 8192, 12                                         # 打包后的总 token 数、head 数
q = torch.randn(T, H, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn_like(q); v = torch.randn_like(q)
g = torch.randn_like(q)                                 # Kimi K3：原始 gate
beta = torch.rand(T, H, device="cuda")                  # 已过 sigmoid 的 beta
A_log = torch.zeros(H, device="cuda"); dt_bias = torch.zeros(H * 128, device="cuda")
cu = torch.tensor([0, 3000, 8192], dtype=torch.int32, device="cuda")   # 两条序列

for t in (q, k, v, g, beta, A_log, dt_bias): t.requires_grad_()      # 需要梯度的输入
o = ft.kimi_delta_attention(q, k, v, g, beta, A_log=A_log, dt_bias=dt_bias, cu_seqlens=cu)
o.sum().backward()                                      # 支持 autograd：q/k/v/g/beta/A_log/dt_bias 的梯度
```

要点：

- 布局为打包 THD：`q/k` 为 `[T, H, K]`、`v/o` 为 `[T, H, V]` 的 BF16（`1 <= K, V <= 128`，原生内核为 `K = V = 128`）；`cu_seqlens`（int32 `[N+1]`）把 T 行切成互不相关的序列，每条序列从零状态开始，长度任意（不必是 64 的倍数，可以为 0）。省略时视为一条序列。
- 两种 gate 契约：
  - 传 `A_log`/`dt_bias` 时，g 是原始 gate，算子内部计算 `lower_bound·sigmoid(exp(A_log)·(g+dt_bias))`，用于 Kimi K3，`lower_bound` 取 [-5, 0)；
  - 不传时，g 是 FP32 的逐 token log 衰减（cuDNN-frontend PR #556 契约），要求 ≥ -5；`check_decay=True`（默认）会检查这一点。
- `use_qk_l2norm_in_kernel=True`（默认）表示在算子内部对 q/k 做 l2 归一化，eps 为 1e-6。
- 当前实现为手写 HIP 内核（`G2KdaForward`/`G2KdaBackward`），gfx936 与 gfx938 共用一套源码、运行时按架构分派（gfx938 另有专属优化路径）；原生内核支持 K = V = 128，PyTorch 接口（`kimi_delta_attention` / `chunk_kda`）对 `1 <= K, V <= 128` 做了零填充兼容（数学等价，`K = V = 128` 零开销直通），超过 128 抛 `RuntimeError`（`FTRAIN_STATUS_UNSUPPORTED`）。确定性：只用固定顺序归约，不用原子操作。
- 精度：与 FP64 参考（`ft.kda_reference`）相比，相对 RMS 误差约 0.3–0.7%，判据为 o < 2e-2、dq/dk/dv < 4e-2、门控侧梯度 < 6e-2（与 PR #556 一致）。
- 暂不支持初始状态和最终状态（训练从零状态开始，K3 不使用）。

#### 前向为反向保存什么（`disable_recompute`，所有选项逐位一致）

默认由算子自己选择最优策略，**调用方不需要设置任何东西**。只有想在显存和速度之间做取舍时，才传 `disable_recompute`；参数含义与 FLA 相同（"反向是否不重算"），`kimi_delta_attention` 和 `chunk_kda` 都接受：

| `disable_recompute` | 前向留给反向的内容 | 新增显存（每 token·head，含 o） | 反向 |
|---|---|---:|---|
| 不传（`None`，默认） | H ≤ 64 时保存 h；H > 64 时不保存，但在可重入 checkpoint 的重算前向里交出完整状态（只活到这一层的反向结束） | H ≤ 64 约 1544 B；H > 64 约 1032 B | 速度最优（gfx936 实测） |
| `True` | 总是保存 h | 约 1544 B | 不跑递推 |
| `False` | 最小集合（与 FLA 默认的显存相同） | 约 1032 B | 重跑一次递推 |

- 统计口径：不含调用方本来就持有的 q/k/v/g/beta；qn/kn 按新分配计入（512 B）。模型里 q/k 如果只被 KDA 使用，保存 qn/kn 后 q/k 会被释放，这一项实际不增加显存。
- 在 no_grad 下（推理、checkpoint 的第一次前向），前向什么都不保存，与参数无关。
- 输出和所有梯度在三种选项下逐位相同。

```python
o, _ = chunk_kda(q, k, v, g, beta, A_log=A_log, dt_bias=dt_bias, lower_bound=-5.0,
                 use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, safe_gate=True,
                 disable_recompute=False)          # 例如显存紧张时：保存量与 FLA 默认相同
```

### 在 Megatron 中使用 KDA（与 FLA 的 `chunk_kda` 对齐）

`flash_train.torch.chunk_kda` 的签名与 FLA 的 `fla.ops.kda.chunk_kda` 相同，输入为 `[B, T, H, D]`（`1 <= K, V <= 128`），返回 `(o, None)`。Megatron 侧只需要换 import，调用参数不变，**不需要设置任何 flash-train 的环境变量**。

KDA 的 HIP kernel（G2）已经编译在 flash-train 里（`libflash_train.so`），**不需要另外安装 hip_kda**。

**完整步骤速览**（每一步的细节见下面对应小节）：

1. 安装 wheel：镜像与预编译 wheel 一致时直接 `pip install`（1a）；否则在训练镜像里从源码编译（1b，约 3–4 分钟）；
2. 把 Megatron 里的 `from fla.ops.kda import chunk_kda` 换成 `from flash_train.torch import chunk_kda`，参数不动；
3. 照原来的命令启动训练，用打印或 profiler 确认 KDA 走的是 flash-train。

**环境要求**：gfx936（BW1000）与 gfx938（BW1100 / BW1102 / BW1300）；PyTorch 接口支持 `1 <= K, V <= 128`（`K = V = 128` 走原生高性能路径，更小维度零填充兼容；`cp_context` 要求 `K == V`）。**同一个 wheel 同时支持两种架构**：CMake 按 `gfx936;gfx938` 编成一个胖包，运行时按 `gcnArchName` 自动分派——gfx936 走 mk3 基线，gfx938 走其专属优化（`__gfx938__` / 运行时判断包起来）。调用方不需要区分卡型，也不需要装两个包。CP 的验证在 `megatron:0.19.2-ubuntu22.04-dtk2610-py3.12-1009` 镜像（DTK 26.10、torch 2.11、Python 3.12）里做。

#### 输入形状：B / T / H 的含义

`[B, T, H, D]` 沿用 FLA `chunk_kda` 的约定，和“T = 总 token 数”的常见写法不完全一样：

| 记号 | 含义 |
|---|---|
| B | 张量的 batch 维 |
| T | 每条样本的序列长度，不包含 B |
| H | 本卡上的 KDA head 数，即总 head 数 / TP（K3 为 96/TP，TP8 时 H = 12） |
| D | head_dim（`1 <= K, V <= 128`，默认/原生最优为 `K = V = 128`） |

`q / k / g` 为 `[B, T, H, K]`，`v / o` 为 `[B, T, H, V]`，`beta` 为 `[B, T, H]`，`A_log` 为 `[H]`，`dt_bias` 为 `[H*K]`（或 `[H, K]`）；直接传入真实维度即可（无需调用方手动补零）。

两种输入方式：

- **定长（不传 `cu_seqlens`）**：B = micro batch size（`--micro-batch-size`），T = seq_len，每卡总 token 数 = B × T。例如 micro batch size 1、seq_len 32768、TP8 时，每卡输入为 `[1, 32768, 12, 128]`。
- **变长序列（packed / THD，传 `cu_seqlens`）**：一个 micro batch 里长度不同的多条序列首尾拼成一条，B 必须为 1，T = 拼起来的总 token 数（约 micro batch size × seq_len），`cu_seqlens`（int32 `[N+1]`）标出每条序列的边界，例如 `[0, 1000, 4000, 8192]`。所以在变长序列这种输入方式下，T 就是“总 token 数”。

预训练里如果只是把多篇文档直接拼接、没有传 `cu_seqlens`，对 KDA 来说仍是一条定长序列，属于第一种方式。

需要我们按实际训练配置测性能时，提供以下几项即可：TP（或每卡 head 数）、micro batch size、seq_len、是否传 `cu_seqlens`（是的话附大致的文档长度分布或一份典型的 `cu_seqlens`）、是否开全层重算、CP（context parallel）大小。

#### 1. 安装

wheel 绑定编译时的 DTK、torch 和 Python 版本：镜像与预编译 wheel 一致时直接安装（1a）；其他镜像在训练用的镜像（容器）里从源码编译（1b），换了镜像要重新编译。

**1a. 预编译 wheel**（megatron 0.19.2 / DTK 26.10 / torch 2.11 / Python 3.12；一个胖包同时支持 gfx936 + gfx938）

用从本 `zhipu` 分支统一出的 wheel（`flash_train-0.1.0-cp312-cp312-linux_x86_64.whl`，编译目标 `gfx936;gfx938`，运行时自动分派，支持 CP > 1）。镜像与 wheel 一致时直接安装：

```bash
python3 -m pip install --no-deps --force-reinstall flash_train-0.1.0-cp312-cp312-linux_x86_64.whl
python3 -c "import flash_train.torch as ft; print(ft.__file__, ft.chunk_kda)"
```

> 包由维护者从 `zhipu` 分支统一构建后分发；拿到包时请记下它对应的提交（PR 里会注明），反馈问题时附上。

**1b. 源码编译**

```bash
git clone -b zhipu https://github.com/HYGON-AI/flash-train.git
cd flash-train
git rev-parse --short HEAD                    # 记下实际使用的版本，反馈问题时附上

export DTKROOT=/opt/dtk                       # CMake 靠它找到 roctx
python3 -m pip install pybind11 scikit-build-core
# 镜像缺 libc6-dev 的开发链接时，链接 torch 绑定会报 librt.so missing：
[ -e /usr/lib/x86_64-linux-gnu/librt.so ] || ln -s /lib/x86_64-linux-gnu/librt.so.1 /usr/lib/x86_64-linux-gnu/librt.so
python3 -m pip wheel . --no-deps -w dist
python3 -m pip install --no-deps --force-reinstall dist/flash_train-*.whl
python3 -c "import flash_train.torch as ft; print(ft.__file__, ft.chunk_kda)"
```

- 最后一行应打印出 `.../site-packages/flash_train/torch/__init__.py` 和 `chunk_kda` 函数。
- 多节点训练时，在一个节点上编译出 `dist/flash_train-*.whl`，其他节点（同一镜像）只需要 `pip install --no-deps` 这个 wheel，不需要上面的编译依赖。
- wheel 里只有 flash-train 自己：`libflash_train.so`（框架加 KDA kernel）、`_flash_train_torch*.so`（PyTorch 绑定）和 Python 代码。torch、DTK 运行时、FLA 都由镜像提供。

#### 2. 修改调用点

**Megatron-LM-k3**：KDA 的 import 在 `megatron/core/ssm/gated_delta_net/kda.py` 文件开头，换成 flash-train 即可，调用处（`self.gated_delta_rule(...)`，`use_qk_l2norm_in_kernel=False`）不用改：

```python
try:
    from flash_train.torch import chunk_kda       # 原来：from fla.ops.kda import chunk_kda
    HAVE_FLA_KDA = HAVE_FLA                        # 卷积、归一化等仍用 FLA 的实现
except ImportError:
    chunk_kda = None
    HAVE_FLA_KDA = False
```

**Megatron-Bridge**：Kimi K3 的 KDA 调用在 `megatron/bridge/models/kimi/kimi_k3_ops.py` 的 `kda()` 里，把 import 换成 flash-train 即可：

```python
def kda(q, k, v, g, beta, a_log, dt_bias, lower_bound, *, cu_seqlens=None):
    from flash_train.torch import chunk_kda       # 原来：from fla.ops.kda import chunk_kda
    output, _ = chunk_kda(
        q=q, k=k, v=v, g=g, beta=beta,            # q/k/v/g: bf16 [B, T, H, 128]（g 是原始 gate）；beta: fp32 [B, T, H]，已过 sigmoid
        A_log=a_log, dt_bias=dt_bias,             # A_log: [H]，dt_bias: [H, 128] 或 [H*128]，任意浮点类型
        initial_state=None, output_final_state=False,
        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, safe_gate=True,
        lower_bound=lower_bound,                  # K3 为 -5，须在 [-5, 0)
        transpose_state_layout=True,
        cu_seqlens=cu_seqlens,                    # packed sequence 时为 cu_seqlens_q（int32 [N+1]，此时 B 必须为 1）
    )
    return output
```

灰度阶段如果要在 FLA 和 flash-train 之间切换，由 Megatron 侧按自己的习惯加开关（配置项或环境变量都可以），flash-train 不规定这个开关。启动命令与 FLA 路线完全相同。

#### 3. 确认走的是 flash-train

- 打印一次路由：在 `kda()` 里加 `print(chunk_kda.__module__)`，应输出 `flash_train.torch.kda`。
- 看 profiler：flash-train 路线下 KDA 的 kernel 名都以 `g2::` 开头（如 `g2::p3_wy_s4b_kernel`、`g2::r4::g2_fwd_prep_a_kernel`），不应再出现 FLA 的 Triton kernel（`chunk_kda_*`、`chunk_gated_delta_rule_*`）。
- 在 gfx938 / gfx936 以外的卡上会直接抛 `RuntimeError`（`FTRAIN_STATUS_UNSUPPORTED`），不会回退到 FLA；需要回退时由 Megatron 侧捕获异常后改用 FLA。
- 反馈问题时请附上：flash-train 版本（`git rev-parse --short HEAD`）、镜像、TP / 序列长度 / 是否 packed / 是否全层重算，以及完整报错。

#### 4. 与 Megatron 的配合

- **TP**：KDA 的 head 按 TP 切分，每卡 H = 总 head 数 / TP（K3 为 96/TP），flash-train 不感知 TP，按传入的 H 计算。
- **packed sequence**：传 `cu_seqlens_q` 即可，各序列互不影响，长度不必是 64 的倍数；`cu_seqlens = [0, T]`（只有一条序列）会自动走更快的 dense kernel。
- **packed + `torch.compile`**：packed 每个 step 的 shape 都不同，Megatron 默认的 dynamo 缓存上限（8）会让超出之后每步重新编译（实测每步 25～300 s）。跑 packed 时把 `DYNAMO_CACHE_SIZE_LIMIT` 调大（例如 512）；注意它只抬高上限，新配置首轮的冷编译仍在，首轮应当作 warmup。
- **全层重算**（`--recompute-granularity full`）：Megatron 用可重入 checkpoint，第一次前向在 no_grad 下运行，flash-train 不保存任何东西；重算前向按上面的表保存，只活到这一层的反向结束。
- **确定性**：固定顺序归约、不用原子操作，同样的输入多次运行结果逐位相同；与 hip_kda 的独立版本也逐位一致。

#### 5. context parallel（CP > 1）

支持 FLA 的 **chunkwise CP**（`fla.ops.cp.build_cp_context` 造出的 `cp_context`），接口与 FLA 的 `chunk_kda` 完全一致，所以第 2 步换掉 import 之后，CP 的开关、`--context-parallel-size`、调用点全都不用再动。Megatron-LM-k3 的 `kda.py` 在 `cp_size_chunkwise > 1` 时自己构造 `cp_context` 并传进来。`cp_context=None` 走普通路径，所以同一个 wheel CP = 1 和 CP > 1 都能用。

**算法**：每个 rank 先把自己这段序列总结成 `[M | S_loc]`（`S_loc` 是从零状态出发的末状态，`M` 是把值项置零、从单位矩阵出发得到的转移矩阵），`all_gather` 后在 fp32 下把前面各 rank 的总结复合成本 rank 的起始状态 `h0`，再从 `h0` 跑正常递推；反向镜像这一过程（`dh0 = Mᵀ dht + D`），梯度照常穿过 rank 边界。总结复用主调用的前处理，不重复做前处理。首 rank 只算 `S_loc`（它的 `M` 没人用），末 rank 不算总结；中间 rank 的 `S_loc` 和 `M` 在同一趟递推里算出（状态为 `K × (V + K)`）。CP2 没有中间 rank，`all_gather` 只传 `S_loc`。

**packed 变长序列（contiguous 布局）**：一个 rank 上可以有多条本地序列，其中只有第一条可能接着前面的 rank、只有最后一条可能延续到后面的 rank，中间整条落在本 rank 内的序列自成一体、不参与通信。所以总结取最后一条本地序列，`h0` 只加到第一条上；反向镜像：`D` 取第一条，合成出的 `dht` 只加到最后一条。链长用 `cp_context` 的 `pre_num_ranks` / `post_num_ranks`，不再是 rank 序号本身。转移矩阵 `M` 只在「整个 rank 都落在同一条序列内部」时才算，此时本 rank 只有一条本地序列。

**与定长输入的兼容**：`cu_seqlens` 为 `None` 或 `[0, T_local]`（每 rank 一条本地序列）时会被自动置成 `None`，走原来的 dense kernel 实例——和支持 packed 之前是同一条代码路径，输出与各项梯度逐位相同，也没有 varlen 的额外开销。所以用不用 packed 由 `cu_seqlens` 自己决定，不需要额外开关。非 contiguous（zigzag）布局显式抛 `NotImplementedError`，不静默回退。

**CP 开销**（每 rank 16K token、H = 24，前向+反向，机器空闲时重复 3～4 次取中位数，格内离散度 < 1%）：

| | gfx936 定长 | gfx936 packed | gfx938 定长 | gfx938 packed |
|---|---|---|---|---|
| CP2 | +1.96 ms (15.3%) | +1.09 ms (8.8%) | +1.42 ms (13.5%) | +1.24 ms (11.9%) |
| CP4 | +2.47 ms (19.3%) | +1.39 ms (11.2%) | +1.87 ms (17.9%) | +1.52 ms (14.7%) |

packed 的 CP 开销低于定长：总结递推的并行度从 H 提到 H × nseq、串行链缩到 1/nseq。packed kernel 本身与 dense 的差距在 2% 以内（无 CP 基线 12.50 vs 12.79 ms / 10.42 vs 10.48 ms），所以整个调用算下来 packed 不比定长慢。

**gfx938 上的专门处理**（只在 gfx938 上启用；耗时为 nmz5 / BW1102、每 rank 16K token 的实测）：

- 总结递推用编译期确定「只算状态」的实例，不带用不到的输出分支：H = 12–96 时这趟递推快 12–19%（H=24：0.58 → 0.47 ms）；H=8 同时改用窄 slab，0.42 → 0.22 ms。
- H ≤ 8（16 列窄 slab）和 H ≥ 64（64 列宽 slab）的专用前向递推 kernel 加了状态端口，CP 里「从 `h0` 出发的递推」也能用上：H=8 0.60 → 0.42 ms，H=64 1.79 → 1.49 ms。
- 反向总结只需要 `dh0`，不再写用不到的中间结果：H=24 1.01 → 0.78 ms，其他 H 快 7–13%。

**数值**（wheel `1f77b37`，BW1102）：CP2（整条序列 T=4096 / H=24、T=8192 / H=48）、CP3（T=4032 / H=24）、CP4（T=4096 / H=24、T=8192 / H=12、T=4096 / H=8、T=8192 / H=64），输出 `o` 和 `dq/dk/dv/dg/dbeta` 与「单卡一次算完整条序列」**逐位相同**。两个按调用分段求和的标量参数梯度例外：`dt_bias` 的梯度有 2.2e-3–2.4e-3 的相对差异（每段舍入到 bf16，FLA 的 CP 也是同一契约），`A_log` 的梯度 1.5e-7–3.1e-7。`pytest tests` 137 项通过。验证用的每 rank 长度都是 64 token 的整数倍（Megatron 的 32K / 64K 切分即如此），其他长度没有验过。

**限制**（都会显式抛异常，不会静默回退）：

- 只支持 contiguous 布局（Megatron-LM-k3 的 chunkwise 路径进 KDA 前已转成 contiguous），不支持 zigzag 布局。
- 只支持 chunkwise CP，不支持 headwise CP（`cp_size_headwise > 1`）。
- 要求 `K == V`（K3 是 128 = 128）。
- `cp_context` 与 `initial_state` / `output_final_state=True` 不能同时用。
- `CUDA_DEVICE_MAX_CONNECTIONS=1`（TP/CP 本来就要求）。
- MLA 层在 CP 下跑不起来，报的是 TE 没有可用的 attention backend。这与 KDA 实现无关；CP 的验证用的是 KDA-only 的层配置（`--hybrid-layer-pattern K-KEKE/KE`）。

**算子自身的 CP 开销**（nmz5 / BW1102，每 rank 16K token，rank 0，一次前向+反向，相对不开 CP，交错计时取中位数）：

| 每卡 head 数 | CP2 | CP4 |
|---|---|---|
| H=8 | +26.5% ¹ | 没测 |
| H=12 | +21.1% | +29.1% ² |
| H=24 | +15.6% | +21.6% ² |
| H=48 | +14.6% ¹ | +19.6% ² |

¹ 提交 `df178e7` 时的数据，`1f77b37` 没有重测出可用的结果（H=48 那一轮受其他任务干扰，H=8 没测）。
² 提交 `df178e7` 时的数据；`1f77b37` 只改 CP2 的 `all_gather` 和合并，新旧交替实测 CP4 没有变化。

H=24 时不开 CP 一次前向+反向 9.6 ms，CP2 多约 1.5 ms，CP4 多约 1.9 ms。开销主要是前向、反向各一趟总结递推，它沿 chunk 逐个串行，不随显存带宽变快。同一脚本在 gfx936（`5139c01`）上是 CP2 +22.5% / +17.8% / +13.3%、CP4 +27.2% / +20.4% / +21.2%（H = 12 / 24 / 48）：两种卡的百分比相近，绝对时间 gfx938 更少（H=24 的 CP2：`df178e7` 时 +1.50 ms，gfx936 +2.05 ms）。

**Megatron 端到端：gfx938 上还没有可用的性能数据。** 已有的两次尝试（nmz5，8×BW1102，Megatron-LM-k3，KDA_HEADS 96，GBS 8，MBS 1，adam，KDA-only 层配置，提交 `df178e7`）都和其他任务共用显卡：

- TP4 / CP2 / 32K 跑通了 12 个 iteration（lm loss 10.8126 → 9.583），步时在 2.2–3.2 s 之间波动，不能当作性能数据。
- TP2 / CP4 / 64K：关掉上面三项 gfx938 专门处理的一轮跑通（lm loss 10.7985 → 9.574）；开着的两轮因为显存被其他任务占用而 OOM（每卡 96 GB 只剩约 1.8 GB）。所以默认配置的 CP4 目前只有算子级的验证。
- 同一配置 iteration 1 的 lm loss 在 gfx938 上比 gfx936 高约 0.012（TP4 / CP2 / 32K：10.8126 对 10.8002）。换成 FLA 0.5.2、不开 CP（TP4 / CP1 / 8K）两种卡之间也差 0.0116，flash-train 是 0.0124，所以这个差不是 KDA 算子或 CP 带来的。

#### 参数对照（与 FLA 的差别）

- 只做布局转换，与在打包 THD 张量上直接调用 `kimi_delta_attention` 逐位一致：`[B, T, H, D]` 展平成 `[B*T, H, D]`；`B > 1` 且不传 `cu_seqlens` 时按 B 条长度为 T 的序列处理；传 `cu_seqlens` 时要求 `B == 1`（与 FLA 相同）。
- gate：`use_gate_in_kernel=True` 时要求给出 `A_log`、`dt_bias` 和 `lower_bound`（FLA 的 safe_gate 形式，即 K3 的用法）；`use_gate_in_kernel=False` 时 g 是逐 token log 衰减。`use_beta_sigmoid_in_kernel=True` 时在宿主侧对 beta 做 sigmoid（`allow_neg_eigval` 时乘 2）。
- `disable_recompute` 与 FLA 含义相同，见上一节；不传时用算子自选的策略（FLA 的默认值是 `False`，这里是 `None`）。`chunk_size`、`cu_seqlens_cpu` 是 FLA 的调优参数，这里接受但不起作用。
- `cp_context`（FLA 的 chunkwise CP）支持，见上面第 5 节；与 `initial_state` / `output_final_state=True` 不能同时传。
- 不支持的参数直接抛异常，不会悄悄回退：`return_intermediate_states`、没有 `lower_bound` 的 softplus gate 抛 `NotImplementedError`；未知关键字抛 `TypeError`。

### KDA 调试开关（flash-train 开发用，训练不需要）

这些变量登记在 `include/flash_train/env.h`，只用于 A/B 实验和调试，不改变任何结果的数值。训练脚本里不要设置。

| 变量 | 默认 | 作用 |
|---|---|---|
| `FTRAIN_KDA_SAVE_QKN` | `1` | `0`：前向保存 q/k 而不是 qn/kn，反向重建 qn/kn |
| `FTRAIN_KDA_SAVE_H` | `auto` | `1` 总是保存 h，`0` 从不保存，`auto` 在 H ≤ 64 时保存 |
| `FTRAIN_KDA_KEEP_STATE` | `auto` | 不保存 h 时，`1` 总是交出完整状态，`0` 从不交出，`auto` 只在可重入 checkpoint 的重算前向里交出 |
| `FTRAIN_KDA_DEV` | 不设置 | 设为非空且不为 `0` 时，G2 kernel 才读取从 hip_kda 继承的调参开关（`KDA_G2_*`、`G2_*_STOP`）；不设置时这些开关一律取默认值，训练环境里残留的 hip_kda 变量不会影响 flash-train |

- 前三个只在调用方没有传 `disable_recompute` 时生效，每次前向调用时读取；`FTRAIN_KDA_DEV` 每个进程只在第一次使用时读取一次。

```bash
# 例：A/B 比较"保存 h"与"反向重算"的速度
FTRAIN_KDA_SAVE_H=1 python3 bench.py
FTRAIN_KDA_SAVE_H=0 python3 bench.py
# 例：开发 kernel 时打开 hip_kda 的调参开关
FTRAIN_KDA_DEV=1 KDA_G2_S4_HF=0 python3 bench.py
```

### 用 C API 接入 KDA（与 PyTorch 入口同一套端口）

`flash_train.h` 的 `ftrainKdaForward` / `ftrainKdaBackward`（以及对应的 `...GetWorkspaceBytes`）接收 `FTrainKdaForwardTensors` / `FTrainKdaBackwardTensors`；`common.h` 的 `ftrainPatternAddKdaForward` / `ftrainPatternAddKdaBackward` 用同样的端口顺序建 Pattern，用于复用 Plan。

| 端口 | 前向 | 反向 | 说明 |
|---|---|---|---|
| q, k, v, g, beta, a_log, dt_bias, cu_seqlens | 输入 | 输入 | 不用的端口传空内存（a_log/dt_bias 不在算子内算 gate 时；cu_seqlens 只有一条序列时） |
| o / d_o | 输出 | 输入 | `[T, H, 128]` bf16 |
| q_rstd, k_rstd, aqk, akk | 输出 | 输入 | 必须保存给反向 |
| qn, kn | 可选输出 | 可选输入 | 只在 l2norm_qk 时；给出后反向的 q/k 可以传空内存 |
| h | 可选输出 | 可选输入 | `ftrainKdaSavedHElements(T, H, N, has_cu)` 个 bf16，布局不公开 |
| state | 可选输出 | 可选输入 | `ftrainKdaStateElements(T, H, N, has_cu)` 个 bf16，布局不公开；与 h 互斥 |
| dq, dk, dv, dg, dbeta, da_log, ddt_bias | — | 输出 | dq/dk/dg 在调用期间兼作临时空间，不得与任何输入重叠 |

可选端口都是“前向写了、反向就用；传空内存就重算”，结果逐位一致。执行是异步的：返回后，所有张量和 workspace 必须保持有效，直到流上的计算完成。

---

### 计算 DSA（DeepSeek Sparse Attention）

`flash_train.torch.DSA` 提供索引选择、注意力、辅助损失、CSA 压缩和 THD 布局接口。下面按训练数据流列出调用。完整的前向和反向示例见[组合基准](#复现-dsa--mhc-组合基准)。

| 阶段 | Python 入口 | 输入和返回值 |
|---|---|---|
| 压缩 KV | `DSA.csa_compressor_forward_wrapper`、`DSA.csa_compressor_backward_wrapper` | `kv`、`score` 是 BF16 `[T,coff*D]`，`ape` 是 FP32 `[ratio,coff*D]`。传入 token 和压缩组的 INT32 前缀。前向返回 `out[total_comp,D]`，反向返回 `gkv, gs, gape`。V4-Flash 的 ratio-4 CSA 对注意力和索引器分别压缩，重叠输入使用 `coff=2`。 |
| 定长索引器与 Top-K | `DSA.indexer_forward_wrapper`、`DSA.indexer_top_k_wrapper` | Q `[B,Sq,H,D]`、K `[B,Sk,1,D]`、权重 `[B,Sq,H]`。将 `scores[B,Sq,Sk]` 展平为 `[B*Sq,Sk]` 交给 Top-K，另传每行可见键数。返回 INT32 索引和可选 FP32 分数。 |
| 变长索引器与 Top-K | `DSA.indexer_forward_wrapper`、`DSA.indexer_top_k_thd_wrapper`、`indexer_top_k_thd_chunked` | Q `[Tq,H,D]`、K `[Tk,1,D]`、权重 `[Tq,H]`，传入 `cu_seqlens_q/kv`、`max_seqlen_kv` 及可选 `q_causal_offsets`。分块入口按 `max_score_bytes` 限制中间分数张量。 |
| 压紧与普通注意力 | `DSA.compactify_wrapper`、`sparse_attn_forward`、`DSA.sparse_attention_backward_wrapper` | 将全局 INT32 索引的有效项压紧，随后把 `indices, topk_length` 传给前反向。Q 与 KV 使用连续的展平 token 维。前向返回 `out, lse`，反向用它们计算 `dq, dkv, d_sink`。 |
| 稀疏辅助损失 | `sparse_attn_fwd_indexer`、`DSA.sparse_attn_target`、`DSA.sparse_indexer_predict`、`DSA.indexer_backward_sparse` | 索引器候选占最前面的 `indexer_topk` 列，空位用 `-1`，随后接滑窗索引。前向额外返回 `max_logits, lse_indexer`。用 `lse_indexer` 及压缩候选生成教师分布，索引器预测与之对齐。反向把教师缓冲区覆盖为分数梯度并返回 Q、权重和 K 的梯度。 |
| 密集辅助损失 | `DSA.dense_indexer_score`、`DSA.dense_attn_score`、`DSA.dense_indexer_backward_wrapper` | 前两项返回 FP32 的 `out, denom`。反向使用教师分数及 L1 范数、索引器 logits 及 LSE。BSHD 也可以直接调用 `DSA.indexer_backward_dense`。反向会覆盖 logits 缓冲区。 |

稀疏注意力使用 Q `[Tq,H,D]`、共享 KV `[Tk,D]` 或 `[Tk,1,D]`、FP32 sink `[H]` 和 INT32 候选 `[Tq,K]`。输出的 value 维为 512。已有候选索引时可独立调用普通注意力。

```python
import torch
import flash_train.torch as ft

# q/kv: BF16 device tensors. indices: int32, global KV row IDs, -1 for padding.
args = dict(softmax_scale=q.size(-1) ** -0.5)
packed = ft.DSA.compactify_wrapper(indices)
out, lse = ft.sparse_attn_forward(
    q, kv, sink, packed["indices"], topk_length=packed["topk_length"], **args,
)
grads = ft.DSA.sparse_attention_backward_wrapper(
    q, kv, out, torch.ones_like(out), lse, sink, packed["indices"],
    topk_length=packed["topk_length"], **args,
)
```

#### 变长索引器与密集辅助损失

下面沿用已经展平的 packed batch。前缀分别按查询和压缩 KV 做累计。对于从序列中间开始的 CP shard，`q_causal_offsets` 表示该段查询的全局起点在本序列内的偏移。这里的 `teacher_lse` 对应教师注意力的归一化区域，`dense_indexer_score` 的 `denom` 是索引器 LSE。

```python
from flash_train.torch import DSA

# index_q: [Tq,Hi,Di]; index_k: [Tk,Di]; index_weights: [Tq,Hi].
# teacher_q: [Tq,H,D]; teacher_k: [Tk,D]; teacher_lse: [Tq,H].
# cu_q/cu_k: int32 device prefixes of the same number of sequences.
meta = dict(cu_seqlens_q=cu_q, cu_seqlens_kv=cu_k, max_seqlen_kv=max_k,
            q_causal_offsets=offsets, ratio=4)
index_scale = index_q.size(-1) ** -0.5
logits = DSA.indexer_forward_wrapper(
    index_q, index_k[:, None], index_weights, sm_scale=index_scale, **meta,
)["scores"]
selected = DSA.indexer_top_k_thd_wrapper(
    logits, cu_q, cu_k, 4, 512, q_causal_offsets=offsets,
)
index_stats = DSA.dense_indexer_score(
    index_q, index_k[:, None], index_weights, sm_scale=index_scale, **meta,
)
teacher_stats = DSA.dense_attn_score(
    teacher_q, teacher_k[:, None], teacher_lse,
    sm_scale=teacher_q.size(-1) ** -0.5, **meta,
)
grad = DSA.dense_indexer_backward_wrapper(
    index_q, index_weights, index_k, teacher_stats["out"], teacher_stats["denom"],
    index_stats["out"].clone(), index_stats["denom"], sm_scale=index_scale,
    grad_loss=1.0, **meta,
)
```

`selected["indices"]` 是各序列内的压缩行号。交给 flat attention 前需映射为全局 KV 行号。密集反向把最后一次传入的 logits 缓冲区覆盖为梯度，上例用 `clone()` 保留原值。BF16 等实现接受当前设备上的 FP32 `grad_loss` 标量时，可不做 host 读回。

#### THD context parallel 布局

以下示例用一个 rank 演示形状。多 rank 时，`start` 是本 rank 连续 token 区间的全局起点，`halo` 是调用方从左邻居收集的行，`capacity` 是每 rank 的压缩组槽位数。使用 rank-major KV 时，从压紧结果取 `rank_map` 并传给注意力布局。前向的压紧数据支持 autograd，反向梯度沿原位置回到本地行与 halo。

```python
import torch
from flash_train.torch import DSA

T, ratio, cp_size = 128, 4, 1
start, halo_rows, capacity = 0, 0, T // ratio
cu = torch.tensor([0, T], dtype=torch.int32, device="cuda")
hidden = torch.randn(T, 32, dtype=torch.bfloat16, device="cuda", requires_grad=True)
halo = hidden.new_empty((halo_rows, 32), requires_grad=True)
compact, group_ids, positions, local_cu, local_comp, global_comp, rank_map = (
    DSA.CompressorInputCompact.apply(hidden, halo, cu, start, ratio, halo_rows, capacity, cp_size)
)
picked = torch.arange(8, dtype=torch.int32, device="cuda").expand(T, 8).contiguous()
indices, lengths, _, _ = DSA.build_attention_indices(
    cu, start, T, halo_rows, 32, ratio, 8, picked, global_comp, rank_map,
    compressed_rows=capacity,
)
compact.sum().backward()
```

普通模式返回 `indices, topk_length, None, q_padding_mask`。使用 `for_indexer_loss=True` 时，压缩候选列前置，返回物理压缩行号和空的 `topk_length`。传入未补齐的前缀 `cu_seqlens_unpadded` 可得到 padding mask。预分配路径见 `DSA.build_attention_indices(..., out=...)`，以及 `DSA.compressor_input_compact_fwd/bwd`、`DSA.compressor_rank_row`。四个家族各有 C API，连续设备缓冲区的 workspace 为 0。

### 计算 mHC（Manifold-Constrained Hyper-Connections）

Megatron 风格的训练链先从残差流生成映射，再做 Sinkhorn 和输入聚合。子层输出经 `h_post` 扩展并与 `h_res` 混合后的残差相加。以下调用会由 PyTorch autograd 执行对应反向。

```python
import torch
import flash_train.torch as ft

# residual: [S,B,N,C], BF16; weight: [N*(N+2),N*C], usually FP32.
# alpha_pre, alpha_post, alpha_res: [1]; mapping_bias: [N*(N+2)].
S, B, N, C = residual.shape
pre, post, logits, rms = ft.fused_proj_rms_compute_h(
    residual.reshape(S * B, N * C), weight, alpha_pre, alpha_post, alpha_res, mapping_bias, N,
)
mix = ft.fused_sinkhorn(logits.view(S, B, N, N), num_iterations=20)
pre, post, mix = (value.to(residual.dtype) for value in (pre, post, mix))
aggregate = ft.fused_h_aggregate(residual, pre.view(S, B, N))
update = torch.nn.functional.silu(aggregate)  # 这里可以接注意力或 MLP 子层。
out = ft.fused_h_post_bda(mix, residual, post.view(S, B, N), update, output_bias)
out.backward(torch.ones_like(out))
```

| 需要单独调用的阶段 | Python 入口 | 保存项和形状 |
|---|---|---|
| 投影与 RMS | `fused_proj_rms` 或 `proj_rms_fwd/bwd` | `proj, r = ft.fused_proj_rms(x, weight, eps=1e-6)`，`x[M,K]`、`weight[P,K]`。独立反向传入 `grad_proj, grad_r, x, weight, r` 及相同的 eps。 |
| 投影与映射 | `fused_proj_rms_compute_h` 或 `proj_rms_compute_h_fwd/bwd` | `P=N²+2N`。独立反向使用前向保存的 `h_pre, h_post, proj, r`，以及输入和 alpha。混合精度可使用 FP32 映射、保存值与权重，X 和 weight 的梯度保留各自的输入类型。 |
| Sinkhorn | `fused_sinkhorn` 或 `sinkhorn_fwd/bwd` | 独立前向额外返回 FP32 `m_init`，独立反向传入它以及相同的迭代次数和 eps。 |
| 聚合 | `fused_h_aggregate`、`FusedHAggregateInto.apply` 或 `h_aggregate_fwd/bwd` | 输出 `[S,B,C]`。预分配形式 `ft.FusedHAggregateInto.apply(residual, pre.view(S,B,N), out_buffer)` 使用与输入不重叠的输出。 |
| 残差更新 | `fused_h_post_bda` 或 `h_post_bda_fwd/bwd` | `h_res[S,B,N,N]`、`h_post[S,B,N]`、输入 `[S,B,C]`，输出 `[S,B,N,C]`。无 bias 时传 `None`。 |

### 在 Megatron 中接入 DSA 与 mHC

在训练进程的 Python 环境安装启用 HIP 和 Torch 绑定的 wheel。在每个 rank 切换后端前，可用 `python -c 'import flash_train.torch as ft; print(ft.__file__, ft.DSA._backend_name)'` 确认导入的是刚安装的库。Megatron-Bridge 仍按原配方负责模型、权重和分布式配置。以下接入点按 Megatron Core `fd1121b8` 的 DeepSeek V4 CSA 和 mHC 调用组织。 [DSA 分派源码](https://github.com/NVIDIA/Megatron-LM/blob/fd1121b8ff7e3a4f83a28d35aed172d7bc0260e1/megatron/core/transformer/experimental_attention_variant/dsa_kernels.py) · [Megatron Core V4 训练跟踪](https://github.com/NVIDIA/Megatron-LM/issues/4468) · [Megatron-Bridge V4 训练入口](https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/main/examples/models/deepseek_v4)

**已有 HIP 后端的 Megatron 分支。** 在原来选择 `hip_dsa` 的分支改为从 `flash_train.torch` 导入 `DSA`，从 `flash_train.torch.dsa_wrappers` 导入 `sparse_attn_forward` 和 `sparse_attn_fwd_indexer`，保留框架现有的 autograd 和 loss scaling。若 mHC 后端已按 Megatron 的 `fused_*` 签名加载，改为从 `flash_train.torch` 导入下面的五个函数。

**使用 FlashMLA 和 cuDNN DSA 的 Megatron Core 分支。** 在 `megatron/core/transformer/experimental_attention_variant/dsa_kernels.py` 的 `_ensure_dsa_namespace()` 中，在检查已缓存的 `_DSA` 后给 HIP 分支绑定 `flash_train.torch.DSA`。在 `_dsa_fwd_flash_mla` 开头将 HIP 张量转到以下适配函数，保持 Megatron 的三项返回值。框架保存的 `out, lse` 会继续被原有 autograd 的反向读取。

```python
def flash_train_dsa_forward(q, kv, topk_idxs, softmax_scale, d_v=512,
                            attn_sink=None, topk_length=None, indexer_topk=0):
    import torch
    from flash_train.torch.dsa_wrappers import sparse_attn_forward, sparse_attn_fwd_indexer

    if indexer_topk > 0 and topk_length is not None:
        raise ValueError("indexer-LSE requires un-compacted candidate columns")
    if attn_sink is None:
        attn_sink = torch.full((q.shape[1],), -torch.inf, device=q.device, dtype=torch.float32)
    kwargs = dict(softmax_scale=softmax_scale, d_v=d_v, topk_length=topk_length)
    if 0 < indexer_topk < topk_idxs.shape[-1]:
        out, _, lse, indexer_lse = sparse_attn_fwd_indexer(
            q, kv, attn_sink, topk_idxs, indexer_topk=indexer_topk, **kwargs,
        )
        return out, lse, indexer_lse
    out, lse = sparse_attn_forward(q, kv, attn_sink, topk_idxs, **kwargs)
    return out, lse, lse.clone() if indexer_topk > 0 else None
```

- 在 `transformer_config.py` 的 `apply_dsa_kernel_fusion` 路径按平台检查后端，HIP 分支检查 Flash Train 的绑定，CUDA 分支继续检查 FlashMLA、cuDNN 和 SM 能力。保留模型的 TP/CP、精度和 loss 模式约束。启用融合后，索引器、Top-K、辅助分数和反向由 `_DSA` 入口调用。
- 在 CSA `Compressor` 的 gated pooling 调用点可采用上面的 `csa_compressor_forward_wrapper` 和 `csa_compressor_backward_wrapper`，用现有的 autograd Function 保存投影后的 `kv, score, ape`、前缀和压缩几何。压缩投影、RoPE 和通信留给模型原有代码。
- packed THD CP 在对应版本的 `csa_cp_utils.py` 和 `csa_cp_layout_kernels.py` 接入布局调用。选用 `DSA.can_launch_thd_layout(tensor)` 进行 HIP 分派。适配返回元组时显式取用框架需要的压紧数据、全局组号、前缀、rank-map 和 padding mask。具有 `q_causal_offsets` 的路径应原样传递偏移。保留上游 halo 交换、KV all-gather 和梯度通信。
- 在 `megatron/core/transformer/hyper_connection.py` 的 `HyperConnectionModule.__init__` 中，为 HIP 的 `use_fused_mhc` 分支绑定 `fused_proj_rms_compute_h`、`fused_proj_rms`、`fused_sinkhorn`、`fused_h_aggregate`、`fused_h_post_bda`，对应设置现有的五个 `self._*_op`。启用 `enable_hyper_connections` 和 `use_fused_mhc`，并使用 V4-Flash 配方中的流数和 Sinkhorn 迭代数。Megatron 的 checkpoint、通信和参数精度逻辑继续由框架管理。

本页验证的是 HCU 上的算子链、THD 布局和上述前向适配函数。接入具体的 Megatron 训练分支时，用同一 microbatch 比较融合与 PyTorch 路径的 loss 和梯度，再启用该分支支持的并行配置。

### 复现 DSA / mHC 组合基准

形状采用 DeepSeek V4-Flash 的模型维度和一次 4096 token、batch 1 的训练样本。DSA 采用 ratio 4 的重叠压缩层，注意力为 64 头、头维 512，索引器为 64 头、头维 128。每个查询选择最多 512 个压缩候选，另加 128 行滑窗。mHC 使用 4 路残差、4096 隐藏维、宽度 16384 的映射输入以及 20 次 Sinkhorn。 [DeepSeek V4-Flash 官方配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/config.json)

| 前向 + 反向组合 | 精度 | PyTorch 组合 | Flash Train | 加速比 |
|---|---|---:|---:|---:|
| CSA 压缩、索引器与 Top-K、稀疏注意力、索引辅助 KL 及梯度 | BF16 主张量，FP32 分数和归约 | 1385.11 ms | 15.13 ms | ×91.53 |
| compute-H 投影、Sinkhorn、流聚合、残差更新及梯度 | BF16 激活，FP32 映射权重 | 27.36 ms | 3.05 ms | ×8.96 |

BW1000 64G（gfx936），DTK 26.04，Torch 2.10.0，普通模式。两边使用相同输入、上游梯度和训练算子链，先做一次数值对拍，再交替测 7 次，报告设备事件计时中位数。DSA 包含注意力与索引器的两路压缩，以及注意力、索引器和压缩反向，计时范围从压缩开始到输入梯度输出。mHC 两边用同一个 SiLU 连接聚合与残差更新，计时到反向梯度完成。数值验证比较输出和所有梯度，DSA 另比对 Top-K 选择和 KL 标量。

从仓库根目录在装好 Flash Train Torch 绑定的环境中执行：

```bash
bench=$(mktemp --suffix=.py)
awk '/^<!-- v4-flash-benchmark:begin -->$/{copy=1; next} /^<!-- v4-flash-benchmark:end -->$/{copy=0} copy && !/^```/{print}' docs/usage.md > "$bench"
USE_DETERMINISTIC=0 PYTHONPATH="$PWD/benchmarks${PYTHONPATH:+:$PYTHONPATH}" python3 "$bench" dsa
USE_DETERMINISTIC=0 PYTHONPATH="$PWD/benchmarks${PYTHONPATH:+:$PYTHONPATH}" python3 "$bench" mhc
```

<details>
<summary>组合前向、反向、数值对拍和计时代码</summary>

<!-- v4-flash-benchmark:begin -->
```python
import argparse
import json
from statistics import median

import torch
import flash_train.torch as ft
from ftrain_bench.ops.csa_compressor_fwd import _torch_compressor
from ftrain_bench.ops.proj_rms_compute_h_fwd import _torch_compute_h
from ftrain_bench.ops.sinkhorn_fwd import _torch_sinkhorn

S, R, K, W = 4096, 4, 512, 128
H, D, IH, ID = 64, 512, 64, 128
N, C, ITERS = 4, 4096, 20
BF16, FP32 = torch.bfloat16, torch.float32
device = "cuda"
DSA = ft.DSA


def data(*shape, dtype=BF16, scale=0.15):
    return (torch.randn(shape, device=device) * scale).to(dtype)


def dsa_inputs():
    q, kv, sink = data(S, H, D), data(S, D), data(H, dtype=FP32)
    iq, iw = data(S, IH, ID), data(S, IH, scale=0.5)
    ca = (data(S, 2 * D), data(S, 2 * D), data(R, 2 * D, dtype=FP32))
    ci = (data(S, 2 * ID), data(S, 2 * ID), data(R, 2 * ID, dtype=FP32))
    return (q, kv, sink, iq, iw, *ca, *ci), data(S, H, D, scale=0.5)


def dsa_step(inputs, dout, fused):
    q, kv, sink, iq, iw, akv, ascore, aape, ikv, iscore, iape = inputs
    prefix = torch.tensor([0, S], device=device, dtype=torch.int32)
    comp_prefix = torch.tensor([0, S // R], device=device, dtype=torch.int32)
    if fused:
        ck = DSA.csa_compressor_forward_wrapper(
            akv, ascore, aape, prefix, comp_prefix, R, D, 2, S // R
        )["out"]
        ik = DSA.csa_compressor_forward_wrapper(
            ikv, iscore, iape, prefix, comp_prefix, R, ID, 2, S // R
        )["out"]
    else:
        ck = _torch_compressor(akv, ascore, aape, R, D, 2).to(BF16)
        ik = _torch_compressor(ikv, iscore, iape, R, ID, 2).to(BF16)
    rows = torch.arange(S, dtype=torch.int32, device=device)
    with torch.no_grad():
        limits = (rows + 1) // R
        if fused:
            scores = DSA.indexer_forward_wrapper(
                iq[None], ik[None, :, None], iw[None], ratio=R, sm_scale=ID**-0.5
            )["scores"][0]
            ids = DSA.indexer_top_k_wrapper(scores, limits, K, return_val=True)[
                "indices"
            ]
        else:
            # Chunk the query axis to bound the [Q, IH, S/R] temporary.
            ik_fp32 = ik.float()
            scores = torch.cat(
                [
                    (
                        (
                            torch.einsum("qhd,kd->qhk", a.float(), ik_fp32) * ID**-0.5
                        ).relu()
                        * b.float().unsqueeze(-1)
                    ).sum(1)
                    for a, b in zip(iq.split(256), iw.split(256), strict=True)
                ]
            )
            valid_cols = torch.arange(S // R, device=device)[None, :] < limits[:, None]
            vals, ids = scores.masked_fill(~valid_cols, -torch.inf).topk(K)
            ids = ids.to(torch.int32).masked_fill(~vals.isfinite(), -1)
        sliding = rows[:, None] - torch.arange(
            W - 1, -1, -1, device=device, dtype=torch.int32
        )
        sliding = (sliding + S // R).masked_fill(sliding < 0, -1)
        indices = torch.cat((ids, sliding), dim=1)
    pool = torch.cat((ck, kv))
    scale = D**-0.5
    if fused:
        out, _, lse, index_lse = ft.sparse_attn_fwd_indexer(
            q, pool, sink, indices, softmax_scale=scale, indexer_topk=K
        )
        attn_grads = DSA.sparse_attention_backward_wrapper(
            q, pool, out, dout, lse, sink, indices, softmax_scale=scale
        )
        target = DSA.sparse_attn_target(
            q[None], ck[None], index_lse[None], ids[None], softmax_scale=scale
        )["target"]
        predict = DSA.sparse_indexer_predict(
            iq[None], ik[None], iw[None], ids[None], softmax_scale=ID**-0.5
        )["predict"]
        loss = (
            target * (target.clamp_min(1e-30).log() - predict.clamp_min(1e-30).log())
        ).sum() / S
        idx_grads = DSA.indexer_backward_sparse(
            iq[None], iw[None], ik[None], target, predict, ids[None], sm_scale=ID**-0.5
        )
        dkv = attn_grads["dkv"]
        ac = DSA.csa_compressor_backward_wrapper(
            akv, ascore, aape, prefix, comp_prefix, dkv[: S // R], R, D, 2
        )
        ic = DSA.csa_compressor_backward_wrapper(
            ikv, iscore, iape, prefix, comp_prefix, idx_grads["d_index_k"][0], R, ID, 2
        )
        grads = (
            attn_grads["dq"],
            dkv[S // R :],
            attn_grads["d_sink"],
            idx_grads["d_index_q"][0],
            idx_grads["d_weights"][0],
            *ac,
            *ic,
        )
        return out, grads, ids, loss
    all_out, all_targets, all_log_pred = [], [], []
    pool_fp32, ik_fp32 = pool.float(), ik.float()
    for begin in range(0, S, 256):
        batch = slice(begin, begin + 256)
        top = indices[batch]
        keys = pool_fp32[top.long().clamp_min(0)]
        logits = (
            torch.einsum("thd,tkd->thk", q[batch].float(), keys) * scale
        ).masked_fill(top[:, None] < 0, -torch.inf)
        probs = torch.cat(
            (logits, sink[None, :, None].expand(logits.shape[0], -1, -1)), dim=-1
        ).softmax(-1)[..., :-1]
        all_out.append(torch.einsum("thk,tkd->thd", probs, keys).to(BF16))
        valid = top[:, :K] >= 0
        compressed = logits[..., :K].detach().masked_fill(~valid[:, None], -1e30)
        all_targets.append((compressed.softmax(-1) * valid[:, None]).mean(1))
        keys_i = ik_fp32[top[:, :K].long().clamp_min(0)]
        raw = (
            torch.einsum("thd,tkd->thk", iq[batch].float(), keys_i) * ID**-0.5
        ).relu()
        score_i = (
            (raw * iw[batch].float().unsqueeze(-1)).sum(1).masked_fill(~valid, -1e30)
        )
        all_log_pred.append(score_i.log_softmax(-1))
    out = torch.cat(all_out)
    target, log_pred = torch.cat(all_targets), torch.cat(all_log_pred)
    loss = (target * (target.clamp_min(1e-30).log() - log_pred)).sum() / S
    grads = torch.autograd.grad((out, loss), inputs, (dout, torch.ones_like(loss)))
    return out, grads, ids, loss


def mhc_inputs():
    x = data(S, 1, N, C, scale=0.5)
    weight = data(N * (N + 2), N * C, dtype=FP32, scale=0.01)
    alphas = tuple(data(1, dtype=FP32, scale=0.1) for _ in range(3))
    bias = data(N * (N + 2), dtype=FP32)
    output_bias = data(C, dtype=FP32, scale=0.01)
    return (x, weight, *alphas, bias, output_bias), data(S, 1, N, C)


def mhc_step(inputs, dout, fused):
    x, weight, ap, ao, ar, bias, output_bias = inputs
    if fused:
        pre, post, logits, _ = ft.fused_proj_rms_compute_h(
            x.view(S, N * C), weight, ap, ao, ar, bias, N
        )
        mixing = ft.fused_sinkhorn(logits.view(S, 1, N, N), ITERS)
        pre, post, mixing = (value.to(x.dtype) for value in (pre, post, mixing))
        aggregate = ft.fused_h_aggregate(x, pre.view(S, 1, N))
        out = ft.fused_h_post_bda(
            mixing,
            x,
            post.view(S, 1, N),
            torch.nn.functional.silu(aggregate),
            output_bias,
        )
    else:
        pre, post, logits, _, _ = _torch_compute_h(
            x.view(S, N * C), weight, ap, ao, ar, bias, N, 1e-6, 1e-6
        )
        mixing, _ = _torch_sinkhorn(logits.view(S, 1, N, N), ITERS, 1e-6)
        pre, post, mixing = (value.to(x.dtype) for value in (pre, post, mixing))
        aggregate = (x.float() * pre.float().view(S, 1, N, 1)).sum(2).to(BF16)
        update = torch.nn.functional.silu(aggregate)
        out = (
            torch.einsum("sbij,sbic->sbjc", mixing.float(), x.float())
            + post.float().view(S, 1, N, 1)
            * (update.float() + output_bias)[..., None, :]
        ).to(BF16)
    return out, torch.autograd.grad(out, inputs, dout), None, None


def compare(actual, expected):
    out, grads, ids, loss = actual
    out_ref, grads_ref, ids_ref, loss_ref = expected
    select = None
    if ids is not None:
        select = (ids.sort(-1).values == ids_ref.sort(-1).values).float().mean().item()
        assert select >= 0.999, select
        torch.testing.assert_close(loss, loss_ref, rtol=0.03, atol=1e-7)
    errors = [
        ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()
        for a, b in zip((out, *grads), (out_ref, *grads_ref), strict=True)
    ]
    assert max(errors) < 0.01, errors
    return errors, select


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=("dsa", "mhc"))
    args = parser.parse_args()
    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = False
    inputs, dout = dsa_inputs() if args.case == "dsa" else mhc_inputs()
    step = dsa_step if args.case == "dsa" else mhc_step
    ref_inputs = tuple(t.detach().requires_grad_() for t in inputs)
    fused_inputs = inputs if args.case == "dsa" else ref_inputs
    got = step(fused_inputs, dout, True)
    torch.cuda.synchronize()
    print("Flash Train correctness run finished", flush=True)
    ref = step(ref_inputs, dout, False)
    errors, selected = compare(got, ref)
    del got, ref
    print(
        json.dumps(
            dict(case=args.case, relative_l2=errors, selection_agreement=selected)
        ),
        flush=True,
    )
    samples = {True: [], False: []}
    for repeat in range(7):
        for fused in (True, False) if repeat % 2 == 0 else (False, True):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            start.record()
            step(fused_inputs if fused else ref_inputs, dout, fused)
            end.record()
            end.synchronize()
            samples[fused].append(start.elapsed_time(end))
    print(
        json.dumps(
            dict(
                case=args.case,
                gfx=torch.cuda.get_device_properties(0).gcnArchName,
                flash_train_ms=median(samples[True]),
                torch_ms=median(samples[False]),
                flash_train_samples_ms=samples[True],
                torch_samples_ms=samples[False],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
```
<!-- v4-flash-benchmark:end -->

</details>

逐算子 L1–L4 使用原有基准入口。以下命令在 `benchmarks/` 下重测同样的查询头数和头维。L2–L4 需要已成功构建的 `ftrain_bench_c`。在 `upstream/zhipu` 的 `dc33244` 上，原生基准目标启用 gfx936 时会因缺少 GDN/GDN2 符号而链接失败。上面的 Python 组合基准只依赖 Torch 绑定。

```bash
result_dir=$(mktemp -d)
python3 -m ftrain_bench run --op sparse_attn_fwd --precision bf16 --shapes 4096x64x512 --out "$result_dir"
python3 -m ftrain_bench cbench --op sparse_attn_fwd --precision bf16 --shapes 4096x64x512 \
    --bin ../build/bin/ftrain_bench_c --baseline "$result_dir"/sparse_attn_fwd-bf16-*.json --out "$result_dir"
```

各家族的 PyTorch 参考、固定样本和 `(rtol, atol)` 见 [benchmark 注册模块](../benchmarks/ftrain_bench/ops/)。压紧、rank-row 和注意力布局的离散结果按整数或布尔值精确比对。普通 Top-K 对拍检查分数、索引唯一性和回取值，同分次序以 API 契约为准。BF16 独立 compute-H 反向使用已舍入的前向保存值，与同样保存状态的 Torch 参考对拍可运行 [`torch_proj_rms_compute_h_bwd_test.py`](../tests/python/torch_proj_rms_compute_h_bwd_test.py)。C API 异步提交设备工作，设备缓冲区和 workspace 应保留到执行流完成。

---

## 2. 便利 C API（flash_train.h）

一个函数覆盖"拼参数→选实现→执行"全过程，等价于第 3 节的分阶段流程写一遍样板：

```c
#include <flash_train/flash_train.h>

FTrainStatus status = ftrainGemm(a, b, c, d, alpha, beta,
                                 FTRAIN_NUMERIC_TYPE_FP32,
                                 workspace, workspace_bytes, stream);
```

| 参数 | 要求 |
|---|---|
| `a`/`b`/`c`/`d` | 秩 2 设备 Tensor 视图（`FTrainStorageView`）；`c` 内存可为 `NULL`（跳过 `β·c`） |
| `alpha`/`beta` | 宿主机标量 Tensor（秩 0） |
| `compute_type` | 计算精度 |
| `workspace`/`workspace_bytes` | 推荐实现所需 workspace（当前 FP32 内核为 0，传 `NULL, 0` 即可） |
| `stream` | 执行流；函数不同步，返回后设备内存须保持有效直至该流完成 |

状态码语义与分阶段 API 完全一致：`FTRAIN_STATUS_INVALID_ARGUMENT`（参数不一致/workspace 不足）、`FTRAIN_STATUS_UNSUPPORTED`（无实现满足参数）、`FTRAIN_STATUS_SUCCESS`。失败详情可用 `ftrainGetLastStatus()` 查询。

---

## 3. 通用 C API（common.h）

分阶段 API 把**一次性的描述**与**每次调用的数据**分开，Plan 建好后在循环外复用：

```c
/* ---- 一次性：拓扑描述与匹配 ---- */
FTrainPattern pattern;  ftrainPatternCreate(&pattern);
FTrainTensorId a,b,c,d,alpha,beta;  FTrainGemmOpId gemm;
ftrainPatternAddTensor(pattern, &a);      /* ×6，顺序任意 */
/* ... */
ftrainPatternAddGemm(pattern, &gemm, a, b, c, d, alpha, beta);

FTrainOps ops;  ftrainOpsCreate(&ops, pattern);
ftrainPatternDestroy(pattern);            /* Ops 不依赖 Pattern 存活 */

/* ---- 每个形状一次：参数与计划 ---- */
FTrainArgs args;  ftrainArgsCreate(&args, ops);
ftrainArgsSetTensor(args, a, view_a);     /* ×6 */
ftrainArgsSetGemm(args, gemm, FTRAIN_NUMERIC_TYPE_FP32);

FTrainPlan plan;  ftrainPlanCreate(&plan, args);

/* ---- 每次迭代：按预算挑一个并执行 ---- */
uint64_t n, bytes;
ftrainPlanGetNumPrimitives(plan, &n);
for (uint64_t i = 0; i < n; ++i) {
    const char* name;  ftrainPlanGetPrimitiveName(plan, i, &name);  /* 甄别/日志用 */
    ftrainPlanGetPrimitiveRequiredWorkspaceBytes(plan, i, &bytes);
    if (bytes <= my_budget) { ftrainPlanExecutePrimitive(plan, i, ws, my_budget, stream); break; }
}

ftrainPlanDestroy(plan);  ftrainArgsDestroy(args);  ftrainOpsDestroy(ops);
```

### 需要知道的规则

- **匹配**：`ftrainOpsCreate` 把用户 Pattern 与库内受支持拓扑做结构同构匹配，忽略加入顺序；不匹配返回 `FTRAIN_STATUS_UNSUPPORTED`。
- **Plan 内容**：创建成功即保证至少一个可用 Primitive；primitive 0 是推荐默认。库里会返回全部可用实现（best-first），你按 workspace 预算遍历挑选。
- **生命周期**：Plan/Primitive 在创建后与源 Ops/Args 解耦；Tensor 内存不托管，异步执行期间须保持有效。
- **状态查询**：任何调用失败后 `ftrainGetLastStatus()` 返回线程局部的最近状态。

### 环境变量

进程级开关集中声明在 `env.h`：

| 变量 | 作用 |
|---|---|
| `FTRAIN_ENABLED_PRIMITIVES` / `FTRAIN_DISABLED_PRIMITIVES` | 按名字允许/禁止实现 |
| `FTRAIN_DISABLED_FINDERS` | 按名字禁用选择启发式 |
| `FTRAIN_DISABLE_CACHE` | 关闭选择缓存（调试用） |
| `FTRAIN_KDA_SAVE_QKN` / `FTRAIN_KDA_SAVE_H` / `FTRAIN_KDA_KEEP_STATE` / `FTRAIN_KDA_DEV` | KDA 调试开关，训练不需要，见第 1 节"KDA 调试开关" |
| `FTRAIN_LOG_LEVEL` | 日志级别：OFF / ERROR / WARNING（默认）/ INFO / DEBUG / TRACE |

日志级别按**记录频率**分层：

| 级别 | 语义 | 典型内容 |
|---|---|---|
| ERROR / WARNING | 罕见故障与自动恢复 | 初始化失败、回退到次优实现 |
| INFO | 生命周期关键决策 | 初始化配置、plan 选择结果 |
| DEBUG | 偶发诊断细节 | cache 命中/未命中、候选淘汰原因 |
| TRACE | 逐次调用详单 | 每次执行的 kernel 名、shape、耗时（高频，会明显拖慢执行） |

输出到 stderr，格式 `[时间][ftrain][pid=N][tid=N][级别] 消息`；进程首次打日志时读取一次环境变量，之后不再重读。消息体为 printf 语法；自定义类型写一个 `toLogText(ftrain::log::Buffer&, const T&)` 重载（向 Buffer 写入，可多次、按序拼接，返回值忽略），即可在 `%s` 位置直接传入：`FTRAIN_LOG(Level::kInfo, "order=%s", order)`。
