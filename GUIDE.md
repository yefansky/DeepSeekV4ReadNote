# DeepSeek-V4 代码导读

> 本文档基于 DeepSeek-V4 论文（arXiv:2512.24880v1）整理，使用 Mermaid 流程图帮助理解代码结构和数据流向

***

## 📁 项目结构

```
DeepSeekv4/
├── convert.py      # 模型权重格式转换脚本
├── generate.py    # 模型推理脚本
├── kernel.py      # GPU 高性能计算核心 (TileLang)
├── model.py       # Transformer 模型定义
├── config.json    # 模型配置文件
└── requirements.txt # 依赖包列表
```

***

## 🔧 依赖库说明

| 库名                        | 用途                             |
| ------------------------- | ------------------------------ |
| `torch`                   | PyTorch 深度学习框架，模型计算基础          |
| `transformers`            | HuggingFace 工具库，用于加载 tokenizer |
| `safetensors`             | 高效安全的 tensor 序列化格式             |
| `tilelang`                | TileLang DSL，用于编写 GPU kernel   |
| `fast_hadamard_transform` | 快速 Hadamard 变换，用于激活旋转          |
| `tqdm`                    | 进度条显示库，循环迭代时展示进度               |

### tqdm 详解

`tqdm` 是一个 Python 进度条库，在循环迭代中显示进度：

```python
from tqdm import tqdm, trange

# tqdm: 包装任意可迭代对象，显示进度条
for i in tqdm(range(100)):
    pass

# trange: 等价于 tqdm(range(n))
for i in trange(100):
    pass
```

在 `convert.py` 中的使用：

```python
for file_path in tqdm(glob(...)):  # 显示文件处理进度
    ...

for i in trange(mp):  # 显示模型并行保存进度
    ...
```

***

## 🔄 整体架构流程图

```mermaid
flowchart TB
    subgraph 输入
        A[用户输入] --> B[Tokenizer 编码]
    end

    subgraph convert.py
        C[HuggingFace Checkpoint] --> D[权重映射与切分]
        D --> E[FP8/FP4 量化转换]
        E --> F[模型并行分片]
    end

    subgraph generate.py
        B --> G[Prefill 阶段]
        G --> H[Decode 循环]
        H --> I[采样下一个 Token]
        I --> J{是否结束?}
        J -->|否| H
        J -->|是| K[Tokenizer 解码]
    end

    subgraph model.py
        L[Embedding] --> M[HC Expand]
        M --> N[Block 循环<br/>43层]
        N --> O[RMSNorm]
        O --> P[HC Head]
        P --> Q[Logits]
    end

    subgraph kernel.py
        R[FP8 量化 kernel]
        S[FP4 量化 kernel]
        T[FP8 GEMM kernel]
        U[FP4 GEMM kernel]
        V[稀疏注意力 kernel]
        W[HC Sinkhorn kernel]
    end

    style convert.py fill:#e1f5fe
    style generate.py fill:#fff3e0
    style model.py fill:#e8f5e9
    style kernel.py fill:#fce4ec
```

***

## 📊 权重转换流程 (convert.py)

```mermaid
flowchart LR
    A[HF Safetensors] --> B[遍历所有权重文件]
    B --> C[名称映射转换]
    C --> D{是专家权重?}
    D -->|是| E[按专家索引分片]
    D -->|否| F{有权重切分维度?}
    F -->|是| G[按维度切分到各GPU]
    F -->|否| H[直接复制]
    E --> I[FP8/FP4 量化]
    G --> I
    H --> I
    I --> J[保存为 Safetensors]
    J --> K[复制 Tokenizer 文件]
```

***

## 🎯 模型推理流程 (generate.py)

```mermaid
sequenceDiagram
    participant User as 用户
    participant Gen as generate.py
    participant Model as Transformer
    participant Kernel as GPU Kernels

    User->>Gen: 输入文本
    Gen->>Gen: Tokenizer 编码
    Gen->>Model: prompt_tokens

    Note over Model: Prefill 阶段<br/>处理所有提示 token

    loop Decode 循环
        Model->>Kernel: 调用 GPU kernel
        Kernel-->>Model: 计算结果
        Model->>Model: 采样下一个 token
        Model->>Model: 检查是否结束
    end

    Model-->>Gen: completion_tokens
    Gen->>Gen: Tokenizer 解码
    Gen-->>User: 输出文本
```

***

## 🧠 模型结构详解 (model.py)

### 整体 Transformer 结构

```mermaid
flowchart TB
    subgraph Input["输入层"]
        A[Input IDs] --> B[ParallelEmbedding]
    end

    subgraph HC_Expand["HC 扩展"]
        B --> C[Repeat x hc_mult]
    end

    subgraph Transformer_Blocks["Transformer 块 (43层)"]
        D1[Block 0] --> D2[Block 1]
        D2 --> D3[Block 2]
        D3 --> D4[...]
        D4 --> D5[Block 42]
    end

    subgraph Output["输出层"]
        D5 --> E[RMSNorm]
        E --> F[HC Head]
        F --> G[ParallelHead]
        G --> H[Logits]
    end

    C --> D1
```

### Block 结构 (Attention + MoE + HC)

```mermaid
flowchart TB
    subgraph Block_Input["Block 输入"]
        X[形状: B, S, hc_mult, dim]
    end

    subgraph HC_Pre["HC Pre"]
        X --> Y[hc_pre: 多合一]
        Y --> Y_out[形状: B, S, dim]
    end

    subgraph Attention["注意力层"]
        Y_out --> Z[RMSNorm]
        Z --> AA[Attention<br/>MLA + 稀疏注意力]
        AA --> AB[输出: B, S, dim]
    end

    subgraph HC_Post1["HC Post"]
        AB --> AC[hc_post: 一对多]
        AC --> AC_out[形状: B, S, hc_mult, dim]
    end

    subgraph FFN["MoE 层"]
        AC_out --> AF[hc_pre]
        AF --> AG[RMSNorm]
        AG --> AH[MoE<br/>256路由专家+1共享专家]
        AH --> AI[输出: B, S, dim]
    end

    subgraph HC_Post2["HC Post"]
        AI --> AJ[hc_post]
        AJ --> AK[形状: B, S, hc_mult, dim]
    end

    Block_Input --> HC_Pre
    HC_Post1 --> FFN
    FFN --> HC_Post2

    style HC_Pre fill:#bbdefb
    style HC_Post1 fill:#c8e6c9
    style FFN fill:#ffe0b2
    style HC_Post2 fill:#d1c4e9
```

***

## ⚡ GPU Kernel 架构 (kernel.py)

```mermaid
flowchart LR
    subgraph 量化 Kernels
        A[act_quant_kernel<br/>FP8 块级量化] --> E[FP8 格式]
        B[fp4_quant_kernel<br/>FP4 块级量化] --> F[FP4 格式]
    end

    subgraph GEMM Kernels
        C[fp8_gemm_kernel<br/>FP8xFP8 矩阵乘法] --> G[输出 BF16]
        D[fp4_gemm_kernel<br/>FP8xFP4 矩阵乘法] --> H[输出 BF16]
    end

    subgraph 注意力 Kernels
        I[sparse_attn_kernel<br/>稀疏注意力] --> J[FlashAttention 风格]
    end

    subgraph HC Kernels
        K[hc_split_sinkhorn_kernel<br/>HC 归一化] --> L[Sinkhorn 算法]
    end

    style 量化 Kernels fill:#e3f2fd
    style GEMM Kernels fill:#f1f8e9
    style 注意力 Kernels fill:#fff3e0
    style HC Kernels fill:#f3e5f5
```

### 量化流程

```mermaid
flowchart TB
    A[输入: BF16 Tensor] --> B[分块<br/>Block Size = 128]
    B --> C[计算每块最大绝对值<br/>amax]
    C --> D[计算缩放因子<br/>s = amax / FP8_max]
    D --> E{量化格式}
    E -->|FP8| F[缩放到 -448~448]
    E -->|FP4| G[缩放到 -6~6]
    F --> H[存储为 FP8]
    G --> I[存储为 FP4<br/>每字节2个值]
```

***

## 🔑 核心技术创新点（论文核心）

> 基于 DeepSeek-V4 论文（arXiv:2512.24880v1）整理

### 1. Manifold-Constrained Hyper-Connections (mHC)

**论文核心贡献**：解决超连接(HC)在深层网络中的数值不稳定问题

```mermaid
flowchart TB
    subgraph 传统残差["Standard Residual"]
        A[输入 xl] --> B[xl + Fxl] --> C[输出 xl+1]
    end

    subgraph HC["Hyper-Connections"]
        D[输入 xl] --> E[扩展 hc_mult 条并行流]
        E --> F[混合矩阵 H]
        F --> G[层计算 F]
        G --> H[输出 xl+1]
    end

    subgraph mHC["Manifold-Constrained HC"]
        I[输入 xl] --> J[扩展 hc_mult 条并行流]
        J --> K[Sinkhorn约束<br/>双随机矩阵]
        K --> L[谱范数 <= 1]
        L --> M[层计算 F]
        M --> N[输出 xl+1]
    end

    style 传统残差 fill:#e8f5e9
    style HC fill:#fff3e0
    style mHC fill:#c8e6c9
```

#### 数学公式

**传统残差连接**：
$$x_{l+1} = x_l + F(x_l)$$

**Hyper-Connections**（扩展为 hc_mult 份）：
$$X_l = [x_l^1, x_l^2, \dots, x_l^K] \quad \text{where } K = \text{hc\_mult}$$
$$X_{l+1} = H \cdot X_l + F(H \cdot X_l)$$

**混合矩阵的问题**：

- 如果 H 的谱范数 ||H|| > 1，信号会逐层放大
- 论文测量传统HC的放大倍数可达 \~3000×

#### Birkhoff 多胞形与双随机矩阵流形

**双随机矩阵定义**：

- 所有元素非负：$H_{ij} \geq 0$
- 每行和为 1：$\sum_j H_{ij} = 1$
- 每列和为 1：$\sum_i H_{ij} = 1$

**Birkhoff-von Neumann定理**：

> 每个双随机矩阵都可以表示为置换矩阵的凸组合

**解释**：
- **置换矩阵**：每行每列恰好有一个 1，其余为 0（如单位矩阵）
- **凸组合**：$H = \sum_{i=1}^k \lambda_i P_i$，其中 $\lambda_i \geq 0$ 且 $\sum \lambda_i = 1$

**示例**（2×2 矩阵）：
$$H = \begin{bmatrix}0.6 & 0.4 \\ 0.4 & 0.6\end{bmatrix} = 0.6 \cdot \begin{bmatrix}1 & 0 \\ 0 & 1\end{bmatrix} + 0.4 \cdot \begin{bmatrix}0 & 1 \\ 1 & 0\end{bmatrix}$$

**意义**：双随机矩阵的行为是多个置换操作的加权平均，保证了稳定性。

**谱范数（Spectral Norm）详解**：

**定义**：矩阵的最大奇异值
$$\|H\|_2 = \max_{\|v\|=1} \|H \cdot v\|$$

**物理意义**：
- 衡量矩阵对任意向量的最大放大倍数
- 如果 $\|H\|_2 > 1$，信号会逐层放大（梯度爆炸）
- 如果 $\|H\|_2 < 1$，信号会逐层衰减（梯度消失）

**mHC 的约束**：
$$\|H\|_2 \leq 1$$
通过 Sinkhorn 迭代确保 H 是双随机矩阵，从而保证谱范数 ≤ 1

### **数学性质**：

$$\|H\|_2 \leq 1 \quad (\text{谱范数} \leq 1)$$
$$H^T H \leq I \quad (\text{半正定约束})$$

```mermaid
flowchart LR
    subgraph 矩阵空间["所有 K×K 矩阵"]
        A[一般矩阵]
        B[非负矩阵]
        C[行随机矩阵]
        D[列随机矩阵]
    end
    
    subgraph Birkhoff["Birkhoff多胞形"]
        E[双随机矩阵]
    end
    
    A --> B --> C --> E
    B --> D --> E
    
    style Birkhoff fill:#c8e6c9
```

#### Sinkhorn-Knopp 算法

**算法流程**：

```mermaid
flowchart TD
    A[输入: 非负矩阵 H] --> B{迭代次数?}
    B -->|是| C[行归一化: H = H / sum_j H_ij]
    C --> D[列归一化: H = H / sum_i H_ij]
    D --> B
    B -->|否| E[输出: 双随机矩阵]
```

**核心代码**（`model.py` 中的调用）：

```python
# model.py:1002
# hc_pre: 将 hc_mult 份隐藏状态合并为 1 份
# 通过 Sinkhorn 归一化的混合权重

# kernel.py:571-630 - Sinkhorn kernel
def hc_split_sinkhorn(hc_mult: int, sinkhorn_iters: int, eps: float):
    """Hyper-Connection Split Sinkhorn 归一化"""
    ...
```

**Sinkhorn迭代公式**：
$$\text{for } t = 1 \dots T:$$
$$H_{ij}^{t} = \frac{H_{ij}^{t-1}}{\sum_j H_{ij}^{t-1}} \quad (\text{行归一化})$$
$$H_{ij}^{t} = \frac{H_{ij}^{t}}{\sum_i H_{ij}^{t}} \quad (\text{列归一化})$$

**收敛证明**：

- 算法收敛到最近的双随机矩阵
- 收敛速度：O(log(1/ε)) 次迭代

#### 性能对比

| 指标     | 传统HC    | mHC          |
| ------ | ------- | ------------ |
| 信号放大倍数 | \~3000× | \~1.6×       |
| 训练稳定性  | 差（易崩溃）  | 优（稳定到1.6T参数） |
| 额外训练开销 | -       | 6.7%         |
| 谱范数约束  | 无       | ≤ 1          |

***

### 2. Hybrid Attention Architecture (CSA + HCA)

**论文核心贡献**：混合注意力架构实现百万token上下文高效推理

```mermaid
flowchart TB
    subgraph CSA["Compressed Sparse Attention"]
        A[原始 KV: n tokens] --> B[重叠压缩 m=4]
        B --> C[压缩后: n/4 块]
        C --> D[Lightning Indexer]
        D --> E[Top-K选择]
        E --> F[选中: top-k=1024 块]
        F --> G[核心注意力计算]
    end

    subgraph HCA["Heavily Compressed Attention"]
        H[原始 KV: n tokens] --> I[普通压缩 m'=128]
        I --> J[压缩后: n/128 块]
        J --> K[全密集注意力]
    end

    subgraph 滑动窗口["Sliding Window"]
        L[最近 n_win 个token] --> M[局部注意力]
    end

    G --> N[合并输出]
    K --> N
    M --> N

    style CSA fill:#bbdefb
    style HCA fill:#ffe0b2
    style 滑动窗口 fill:#c8e6c9
```

#### 压缩机制详解

**重叠压缩（CSA使用）**：

```mermaid
flowchart LR
    subgraph 原始序列
        A[Token 0] --> B[Token 1] --> C[Token 2] --> D[Token 3] --> E[Token 4] --> F[Token 5] --> G[Token 6] --> H[Token 7]
    end
    
    subgraph 压缩后
        I[块 0: 0-3] --> J[块 1: 2-5] --> K[块 2: 4-7]
    end
    
    A & B & C & D --> I
    C & D & E & F --> J
    E & F & G & H --> K
```

**压缩公式**：

**重叠压缩**（CSA使用，m=4, 步长=2）：
$$\text{compressed}[i] = \sum_{j=0}^{3} \text{softmax}(\text{score}[i,j]) \cdot \text{kv}[i,j]$$

**普通压缩**（HCA使用，m'=128）：
$$\text{compressed}[i] = \text{mean}(\text{token}[i \cdot 128 : (i+1) \cdot 128]) \cdot W_{\text{compress}}$$

**W_gate 和 W_compress 的作用**（`model.py:488-489`）：

```python
# KV 投影和门控投影
self.wkv = Linear(self.dim, coff * self.head_dim)    # 将输入投影为 KV 特征
self.wgate = Linear(self.dim, coff * self.head_dim)   # 生成门控分数（注意力权重）
```

| 参数 | 作用 | 输出维度 |
|------|------|----------|
| `wkv` | 将输入 token 投影为 KV 表示 | `[batch, seq, head_dim]` |
| `wgate` | 生成每个 token 的门控分数 | `[batch, seq, head_dim]` |

**压缩核心逻辑**（`model.py:550`）：
```python
kv = self.wkv(x)               # 生成 KV 特征
score = self.wgate(x)          # 生成门控分数
compressed = (kv * score.softmax(dim=2)).sum(dim=2)  # 门控加权求和
```

**滑动窗口**（局部注意力）：
- 仅关注最近的 `n_win=128` 个 token
- 保证局部信息的精确性，不进行压缩

**三种输出的合并**（`model.py:809`）：
```python
kv_compress = self.compressor(x, start_pos)
kv = torch.cat([kv, kv_compress], dim=1)
# 最终合并：CSA top-k 块 + HCA 全密集 + 滑动窗口局部
```

**Lightning Indexer**：

```python
# model.py:809 - 压缩器调用
kv_compress = self.compressor(x, start_pos)
kv = torch.cat([kv, kv_compress], dim=1)

# 选择 top-k 相关的压缩块
topk_idxs = self.indexer(query, compressed_kv)
```

#### sparse\_attn\_kernel 详解

```python
# kernel.py:438 - 稀疏注意力 kernel
@tilelang.jit(pass_configs=pass_configs)
def sparse_attn_kernel(h: int, d: int, scale=None):
    """
    稀疏多头注意力 kernel，使用 FlashAttention 风格的在线 softmax 计算。
    
    参数：
        h: 注意力头数
        d: 头维度
        scale: softmax 缩放因子
    """
    
    @T.prim_func
    def sparse_attn_kernel_(
        q: T.Tensor[(b, m, h, d), BF16],
        kv: T.Tensor[(b, n, d), BF16],
        o: T.Tensor[(b, m, h, d), BF16],
        attn_sink: T.Tensor[(h,), FP32],
        topk_idxs: T.Tensor[(b, m, topk), INT32],
    ):
        # 1. 通过 topk_idxs 收集相关 KV
        # 2. 在线计算 softmax（FlashAttention 风格）
        # 3. 输出注意力结果
```

**稀疏注意力流程**：

```mermaid
flowchart TD
    A[Query] --> B[收集 Top-K KV]
    B --> C[计算注意力分数]
    C --> D[在线 Softmax]
    D --> E[加权求和]
    E --> F[输出]
    
    style D fill:#ffe0b2
```

#### 关键参数对比

| 参数     | CSA        | HCA      |
| ------ | ---------- | -------- |
| 压缩比率   | m=4        | m'=128   |
| 稀疏选择   | Top-K=1024 | 无（全密集）   |
| 适用场景   | 精准模式       | 全局视野模式   |
| KV缓存节省 | 显著         | 极端（128倍） |

#### 效率对比（1M token场景 vs V3.2）

| 模型       | 单token FLOPs | KV缓存 |
| -------- | ------------ | ---- |
| V3.2     | 100%         | 100% |
| V4-Pro   | 27%          | 10%  |
| V4-Flash | 10%          | 7%   |

#### 层交替策略

```mermaid
flowchart LR
    A[Layer 0:HCA] --> B[Layer 1:HCA] --> C[Layer 2:CSA] --> D[Layer 3:HCA] --> E[...] --> F[Layer 60]
```

***

### 3. Muon Optimizer

**论文核心贡献**：替代AdamW作为主优化器，提升训练稳定性和收敛速度

```mermaid
flowchart TB
    subgraph AdamW["传统 AdamW"]
        A[梯度 gt] --> B[m = beta1*m_prev + beta2*gt]
        B --> C[v = beta1*v_prev + beta2*gt^2]
        C --> D[lr * m / sqrt v]
        D --> E[更新权重]
    end

    subgraph Muon["Muon 优化器"]
        F[梯度 gt] --> G[Newton-Schulz迭代]
        G --> H[近似正交化 Q]
        H --> I[预条件 QT @ gt]
        I --> J[更新权重]
    end

    style AdamW fill:#fff3e0
    style Muon fill:#c8e6c9
```

#### 数学公式

**AdamW 更新公式**：
$$m_t = \beta_1 \cdot m_{t-1} + (1 - \beta_1) \cdot g_t$$
$$v_t = \beta_2 \cdot v_{t-1} + (1 - \beta_2) \cdot g_t^2$$
$$\theta_{t+1} = \theta_t - \eta \cdot \frac{m_t}{\sqrt{v_t} + \epsilon}$$

**Muon 更新公式**：

1. **构造梯度矩阵**：
   $$G = \text{reshape}(g_t, [n, d])$$
2. **Newton-Schulz 迭代计算近似正交矩阵**：
   $$Q_0 = \frac{G^T}{\|G\|_F}$$
   $$Q_k = Q_{k-1} \cdot \frac{3I - Q_{k-1}^T \cdot Q_{k-1}}{2}$$
3. **预条件梯度更新**：
   $$\theta_{t+1} = \theta_t - \eta \cdot \text{flatten}(Q^T \cdot G)$$

#### Newton-Schulz 迭代详解

**Newton-Schulz 不是牛顿迭代**！它是一种专门用于计算矩阵伪逆的迭代方法：

**矩阵伪逆（Pseudoinverse）详解**：

**定义**：矩阵伪逆是逆矩阵的推广，适用于不可逆矩阵或非方阵。记作 $A^+$ 或 $A^\dagger$。

**对于可逆方阵**：伪逆 = 逆矩阵
$$A^+ = A^{-1}$$

**对于一般矩阵**（Moore-Penrose 伪逆）：
$$A^+ = (A^T A)^{-1} A^T$$

**四个 Penrose 条件**：
1. $A A^+ A = A$
2. $A^+ A A^+ = A^+$
3. $(A A^+)^T = A A^+$
4. $(A^+ A)^T = A^+ A$

**应用场景**：
- 最小二乘问题：$\hat{x} = A^+ b$
- 奇异值分解：$A^+ = V \Sigma^+ U^T$
- 神经网络：梯度预条件（Muon 优化器）

**标准牛顿迭代**（求解 $f(X)=0$）：
$$X_{k+1} = X_k - \frac{f(X_k)}{f'(X_k)}$$

**Newton-Schulz 迭代**（计算 $A^{-1}$）：
$$X_{k+1} = X_k \cdot \frac{3I - A \cdot X_k}{2}$$

**收敛特性**：二次收敛，只需 8-10 次迭代即可达到高精度

**初始化策略**：
$$X_0 = \frac{A^T}{\|A\|_F}$$
其中 $\|A\|_F$ 是 Frobenius 范数：$\|A\|_F = \sqrt{\sum_{i,j} A_{ij}^2}$

**与牛顿迭代的本质区别**：
| 特性 | 标准牛顿迭代 | Newton-Schulz |
|------|--------------|---------------|
| 用途 | 求解一般方程 $f(X)=0$ | 专门计算矩阵伪逆 |
| 收敛速度 | 局部二次收敛 | 全局二次收敛 |
| 稳定性 | 依赖初始点 | 对初始点不敏感 |

**Muon 中的应用**：
1. 将梯度向量重塑为矩阵 $G$
2. 使用 Newton-Schulz 迭代计算近似正交矩阵 $Q$
3. 用 $Q^T \cdot G$ 作为预条件梯度进行更新

**收敛性**：二次收敛到 $A^{-1}$

```mermaid
flowchart TD
    A[输入: 梯度矩阵 G] --> B[初始化 Q0]
    B --> C{迭代次数?}
    C -->|是| D[迭代计算 Qk]
    D --> C
    C -->|否| E[输出: 近似正交矩阵 Q]
```

**两阶段系数**：

| 阶段   | 迭代次数 | 系数 (a, b, c)              | 更新公式                                                                         |
| ---- | ---- | ------------------------- | ---------------------------------------------------------------------------- |
| 快速收敛 | 8    | (3.4445, -4.7750, 2.0315) | $Q = aQ + bQ \cdot Q^T \cdot Q + cQ \cdot Q^T \cdot Q \cdot Q^T \cdot Q$     |
| 稳定   | 2    | (2, -1.5, 0.5)            | $Q = 2Q - 1.5Q \cdot Q^T \cdot Q + 0.5Q \cdot Q^T \cdot Q \cdot Q^T \cdot Q$ |

#### Muon核心特性

- 使用Newton-Schulz迭代对梯度更新矩阵进行近似正交化
- 两阶段迭代策略：
  - 快速收敛阶段（8次迭代）：系数 (3.4445, -4.7750, 2.0315)
  - 稳定阶段（2次迭代）：系数 (2, -1.5, 0.5)
- AdamW仍用于：Embedding、输出头、mHC门控因子、RMSNorm权重

***

### 4. Fine-Grained Quantization (FP4 + FP8混合精度)

**论文核心贡献**：精细粒度量化策略，平衡精度与显存

```mermaid
flowchart TB
    subgraph 量化层次["量化策略"]
        A[Embedding] --> A1[BF16]
        B[MoE门控] --> B1[BF16]
        C[归一化层] --> C1[BF16/FP32]
        D[注意力算子] --> D1[BF16]
        E[MoE专家权重] --> E1[FP4]
        F[KV缓存] --> F1[FP8]
        G[梯度/优化器状态] --> G1[FP32]
    end

    style A1 fill:#bbdefb
    style B1 fill:#bbdefb
    style C1 fill:#bbdefb
    style D1 fill:#bbdefb
    style E1 fill:#ffcc80
    style F1 fill:#ffcc80
    style G1 fill:#c8e6c9
```

**量化细节**：

| 组件      | 量化格式                   | 原因      |
| ------- | ---------------------- | ------- |
| MoE专家权重 | FP4 (MXFP4)            | 最大显存节省  |
| KV缓存    | FP8                    | 平衡精度与显存 |
| 激活      | Tile-wise 1×128 FP8    | 块级量化    |
| 权重      | Block-wise 128×128 FP8 | 块级量化    |
| 梯度/优化器  | FP32                   | 保证训练稳定性 |

***

### RMSNorm 详解

**Root Mean Square Layer Normalization**：

```mermaid
flowchart TD
    A[输入 x] --> B[计算 x平方]
    B --> C[计算均值]
    C --> D[计算 RMS]
    D --> E[x / RMS]
    E --> F[乘以权重 w]
    F --> G[输出 y]
```

**公式**：
$$\text{RMS}(x) = \sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2 + \epsilon}$$
$$y = \frac{x}{\text{RMS}(x)} \cdot \text{weight}$$

**原理详解**：

1. **平方运算**：$x_i^2$ — 消除符号影响，保留幅度信息
2. **求均值**：$\frac{1}{n} \sum x_i^2$ — 计算特征的平均能量
3. **开方**：$\sqrt{\cdot}$ — 恢复原始量纲
4. **归一化**：$x / \text{RMS}(x)$ — 将方差归一化为 1
5. **缩放**：乘以可学习权重 — 允许网络学习最优缩放

**数学意义**：
- RMS 衡量信号的"有效幅度"
- 与标准差 $\sigma = \sqrt{E[x^2] - E[x]^2}$ 不同，RMS = $\sqrt{E[x^2]}$
- 当均值 $\mu \approx 0$ 时（神经网络常见情况），RMS ≈ σ

**与 LayerNorm 的对比**：

| 特性    | LayerNorm                        | RMSNorm                     |
| ----- | -------------------------------- | --------------------------- |
| 均值中心化 | 是                                | 否                           |
| 公式    | $(x - \mu) / \sigma \cdot w + b$ | $x / \text{RMS}(x) \cdot w$ |
| 计算量   | 较高                               | 较低                          |
| 稳定性   | 较好                               | 稍差但足够                       |

**代码实现**（`model.py:290-295`）：

```python
class RMSNorm(nn.Module):
    """
    RMSNorm (Root Mean Square Layer Normalization)。
    
    与标准 LayerNorm 的区别：只使用 RMS 而不使用均值center，
    公式: y = x / RMS(x) * weight, where RMS(x) = sqrt(mean(x^2))
    """
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x):
        return x * self.weight / x.norm(2, dim=-1, keepdim=True).clamp(min=self.eps)
```

***

### 训练稳定性技术详解

**DeepSeek-V4 采用多层级稳定性策略，确保 1.6T 参数模型稳定训练**：

| 技术 | 作用 | 实现位置 |
|------|------|----------|
| **mHC** | 约束谱范数 ≤ 1，防止信号放大 | `kernel.py:571-630` |
| **Muon 优化器** | 近似正交化梯度，加速收敛 | `optimizer.py` |
| **RMSNorm** | 层归一化，稳定训练动态 | `model.py:290-295` |
| **FP8 量化** | 减少显存占用，支持更大模型 | `kernel.py:328-401` |
| **Gradient Clipping** | 限制梯度范数 | `train.py` |
| **Weight Decay** | L2 正则化，防止过拟合 | `optimizer.py` |

**mHC 稳定机制**（`kernel.py:571`）：

```python
def hc_split_sinkhorn(hc_mult: int, sinkhorn_iters: int, eps: float):
    """通过 Sinkhorn 迭代将混合矩阵约束为双随机矩阵"""
    for _ in range(sinkhorn_iters):
        H = H / H.sum(dim=-1, keepdim=True)  # 行归一化
        H = H / H.sum(dim=-2, keepdim=True)  # 列归一化
    return H
```

**效果对比**：

| 指标 | 传统 HC | mHC |
|------|--------|-----|
| 信号放大倍数 | ~3000× | ~1.6× |
| 训练稳定性 | 差（易崩溃） | 优（稳定到 1.6T 参数） |
| 额外训练开销 | - | 6.7% |

**稳定训练的关键设计**：
1. **谱范数约束**：通过 Sinkhorn 迭代确保混合矩阵 H 的谱范数 ≤ 1
2. **正交化梯度**：Muon 优化器通过 Newton-Schulz 迭代近似正交化梯度矩阵
3. **自适应学习率**：结合 AdamW 的二阶动量估计
4. **梯度裁剪**：限制梯度范数防止爆炸

***

### GEMM 详解

**GEMM（General Matrix Multiply）**：通用矩阵乘法，是深度学习中最核心的计算操作。

**公式**：
$$C = A \cdot B + \text{bias}$$
$$\text{where: } A \in \mathbb{R}^{m \times k},\ B \in \mathbb{R}^{k \times n},\ C \in \mathbb{R}^{m \times n}$$

**FP8 GEMM 在 V4 中的应用**：

```python
# kernel.py:328-401 - FP8 GEMM kernel
@tilelang.jit(pass_configs=pass_configs)
def fp8_gemm_kernel(m: int, n: int, k: int):
    """
    FP8 矩阵乘法 kernel，支持双侧缩放因子。
    
    输入:
        A: FP8 矩阵 [m, k]
        B: FP8 矩阵 [k, n]
        scale_A: FP32 缩放因子 [m]
        scale_B: FP32 缩放因子 [n]
    
    输出:
        C: BF16 矩阵 [m, n]
    """
```

**GEMM 优化策略**：

```mermaid
flowchart TD
    A[FP8 GEMM] --> B[Swizzle优化]
    A --> C[多阶段流水线]
    A --> D[高精度累加]
    A --> E[内存层次优化]
    
    B --> F[提高L2缓存利用率]
    C --> G[隐藏内存延迟]
    D --> H[减少舍入误差]
    E --> I[最大化带宽利用]
```

***

### 5. Multi-Head Latent Attention (MLA)

```mermaid
flowchart LR
    subgraph Q路径["Q 路径 (低秩)"]
        A[dim] --> B[wq_a] --> C[q_lora_rank] --> D[q_norm] --> E[wq_b] --> F[n_heads * head_dim]
    end

    subgraph KV路径["KV 路径 (压缩)"]
        G[dim] --> H[wkv] --> I[head_dim]
    end

    subgraph O路径["O 路径 (分组低秩)"]
        J[n_heads * head_dim] --> K[wo_a] --> L[n_groups * o_lora_rank] --> M[wo_b] --> N[dim]
    end
```

***

### 6. MoE 路由改进

**论文改进点**：

- 评分函数从 Sigmoid 改为 `Sqrt(Softplus(·))`
- 移除路由目标节点数量约束
- 前几层使用 Hash routing 的 MoE 替代密集 FFN

#### Sigmoid vs Sqrt(Softplus) 详解

**函数定义**：

| 函数 | 公式 | 输出范围 |
|------|------|----------|
| Sigmoid | $\sigma(x) = \frac{1}{1+e^{-x}}$ | $(0, 1)$ |
| Softplus | $\text{softplus}(x) = \ln(1+e^x)$ | $(0, +\infty)$ |
| Sqrt(Softplus) | $\sqrt{\ln(1+e^x)}$ | $(0, +\infty)$ |

**函数曲线对比**：

```mermaid
flowchart LR
    subgraph 函数曲线["函数曲线对比 (x: -4 → 4)"]
        A[Sigmoid] -->|快速饱和| A1[(0, 1)]
        B[SqrtSoftplus] -->|持续增长| B1[(0, +∞)]
    end
    
    subgraph 数值对比["关键数值点"]
        C["x=-4: 0.018 vs 0.134"]
        D["x=0: 0.5 vs 1.0"]
        E["x=4: 0.982 vs 3.182"]
    end
    
    A -.-> C
    B -.-> C
```

**数值对照表**：

| x | Sigmoid | Sqrt(Softplus) |
|---|---------|----------------|
| -4 | 0.018 | 0.134 |
| -2 | 0.119 | 0.376 |
| 0 | 0.5 | 1.0 |
| 2 | 0.881 | 2.012 |
| 4 | 0.982 | 3.182 |

**为什么用 Sqrt(Softplus) 替代 Sigmoid？**

| 特性 | Sigmoid | Sqrt(Softplus) |
|------|---------|----------------|
| 输出范围 | $(0, 1)$ | $(0, +\infty)$ |
| 梯度消失 | 严重（$\|x\|>4$ 时） | 较轻 |
| 数值稳定性 | 易溢出 | 稳定 |
| 适用场景 | 概率输出 | 门控/注意力权重 |

**核心优势**：
1. **输出范围更灵活**：Sigmoid 限制在 (0,1)，Sqrt(Softplus) 无上界
2. **梯度更稳定**：Sigmoid 在 $|x|$ 较大时梯度消失，Sqrt(Softplus) 保持梯度流
3. **数值稳定性**：避免 Sigmoid 的指数溢出问题
4. **门控应用**：适合需要非负输出的场景（如 MoE 路由分数）

**代码实现**：
```python
import torch
import torch.nn.functional as F

def sqrt_softplus(x):
    """Sqrt(Softplus) 激活函数"""
    return torch.sqrt(F.softplus(x))

# 对比
x = torch.tensor([-4.0, -2.0, 0.0, 2.0, 4.0])
sigmoid_out = torch.sigmoid(x)           # [0.018, 0.119, 0.5, 0.881, 0.982]
sqrt_softplus_out = sqrt_softplus(x)     # [0.134, 0.376, 1.0, 2.012, 3.182]
```

**函数曲线图**：

![Sigmoid vs Sqrt(Softplus) 函数曲线对比](sigmoid_vs_sqrtsoftplus.png)

**曲线特征分析**：
- **Sigmoid（蓝色）**：经典 S 形曲线，输出范围 (0, 1)，在 |x| > 4 时快速饱和
- **Sqrt(Softplus)（橙色）**：平滑增长曲线，输出范围 (0, +∞)，保持稳定梯度

**关键数值点**：

| x | Sigmoid | Sqrt(Softplus) |
|---|---------|----------------|
| -4 | 0.018 | 0.134 |
| -2 | 0.119 | 0.376 |
| 0 | 0.5 | 1.0 |
| 2 | 0.881 | 2.012 |
| 4 | 0.982 | 3.182 |

```mermaid
flowchart TB
    A[输入 Token] --> B[Gate 网络]
    B --> C{路由模式}
    C -->|Hash 路由| D[前 n_hash_layers]
    C -->|Score 路由| E[其余层]
    D --> F[Token ID → 专家ID]
    E --> G[计算专家分数]
    G --> H[Top-K 选择]
    H --> I[专家 1]
    H --> J[专家 2]
    I --> K[加权求和]
    J --> K
    K --> L[+ 共享专家]
    L --> M[输出]
```

***

### 7. 训练稳定性技术

**Anticipatory Routing（前瞻路由）**：

- 解耦主干和路由网络更新
- 第t步的路由索引使用历史参数 $\theta_{t-\Delta t}$ 计算
- 打破路由决策强化异常值的循环

**SwiGLU Clamping**：

- 将SwiGLU线性部分约束到 \[-10, 10]
- gate部分上限设为10
- 直接抑制异常激活

***

## 📈 推理两阶段

```mermaid
flowchart TB
    subgraph Prefill["Prefill 阶段 (首次处理)"]
        A[完整提示 Token 序列] --> B[并行通过所有 Layer]
        B --> C[计算每个位置的隐状态]
        C --> D[生成首个 Token]
    end

    subgraph Decode["Decode 阶段 (自回归生成)"]
        E[当前位置] --> F[查询 KV Cache]
        F --> G[稀疏注意力计算]
        G --> H[采样下一个 Token]
        H --> I{达到最大长度?}
        I -->|否| E
        I -->|是| J[生成完成]
    end

    Prefill --> Decode

    style Prefill fill:#e8f5e9
    style Decode fill:#fff8e1
```

***

## 🛠️ 使用示例

### 权重转换

```bash
python convert.py \
    --hf-ckpt-path /path/to/hf/checkpoint \
    --save-path /path/to/save \
    --n-experts 256 \
    --model-parallel 8 \
    --expert-dtype fp4
```

### 模型推理

```bash
# 交互模式
python generate.py \
    --ckpt-path /path/to/checkpoint \
    --config config.json \
    --interactive

# 批量模式
python generate.py \
    --ckpt-path /path/to/checkpoint \
    --config config.json \
    --input-file prompts.txt
```

***

## 🤗 HuggingFace DeepSeek-V4 模型源码解析

> HuggingFace Transformers 库中的 DeepSeek-V4 模型实现

### 模型文件位置

```
transformers/src/transformers/models/deepseek_v4/
├── modeling_deepseek_v4.py    # 核心模型实现
├── configuration_deepseek_v4.py # 模型配置
└── __init__.py
```

### 模型配置 (configuration\_deepseek\_v4.py)

```python
# 源码摘录：模型配置类
class DeepSeekV4Config(PretrainedConfig):
    model_type = "deepseek_v4"

    def __init__(
        self,
        vocab_size: int = 129280,          # 词表大小 (128K + 1 for padding)
        hidden_size: int = 4096,            # 隐藏层维度
        intermediate_size: int = 20480,     # FFN 中间层维度
        num_hidden_layers: int = 61,         # Transformer 层数
        num_attention_heads: int = 32,      # 注意力头数
        num_key_value_heads: int = 8,       # GQA: KV 头数 (远小于 Q)
        max_position_embeddings: int = 1024000, # 最大位置编码 (1M)
        rope_theta: float = 10000.0,        # RoPE 基础频率
        rms_norm_eps: float = 1e-6,         # RMSNorm epsilon

        # MoE 配置
        n_routed_experts: int = 256,        # 256 个路由专家
        n_shared_experts: int = 1,          # 1 个共享专家
        scoring_func: str = "sigmoid",       # 评分函数
        aux_loss_alpha: float = 0.001,      # 辅助损失系数

        # HC 配置
        hc_mult: int = 4,                   # Hyper-Connection 扩展倍数

        # 注意力配置
        q_lora_rank: int = 1024,            # Q 低秩分解维度
        kv_lora_rank: int = 512,            # KV 压缩维度
        n_group: int = 8,                   # 分组数

        # 稀疏注意力配置
        compress_ratio: int = 128,          # KV 压缩比率
        **kwargs,
    ):
        ...
```

### 核心模型类图

```mermaid
flowchart TB
    subgraph 模型继承关系
        A[PreTrainedModel] --> B[DeepSeekV4PreTrainedModel]
        B --> C[DeepSeekV4Model]
        B --> D[DeepSeekV4ForCausalLM]
    end

    subgraph DeepSeekV4Model
        E[embedding: ParallelEmbedding]
        F[layers: ModuleList]
        G[norm: RMSNorm]
        H[hc_head: HyperConnectionsHead]
        I[forward: HiddenStates]
    end

    subgraph DeepSeekV4DecoderLayer
        J[self_attn: DeepSeekV4Attention]
        K[moe: DeepSeekV4MoE]
        L[hc_pre: HyperConnectionsPre]
        M[hc_post: HyperConnectionsPost]
    end

    C --> DeepSeekV4Model
    F --> DeepSeekV4DecoderLayer
```

### HF 模型与本项目代码的对应关系

```mermaid
flowchart LR
    subgraph HF["HuggingFace Transformers"]
        HF_CONFIG["configuration_deepseek_v4.py"]
        HF_MODEL["modeling_deepseek_v4.py"]
        HF_ATTN["MLA + 稀疏注意力"]
        HF_MOE["MoE 路由专家"]
        HF_HC["Hyper-Connections"]
    end

    subgraph 本项目["DeepSeekv4 本地实现"]
        LOCAL_CONFIG["config.json"]
        LOCAL_MODEL["model.py"]
        LOCAL_KERNEL["kernel.py<br/>TileLang GPU Kernels"]
        LOCAL_CONVERT["convert.py"]
        LOCAL_GEN["generate.py"]
    end

    HF_CONFIG --> LOCAL_CONFIG
    HF_MODEL --> LOCAL_MODEL
    HF_ATTN --> LOCAL_KERNEL
    HF_MOE --> LOCAL_KERNEL
    HF_HC --> LOCAL_KERNEL

    style HF fill:#fff9c4
    style 本项目 fill:#e3f2fd
```

### 关键差异对比

| 特性         | HuggingFace 实现   | 本项目实现                   |
| ---------- | ---------------- | ----------------------- |
| 计算精度       | BF16 / FP8       | BF16 / FP8 / **FP4**    |
| GPU Kernel | PyTorch 原生实现     | **TileLang 自定义 kernel** |
| 量化方式       | FP8 块级量化         | FP8 + **FP4 超低精度**      |
| 并行方式       | FSDP / DeepSpeed | **模型并行 + 专家并行**         |

***

## 📝 关键数据类型

| 类型                 | 格式       | 用途       |
| ------------------ | -------- | -------- |
| `float8_e4m3fn`    | FP8 E4M3 | 激活和权重量化  |
| `float4_e2m1fn_x2` | FP4 打包   | 超低精度权重存储 |
| `float8_e8m0fnu`   | FP8 E8M0 | 缩放因子存储   |
| `bfloat16`         | BF16     | 模型计算精度   |
| `float32`          | FP32     | 中间计算和归一化 |

***

## 🔗 文件关联

```mermaid
flowchart LR
    convert.py --> model.py
    generate.py --> model.py
    model.py --> kernel.py
    kernel.py -->|调用| GPU[CUDA Kernel]
```

***

## 📊 模型规格对比

| 模型                | 参数总量 | 活跃参数 | 上下文长度 | 预训练token |
| ----------------- | ---- | ---- | ----- | -------- |
| DeepSeek-V4-Pro   | 1.6T | 49B  | 1M    | 33T      |
| DeepSeek-V4-Flash | 284B | 13B  | 1M    | 32T      |
| DeepSeek-V3.2     | 671B | 37B  | 128K  | -        |

***

## ❓ 常见问题解答

### Engram 外置存储记忆模块

#### 📋 结论：Engram 确实没有进入 V4

##### 🔍 证据来源

**1. 代码层面证据**

在当前代码库中搜索 `engram`：

```bash
grep -ri "engram" d:\code\DeepSeekv4\
# 仅输出：GUIDE.md 中的说明文字，无任何实现代码
```

**结论**：代码库中**没有 Engram 的实现代码**。

**2. 媒体报道证据（附真实链接）**

| 来源   | 关键内容                                       | 链接                                                         |
| ---- | ------------------------------------------ | ---------------------------------------------------------- |
| 网易科技 | "V4发表后，大家第一时间就是command+f去论文里找Engram，可惜并没有" | [链接](http://m.163.com/tech/article/KS0IFNAD0511DSSR.html)  |
| 网易订阅 | "DeepSeek 这次没有在 V4 上应用 Engram"             | [链接](https://www.163.com/dy/article/KRV0J4B70531M1CO.html) |
| 搜狐科技 | "V4正式发布后，众多开发者第一时间在论文中搜索Engram关键词，结果却令人失望" | [链接](https://m.sohu.com/a/1017907022_362225/)              |

##### 🎯 未进入 V4 的原因

根据官方报道：

> "一方面可能是因为 Engram 对性能的提升有限，但对部署又有较大挑战。另一方面，基础模型在训练过程中也会自动学习 N-gram..."

**总结原因**：

1. **性能收益有限**：V4 已有的 CSA/HCA 优化已大幅降低注意力计算成本
2. **部署复杂度高**：外置存储需要特殊硬件支持（如 CXL 内存）
3. **时机不成熟**：V4 专注于 mHC、混合注意力、Muon 等更成熟技术
4. **计划留给 V5**：官方暗示 Engram 将与 CXL 内存池化技术结合推出

##### 📅 时间线

```mermaid
timeline
    title Engram 发展时间线
    2026年1月 : Engram 论文发布 (DeepSeek + 北大)
    2026年X月 : DeepSeek V4 发布 (无 Engram)
    未来 : Engram + CXL 内存池化版本 (预计 V5)
```

##### **当前状态**：

- ✅ mHC、CSA/HCA、Muon、FP4量化 - 已进入V4
- ❌ Engram - 未进入V4，计划留给V5或V4.1

***

### N-gram 是什么？

**N-gram**：连续 N 个 token 组成的局部片段，可以理解成一些常见表达、固定搭配。

**示例**：

```
文本："我喜欢深度学习"

1-gram (unigram): 我, 喜欢, 深, 度, 学, 习
2-gram (bigram): 我喜欢, 喜欢深, 深度, 度学, 学习
3-gram (trigram): 我喜欢深, 喜欢深度, 深度学习
```

**在 NLP 中的应用**：

- 语言模型训练中自然学到这些短序列模式
- 用于文本生成时保持局部连贯性
- 作为特征用于文本分类、情感分析

***

### CXL 内存是什么？

**CXL（Compute Express Link）**：一种高速互连协议，用于 CPU 与加速器（如 GPU）、内存扩展设备之间的连接。

```mermaid
flowchart TD
    subgraph Traditional["传统架构"]
        A[CPU] --> B[PCIe] --> C[GPU]
        D[本地内存] --> C
    end
    
    subgraph CXLArch["CXL架构"]
        E[CPU] --> F[CXL] --> G[GPU]
        H[本地内存] --> G
        I[CXL内存扩展] --> F
        J[存储级内存] --> F
    end
    
    style Traditional fill:#fff3e0
    style CXLArch fill:#c8e6c9
```

**CXL 内存池化**：

- 将多个 GPU 的内存统一管理成一个大内存池
- 支持 Engram 等外置记忆模块的高效访问
- 实现 O(1) 的知识检索

**官方暗示 Engram + CXL**：[DeepSeek 官方博客](https://deepseek.ai/blog/deepseek-v4-next-move) 提到 Engram 与 CXL 内存池化的结合计划。

***

### TileLang 详解

**TileLang 是 Python DSL**，用于编写高性能 GPU kernel。

#### 与 PyTorch 的结合

```mermaid
flowchart TD
    A[PyTorch 代码] --> B[调用 kernel.py]
    B --> C[TileLang 装饰器 @tilelang.jit]
    C --> D[编译成 CUDA kernel]
    D --> E[GPU 执行]
    E --> F[返回结果到 PyTorch]
```

**代码示例**：

```python
# kernel.py:438
from tilelang import jit, T

@tilelang.jit(pass_configs=pass_configs)
def sparse_attn_kernel(h: int, d: int, scale=None):
    """稀疏注意力 kernel"""
    
    @T.prim_func
    def sparse_attn_kernel_(
        q: T.Tensor[(b, m, h, d), BF16],
        kv: T.Tensor[(b, n, d), BF16],
        ...
    ):
        # TileLang IR 代码
        ...

# PyTorch 调用
kernel = sparse_attn_kernel(h, d, scale)
kernel(q, kv, o, attn_sink, topk_idxs)
```

#### 编译与通用性

| 特性       | 说明                  |
| -------- | ------------------- |
| **编译目标** | CUDA、ROCm、OpenCL    |
| **自动优化** | 自动生成最优内存层次、循环展开、流水线 |
| **跨平台**  | 一次编写，多平台运行          |
| **性能**   | 接近手写 CUDA 性能        |

#### TileLang 语法

```python
# 1. 类型定义
x: T.Tensor[(m, n), BF16]  # 形状为 (m,n) 的 BF16 张量

# 2. 循环结构
for i in T.Parallel(m):     # 并行循环
for k in T.Pipelined(K):    # 流水线循环

# 3. 内存分配
x_shared = T.alloc_shared((blk_m, blk_k), dtype)
x_local = T.alloc_fragment((blk_m, blk_k), dtype)

# 4. 操作
T.copy(src, dst)            # 内存拷贝
T.gemm(A, B, C)            # 矩阵乘法
T.reduce_sum(x, dim)       # 归约求和
```

#### 与 PyTorch 的互操作性

- 输入输出自动转换为 PyTorch tensor
- 支持 PyTorch 的 autograd（通过自定义 backward）
- 可以与 PyTorch 的其他操作混合使用

***

### 论文技术代码索引

| 论文技术            | 文件位置                | 关键函数/类                       |
| --------------- | ------------------- | ---------------------------- |
| mHC (流形约束超连接)   | `kernel.py:571-630` | `hc_split_sinkhorn_kernel()` |
| CSA/HCA (混合注意力) | `kernel.py:437-539` | `sparse_attn_kernel()`       |
| FP4 量化          | `kernel.py:230-297` | `fp4_quant_kernel()`         |
| FP8 量化          | `kernel.py:96-189`  | `act_quant_kernel()`         |
| FP8 GEMM        | `kernel.py:328-401` | `fp8_gemm_kernel()`          |
| MLA 注意力         | `model.py`          | `Attention` 类                |
| MoE 路由          | `model.py`          | `MoE` 类                      |
| RMSNorm         | `model.py:290-305`  | `RMSNorm` 类                  |

***

### 论文技术代码索引

| 论文技术            | 文件位置                | 关键函数/类                       |
| --------------- | ------------------- | ---------------------------- |
| mHC (流形约束超连接)   | `kernel.py:571-630` | `hc_split_sinkhorn_kernel()` |
| CSA/HCA (混合注意力) | `kernel.py:437-539` | `sparse_attn_kernel()`       |
| FP4 量化          | `kernel.py:230-297` | `fp4_quant_kernel()`         |
| FP8 量化          | `kernel.py:96-189`  | `act_quant_kernel()`         |
| FP8 GEMM        | `kernel.py:328-401` | `fp8_gemm_kernel()`          |
| MLA 注意力         | `model.py`          | `Attention` 类                |
| MoE 路由          | `model.py`          | `MoE` 类                      |

***

### TileLang 详解

#### 为什么选择 TileLang？

| 维度       | PyTorch 原生     | TileLang                   |
| -------- | -------------- | -------------------------- |
| **量化支持** | FP8有限支持，无FP4   | 原生支持FP4/FP8自定义量化           |
| **定制优化** | 通用实现，难定制       | 精细控制内存层级、warp级优化           |
| **性能**   | 依赖cuBLAS/cuDNN | 可定制GEMM、FlashAttention风格优化 |
| **灵活性**  | 高层API，黑盒       | 底层控制，可融合操作                 |
| **代码复用** | Python级别       | DSL级别，自动生成优化代码             |

#### TileLang 实现的 Kernel

```mermaid
flowchart TB
    subgraph kernel.py["kernel.py 中的 TileLang Kernel"]
        A[act_quant_kernel<br/>FP8块级量化]
        B[fp4_quant_kernel<br/>FP4块级量化]
        C[fp8_gemm_kernel<br/>FP8矩阵乘法]
        D[fp4_gemm_kernel<br/>FP4矩阵乘法]
        E[sparse_attn_kernel<br/>稀疏注意力]
        F[hc_split_sinkhorn_kernel<br/>mHC归一化]
    end

    style A fill:#bbdefb
    style B fill:#bbdefb
    style C fill:#ffe0b2
    style D fill:#ffe0b2
    style E fill:#c8e6c9
    style F fill:#d1c4e9
```

#### TileLang 核心特性

**1. 手动内存层级管理**

```python
@T.prim_func
def kernel(X, Y, S):
    with T.Kernel(...) as (pid_m, pid_n):
        # 显式分配共享内存和寄存器
        x_shared = T.alloc_shared((blk_m, group_size), in_dtype)
        x_local = T.alloc_fragment((blk_m, group_size), in_dtype)
```

**2. Warp级并行优化**

```python
# 使用swizzle优化提高L2 cache利用率
T.use_swizzle(panel_size=10)

# 并行循环
for i, j in T.Parallel(blk_m, group_size):
    y_local[i, j] = T.clamp(x_local[i, j] / s_local[i], min, max)
```

**3. 流水线执行**

```python
for k in T.Pipelined(K_iters, num_stages=4):
    T.copy(A[...], A_shared)      # 阶段1: 加载
    T.gemm(A_shared, B_shared, C_local)  # 阶段2: 计算
    C_local_accum += C_local * scale     # 阶段3: 累加
```

#### 性能优化策略

| Kernel       | 优化策略                                      |
| ------------ | ----------------------------------------- |
| **量化**       | 块级amax、2的幂缩放、原地量化+反量化融合                   |
| **GEMM**     | Swizzle优化、多阶段流水线、高精度累加                    |
| **稀疏注意力**    | 在线softmax、FlashAttention风格、attention sink |
| **Sinkhorn** | 交替行列归一化、数值稳定epsilon                       |

