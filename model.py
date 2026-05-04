"""
DeepSeek-V4 Transformer 模型定义

核心组件：
- Transformer: 主模型类
- Block: Transformer 块，包含 Attention + MoE + Hyper-Connections
- Attention: 多头潜在注意力 (MLA) + 滑动窗口 + KV 压缩
- MoE: 混合专家层
- Compressor: KV 缓存压缩器
- Indexer: Top-K 索引选择器
- MTPBlock: Multi-Token Prediction 块

关键特性：
- Multi-Head Latent Attention (MLA): 低秩 Q 投影 + 分组低秩 O 投影
- MoE with FP4 quantization: 256 路由专家 + 1 共享专家
- Hyper-Connections (HC): 通过 Sinkhorn 归一化实现的多副本残差连接
- KV Compression: 可学习的 KV 缓存压缩
- Sparse Attention: 通过 Indexer 选择 top-k KV 位置

依赖说明：
- torch, torch.nn, torch.nn.functional: PyTorch 基础库
- tilelang: 高性能 GPU kernel（已在 kernel.py 中定义）
- safetensors.torch: 安全的 tensor 序列化格式
- fast_hadamard_transform: 快速 Hadamard 变换（用于激活旋转）
"""

import math
from dataclasses import dataclass
from typing import Tuple, Optional, Literal
from functools import lru_cache
from contextlib import contextmanager

import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from kernel import act_quant, fp4_act_quant, fp8_gemm, fp4_gemm, sparse_attn, hc_split_sinkhorn


# 全局模型并行配置
world_size = 1
rank = 0
block_size = 128
fp4_block_size = 32
default_dtype = torch.bfloat16
scale_fmt = None
scale_dtype = torch.float32


@contextmanager
def set_dtype(dtype):
    """
    临时设置 PyTorch 默认 dtype 的上下文管理器。

    用于在模型初始化时临时切换精度，异常时自动恢复原始 dtype。

    参数:
        dtype: 目标 PyTorch dtype
    """
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


@dataclass
class ModelArgs:
    """
    模型超参数配置类。

    字段名与 config.json 中的键名一一对应。

    主要参数说明：
    - max_batch_size: 最大批处理大小
    - max_seq_len: 最大序列长度
    - dtype: 模型计算精度，"bf16" 或 "fp8"
    - vocab_size: 词表大小，默认 129280
    - dim: 模型隐藏层维度
    - n_layers: Transformer 层数
    - n_heads: 注意力头数
    - moe_inter_dim: MoE 中间层维度
    - n_routed_experts: 路由专家数量
    - n_activated_experts: 每个 token 激活的专家数量
    - q_lora_rank: Q 的低秩分解维度
    - head_dim: 每头维度
    - rope_head_dim: RoPE 应用的维度
    - hc_mult: Hyper-Connection 多重度
    """
    max_batch_size: int = 4
    max_seq_len: int = 4096
    dtype: Literal["bf16", "fp8"] = "fp8"
    scale_fmt: Literal[None, "ue8m0"] = "ue8m0"
    expert_dtype: Literal[None, "fp4"] = None
    scale_dtype: Literal["fp32", "fp8"] = "fp8"
    vocab_size: int = 129280
    dim: int = 4096
    moe_inter_dim: int = 4096
    n_layers: int = 7
    n_hash_layers: int = 0
    n_mtp_layers: int = 1
    n_heads: int = 64
    n_routed_experts: int = 8
    n_shared_experts: int = 1
    n_activated_experts: int = 2
    score_func: Literal["softmax", "sigmoid", "sqrtsoftplus"] = "sqrtsoftplus"
    route_scale: float = 1.
    swiglu_limit: float = 0.
    q_lora_rank: int = 1024
    head_dim: int = 512
    rope_head_dim: int = 64
    norm_eps: float = 1e-6
    o_groups: int = 8
    o_lora_rank: int = 1024
    window_size: int = 128
    compress_ratios: Tuple[int] = (0, 0, 4, 128, 4, 128, 4, 0)
    compress_rope_theta: float = 40000.0
    original_seq_len: int = 0
    rope_theta: float = 10000.0
    rope_factor: float = 40
    beta_fast: int = 32
    beta_slow: int = 1
    index_n_heads: int = 64
    index_head_dim: int = 128
    index_topk: int = 512
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6


class ParallelEmbedding(nn.Module):
    """
    分片嵌入层，按词表维度切分。

    每个 rank 只保存 vocab_size // world_size 行嵌入。
    超出范围的索引先置零，计算后通过 all_reduce 合并部分嵌入。

    参数:
        vocab_size: 词表大小（必须能被 world_size 整除）
        dim: 嵌入维度
    """
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        assert vocab_size % world_size == 0, f"词表大小必须能被 world_size 整除 (world_size={world_size})"
        self.part_vocab_size = (vocab_size // world_size)
        self.vocab_start_idx = rank * self.part_vocab_size
        self.vocab_end_idx = self.vocab_start_idx + self.part_vocab_size
        self.weight = nn.Parameter(torch.empty(self.part_vocab_size, self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if world_size > 1:
            # 创建掩码标记超出范围的索引
            mask = (x < self.vocab_start_idx) | (x >= self.vocab_end_idx)
            x = x - self.vocab_start_idx
            x[mask] = 0
        y = F.embedding(x, self.weight)
        if world_size > 1:
            y[mask] = 0
            dist.all_reduce(y)
        return y


def linear(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    根据权重 dtype 调度到不同 GEMM 实现。

    自动处理量化：
    - FP4 权重: act_quant -> fp4_gemm
    - FP8 权重: act_quant -> fp8_gemm
    - BF16 权重: F.linear

    参数:
        x: 输入张量
        weight: 权重张量（支持 FP4/FP8/BF16）
        bias: 偏置（当前实现中必须为 None）

    返回:
        线性变换结果
    """
    assert bias is None

    if weight.dtype == torch.float4_e2m1fn_x2:
        # FP4 权重：先量化激活，再调用 FP4 GEMM
        x, s = act_quant(x, block_size, scale_fmt, scale_dtype)
        return fp4_gemm(x, s, weight, weight.scale, scale_dtype)
    elif weight.dtype == torch.float8_e4m3fn:
        # FP8 权重：先量化激活，再调用 FP8 GEMM
        x, s = act_quant(x, block_size, scale_fmt, scale_dtype)
        return fp8_gemm(x, s, weight, weight.scale, scale_dtype)
    else:
        return F.linear(x, weight)


class Linear(nn.Module):
    """
    支持 BF16/FP8/FP4 权重格式的线性层，带 per-block 缩放。

    权重存储格式：
    - FP4: [out, in//2]，每 32 个 FP4 元素一个 E8M0 缩放因子
    - FP8: [out, in]，每 128 个元素一个 E8M0 缩放因子
    - BF16: [out, in]，无缩放因子

    参数:
        in_features: 输入特征维度
        out_features: 输出特征维度
        bias: 是否使用偏置（当前固定为 False）
        dtype: 权重数据类型
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype = None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        dtype = dtype or default_dtype
        if dtype == torch.float4_e2m1fn_x2:
            # FP4: 权重 [out, in//2]，缩放 [out, in//32]
            self.weight = nn.Parameter(torch.empty(out_features, in_features // 2, dtype=torch.float4_e2m1fn_x2))
            scale_out_features = out_features
            scale_in_features = in_features // fp4_block_size
            self.weight.scale = self.scale = nn.Parameter(torch.empty(scale_out_features, scale_in_features, dtype=torch.float8_e8m0fnu))
        elif dtype == torch.float8_e4m3fn:
            # FP8: 权重 [out, in]，缩放 [out//128, in//128]
            self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=dtype))
            scale_out_features = (out_features + block_size - 1) // block_size
            scale_in_features = (in_features + block_size - 1) // block_size
            self.weight.scale = self.scale = nn.Parameter(torch.empty(scale_out_features, scale_in_features, dtype=torch.float8_e8m0fnu))
        else:
            self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=dtype))
            self.register_parameter("scale", None)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear(x, self.weight, self.bias)


class ColumnParallelLinear(Linear):
    """
    列并行线性层，按输出维度切分到 TP ranks。

    输出不需要 all-reduce，因为每个 rank 持有不同的输出部分。

    参数:
        in_features: 输入特征维度
        out_features: 输出特征维度（必须能被 world_size 整除）
        bias: 是否使用偏置
        dtype: 权重数据类型
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype = None):
        assert out_features % world_size == 0, f"输出维度必须能被 world_size 整除 (world_size={world_size})"
        self.part_out_features = out_features // world_size
        super().__init__(in_features, self.part_out_features, bias, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear(x, self.weight, self.bias)


class RowParallelLinear(Linear):
    """
    行并行线性层，按输入维度切分到 TP ranks。

    输出需要 all-reduce 来合并各 rank 的部分结果。

    参数:
        in_features: 输入特征维度（必须能被 world_size 整除）
        out_features: 输出特征维度
        bias: 是否使用偏置
        dtype: 权重数据类型
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype = None):
        assert in_features % world_size == 0, f"输入维度必须能被 world_size 整除 (world_size={world_size})"
        self.part_in_features = in_features // world_size
        super().__init__(self.part_in_features, out_features, bias, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = linear(x, self.weight, None)
        if world_size > 1:
            y = y.float()
            dist.all_reduce(y)
        if self.bias is not None:
            y += self.bias
        return y.type_as(x)


class RMSNorm(nn.Module):
    """
    RMSNorm (Root Mean Square Layer Normalization)。

    与标准 LayerNorm 的区别：只使用 RMS 而不使用均值center，
    公式: y = x / RMS(x) * weight, where RMS(x) = sqrt(mean(x^2))

    参数:
        dim: 归一化维度
        eps: 数值稳定性 epsilon
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor):
        dtype = x.dtype
        x = x.float()
        var = x.square().mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return (self.weight * x).to(dtype)


@lru_cache(2)
def precompute_freqs_cis(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow) -> torch.Tensor:
    """
    预计算旋转位置编码 (RoPE) 的复数指数。

    包含 YaRN scaling：当 original_seq_len > 0 时，
    使用线性插值平滑过渡 beta_fast 和 beta_slow 修正范围。

    参数:
        dim: 编码维度
        seqlen: 序列长度
        original_seq_len: 原始训练序列长度（用于 YaRN）
        base: RoPE 基础频率
        factor: YaRN 缩放因子
        beta_fast, beta_slow: YaRN beta 参数

    返回:
        复数频率张量，形状 [seqlen, dim//2]
    """
    def find_correction_dim(num_rotations, dim, base, max_seq_len):
        return dim * math.log(max_seq_len / (num_rotations * 2 * math.pi)) / (2 * math.log(base))

    def find_correction_range(low_rot, high_rot, dim, base, max_seq_len):
        low = math.floor(find_correction_dim(low_rot, dim, base, max_seq_len))
        high = math.ceil(find_correction_dim(high_rot, dim, base, max_seq_len))
        return max(low, 0), min(high, dim-1)

    def linear_ramp_factor(min, max, dim):
        if min == max:
            max += 0.001
        linear_func = (torch.arange(dim, dtype=torch.float32) - min) / (max - min)
        ramp_func = torch.clamp(linear_func, 0, 1)
        return ramp_func

    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        # 应用 YaRN 频率修正
        low, high = find_correction_range(beta_fast, beta_slow, dim, base, original_seq_len)
        smooth = 1 - linear_ramp_factor(low, high, dim // 2)
        freqs = freqs / factor * (1 - smooth) + freqs * smooth

    t = torch.arange(seqlen)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """
    应用旋转位置编码 (RoPE)。

    通过复数乘法实现旋转：x = real(x * freqs_cis.conj())

    参数:
        x: 输入张量，形状 [..., seq, dim]，dim 必须是偶数
        freqs_cis: 复数频率，形状 [seq, dim//2]
        inverse: 是否应用逆旋转（用于输出层去旋转）

    返回:
        应用 RoPE 后的张量（原地修改）
    """
    y = x
    x = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    if inverse:
        freqs_cis = freqs_cis.conj()
    if x.ndim == 3:
        freqs_cis = freqs_cis.view(1, x.size(1), x.size(-1))
    else:
        freqs_cis = freqs_cis.view(1, x.size(1), 1, x.size(-1))
    x = torch.view_as_real(x * freqs_cis).flatten(-2)
    y.copy_(x)
    return y


def rotate_activation(x: torch.Tensor) -> torch.Tensor:
    """
    应用随机 Hadamard 旋转，将信息分散到各维度。

    用于 FP8 量化前旋转激活值，避免量化误差集中。

    参数:
        x: 输入张量（必须是 BF16）

    返回:
        旋转后的张量
    """
    assert x.dtype == torch.bfloat16
    from fast_hadamard_transform import hadamard_transform
    return hadamard_transform(x, scale=x.size(-1) ** -0.5)


@lru_cache(1)
def get_window_topk_idxs(window_size: int, bsz: int, seqlen: int, start_pos: int):
    """
    生成滑动窗口的 top-k 索引。

    用于稀疏注意力中，选择最近的 window_size 个历史位置。

    参数:
        window_size: 窗口大小
        bsz: 批大小
        seqlen: 序列长度
        start_pos: 起始位置

    返回:
        索引张量，形状 [1, seqlen, window_size]
    """
    if start_pos >= window_size - 1:
        start_pos %= window_size
        matrix = torch.cat([torch.arange(start_pos + 1, window_size), torch.arange(0, start_pos + 1)], dim=0)
    elif start_pos > 0:
        matrix = F.pad(torch.arange(start_pos + 1), (0, window_size - start_pos - 1), value=-1)
    else:
        base = torch.arange(seqlen).unsqueeze(1)
        matrix = (base - window_size + 1).clamp(0) + torch.arange(min(seqlen, window_size))
        matrix = torch.where(matrix > base, -1, matrix)
    return matrix.unsqueeze(0).expand(bsz, -1, -1)


@lru_cache(2)
def get_compress_topk_idxs(ratio: int, bsz: int, seqlen: int, start_pos: int, offset: int):
    """
    生成压缩的 top-k 索引。

    用于稀疏注意力中，选择被压缩的 KV 位置。

    参数:
        ratio: 压缩比率
        bsz: 批大小
        seqlen: 序列长度
        start_pos: 起始位置
        offset: 索引偏移

    返回:
        索引张量，形状 [1, seqlen, seqlen//ratio]
    """
    if start_pos > 0:
        matrix = torch.arange(0, (start_pos + 1) // ratio) + offset
    else:
        matrix = torch.arange(seqlen // ratio).repeat(seqlen, 1)
        mask = matrix >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio
        matrix = torch.where(mask, -1, matrix + offset)
    return matrix.unsqueeze(0).expand(bsz, -1, -1)


class Compressor(nn.Module):
    """
    KV 缓存压缩器。

    通过可学习的门控池化压缩多个相邻 token：
    1. 对 compress_ratio 个 token 计算加权和
    2. 使用 softmax 归一化的门控分数
    3. 支持重叠窗口模式（ratio==4）以获得更平滑的压缩边界

    参数:
        args: 模型配置
        compress_ratio: 压缩比率
        head_dim: 每头维度
        rotate: 是否在压缩后旋转 KV
    """
    def __init__(self, args: ModelArgs, compress_ratio: int = 4, head_dim: int = 512, rotate: bool = False):
        super().__init__()
        self.dim = args.dim
        self.head_dim = head_dim
        self.rope_head_dim = args.rope_head_dim
        self.nope_head_dim = head_dim - args.rope_head_dim
        self.compress_ratio = compress_ratio
        self.overlap = compress_ratio == 4  # ratio==4 时启用重叠
        self.rotate = rotate
        coff = 1 + self.overlap

        # APE: 绝对位置编码的压缩修正
        self.ape = nn.Parameter(torch.empty(compress_ratio, coff * self.head_dim, dtype=torch.float32))
        self.wkv = Linear(self.dim, coff * self.head_dim, dtype=torch.float32)
        self.wgate = Linear(self.dim, coff * self.head_dim, dtype=torch.float32)
        self.norm = RMSNorm(self.head_dim, args.norm_eps)
        self.kv_cache: torch.Tensor = None  # 由 Attention 懒绑定
        self.register_buffer("kv_state", torch.zeros(args.max_batch_size, coff * compress_ratio, coff * self.head_dim, dtype=torch.float32), persistent=False)
        self.register_buffer("score_state", torch.full((args.max_batch_size, coff * compress_ratio, coff * self.head_dim), float("-inf"), dtype=torch.float32), persistent=False)
        self.freqs_cis: torch.Tensor = None

    def overlap_transform(self, tensor: torch.Tensor, value=0):
        """
        重叠窗口变换。

        对于重叠压缩，将原始张量重组为：
        - 前 ratio 个位置：重叠窗口
        - 后 ratio 个位置：当前窗口
        """
        b, s, _, _ = tensor.size()
        ratio, d = self.compress_ratio, self.head_dim
        new_tensor = tensor.new_full((b, s, 2 * ratio, d), value)
        new_tensor[:, :, ratio:] = tensor[:, :, :, d:]
        new_tensor[:, 1:, :ratio] = tensor[:, :-1, :, :d]
        return new_tensor

    def forward(self, x: torch.Tensor, start_pos: int):
        """
        压缩 KV 缓存。

        Prefill 阶段 (start_pos==0): 一次性压缩整个序列
        Decode 阶段 (start_pos>0): 增量压缩单个 token
        """
        assert self.kv_cache is not None
        bsz, seqlen, _ = x.size()
        ratio, overlap, d, rd = self.compress_ratio, self.overlap, self.head_dim, self.rope_head_dim
        dtype = x.dtype
        x = x.float()  # 压缩计算使用 FP32
        kv = self.wkv(x)
        score = self.wgate(x)

        if start_pos == 0:
            # Prefill 阶段
            should_compress = seqlen >= ratio
            remainder = seqlen % ratio
            cutoff = seqlen - remainder
            offset = ratio if overlap else 0

            if overlap and cutoff >= ratio:
                # 保存重叠窗口状态
                self.kv_state[:bsz, :ratio] = kv[:, cutoff-ratio : cutoff]
                self.score_state[:bsz, :ratio] = score[:, cutoff-ratio : cutoff] + self.ape

            if remainder > 0:
                kv, self.kv_state[:bsz, offset : offset+remainder] = kv.split([cutoff, remainder], dim=1)
                self.score_state[:bsz, offset : offset+remainder] = score[:, cutoff:] + self.ape[:remainder]
                score = score[:, :cutoff]

            kv = kv.unflatten(1, (-1, ratio))
            score = score.unflatten(1, (-1, ratio)) + self.ape

            if overlap:
                kv = self.overlap_transform(kv, 0)
                score = self.overlap_transform(score, float("-inf"))

            kv = (kv * score.softmax(dim=2)).sum(dim=2)
        else:
            # Decode 阶段
            should_compress = (start_pos + 1) % self.compress_ratio == 0
            score += self.ape[start_pos % ratio]

            if overlap:
                self.kv_state[:bsz, ratio + start_pos % ratio] = kv.squeeze(1)
                self.score_state[:bsz, ratio + start_pos % ratio] = score.squeeze(1)
                if should_compress:
                    # 压缩重叠窗口
                    kv_state = torch.cat([self.kv_state[:bsz, :ratio, :d], self.kv_state[:bsz, ratio:, d:]], dim=1)
                    score_state = torch.cat([self.score_state[:bsz, :ratio, :d], self.score_state[:bsz, ratio:, d:]], dim=1)
                    kv = (kv_state * score_state.softmax(dim=1)).sum(dim=1, keepdim=True)
                    self.kv_state[:bsz, :ratio] = self.kv_state[:bsz, ratio:]
                    self.score_state[:bsz, :ratio] = self.score_state[:bsz, ratio:]
            else:
                self.kv_state[:bsz, start_pos % ratio] = kv.squeeze(1)
                self.score_state[:bsz, start_pos % ratio] = score.squeeze(1)
                if should_compress:
                    kv = (self.kv_state[:bsz] * self.score_state[:bsz].softmax(dim=1)).sum(dim=1, keepdim=True)

        if not should_compress:
            return

        # 后处理：归一化、应用 RoPE、可选旋转、量化
        kv = self.norm(kv.to(dtype))
        if start_pos == 0:
            freqs_cis = self.freqs_cis[:cutoff:ratio]
        else:
            freqs_cis = self.freqs_cis[start_pos + 1 - self.compress_ratio].unsqueeze(0)
        apply_rotary_emb(kv[..., -rd:], freqs_cis)

        if self.rotate:
            kv = rotate_activation(kv)
            fp4_act_quant(kv, fp4_block_size, True)
        else:
            act_quant(kv[..., :-rd], 64, scale_fmt, scale_dtype, True)

        # 更新 KV 缓存
        if start_pos == 0:
            self.kv_cache[:bsz, :seqlen // ratio] = kv
        else:
            self.kv_cache[:bsz, start_pos // ratio] = kv.squeeze(1)
        return kv


class Indexer(nn.Module):
    """
    Top-K 索引选择器。

    用于稀疏注意力中，选择最重要的压缩 KV 位置进行注意力计算。
    有自己的 Compressor 来构建压缩 KV 并学习评分。

    参数:
        args: 模型配置
        compress_ratio: 压缩比率
    """
    def __init__(self, args: ModelArgs, compress_ratio: int = 4):
        super().__init__()
        self.dim = args.dim
        self.n_heads = args.index_n_heads
        self.n_local_heads = args.index_n_heads // world_size
        self.head_dim = args.index_head_dim
        self.rope_head_dim = args.rope_head_dim
        self.index_topk = args.index_topk
        self.q_lora_rank = args.q_lora_rank
        self.wq_b = ColumnParallelLinear(self.q_lora_rank, self.n_heads * self.head_dim)
        self.weights_proj = ColumnParallelLinear(self.dim, self.n_heads, dtype=torch.bfloat16)
        self.softmax_scale = self.head_dim ** -0.5
        self.compress_ratio = compress_ratio

        self.compressor = Compressor(args, compress_ratio, self.head_dim, True)
        self.register_buffer("kv_cache", torch.zeros(args.max_batch_size, args.max_seq_len // compress_ratio, self.head_dim), persistent=False)
        self.freqs_cis = None

    def forward(self, x: torch.Tensor, qr: torch.Tensor, start_pos: int, offset: int):
        """
        计算 top-k 压缩 KV 索引。

        参数:
            x: 输入隐藏状态
            qr: 低秩 Q 表示（来自 wq_a）
            start_pos: 起始位置
            offset: 索引偏移量

        返回:
            topk_idxs: 形状 [batch, seqlen, topk]
        """
        bsz, seqlen, _ = x.size()
        freqs_cis = self.freqs_cis[start_pos:start_pos+seqlen]
        ratio = self.compress_ratio
        rd = self.rope_head_dim
        end_pos = start_pos + seqlen

        if self.compressor.kv_cache is None:
            self.compressor.kv_cache = self.kv_cache
            self.compressor.freqs_cis = self.freqs_cis

        # Q 投影和应用 RoPE
        q = self.wq_b(qr)
        q = q.unflatten(-1, (self.n_local_heads, self.head_dim))
        apply_rotary_emb(q[..., -rd:], freqs_cis)
        q = rotate_activation(q)
        fp4_act_quant(q, fp4_block_size, True)

        # 压缩 KV
        self.compressor(x, start_pos)

        # 计算索引分数
        weights = self.weights_proj(x) * (self.softmax_scale * self.n_heads ** -0.5)
        index_score = torch.einsum("bshd,btd->bsht", q, self.kv_cache[:bsz, :end_pos // ratio])
        index_score = (index_score.relu_() * weights.unsqueeze(-1)).sum(dim=2)

        if world_size > 1:
            dist.all_reduce(index_score)

        if start_pos == 0:
            mask = torch.arange(seqlen // ratio).repeat(seqlen, 1) >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio
            index_score += torch.where(mask, float("-inf"), 0)

        topk_idxs = index_score.topk(min(self.index_topk, end_pos // ratio), dim=-1)[1]

        if start_pos == 0:
            mask = topk_idxs >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio
            topk_idxs = torch.where(mask, -1, topk_idxs + offset)
        else:
            topk_idxs += offset

        return topk_idxs


class Attention(nn.Module):
    """
    多头潜在注意力 (MLA) + 滑动窗口 + KV 压缩。

    MLA 核心思想：
    1. 低秩 Q 投影：dim -> q_lora_rank -> n_heads * head_dim
    2. 压缩 KV 表示：dim -> head_dim（直接投影）
    3. 分组低秩 O 投影：n_heads * head_dim // n_groups -> o_lora_rank -> dim

    稀疏注意力：
    - 窗口注意力：最近的 window_size 个位置
    - 压缩注意力：Compressor/Indexer 选择的 top-k 位置

    参数:
        layer_id: 层索引
        args: 模型配置
    """
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.layer_id = layer_id
        self.dim = args.dim
        self.n_heads = args.n_heads
        self.n_local_heads = args.n_heads // world_size
        self.q_lora_rank = args.q_lora_rank
        self.o_lora_rank = args.o_lora_rank
        self.head_dim = args.head_dim
        self.rope_head_dim = args.rope_head_dim
        self.nope_head_dim = args.head_dim - self.rope_head_dim
        self.n_groups = args.o_groups
        self.n_local_groups = self.n_groups // world_size
        self.window_size = args.window_size
        self.compress_ratio = args.compress_ratios[layer_id]
        self.eps = args.norm_eps

        # 注意力 sink：学习的位置偏置，用于稳定长序列注意力
        self.attn_sink = nn.Parameter(torch.empty(self.n_local_heads, dtype=torch.float32))

        # Q 路径：低秩投影
        self.wq_a = Linear(self.dim, self.q_lora_rank)
        self.q_norm = RMSNorm(self.q_lora_rank, self.eps)
        self.wq_b = ColumnParallelLinear(self.q_lora_rank, self.n_heads * self.head_dim)

        # KV 路径：直接压缩投影
        self.wkv = Linear(self.dim, self.head_dim)
        self.kv_norm = RMSNorm(self.head_dim, self.eps)

        # O 路径：分组低秩投影
        self.wo_a = ColumnParallelLinear(self.n_heads * self.head_dim // self.n_groups, self.n_groups * args.o_lora_rank, dtype=torch.bfloat16)
        self.wo_b = RowParallelLinear(self.n_groups * args.o_lora_rank, self.dim)
        self.softmax_scale = self.head_dim ** -0.5

        # KV 压缩（可选）
        if self.compress_ratio:
            self.compressor = Compressor(args, self.compress_ratio, self.head_dim)
            if self.compress_ratio == 4:
                self.indexer = Indexer(args, self.compress_ratio)
            else:
                self.indexer = None

        # KV 缓存
        kv_cache_size = args.window_size + (args.max_seq_len // self.compress_ratio if self.compress_ratio else 0)
        self.register_buffer("kv_cache", torch.zeros(args.max_batch_size, kv_cache_size, self.head_dim), persistent=False)

        # RoPE 频率预计算
        if self.compress_ratio:
            original_seq_len, rope_theta = args.original_seq_len, args.compress_rope_theta
        else:
            original_seq_len, rope_theta = 0, args.rope_theta
        freqs_cis = precompute_freqs_cis(self.rope_head_dim, args.max_seq_len, original_seq_len,
                                         rope_theta, args.rope_factor, args.beta_fast, args.beta_slow)
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

    def forward(self, x: torch.Tensor, start_pos: int):
        """
        前向传播。

        参数:
            x: 输入张量，形状 [batch, seqlen, dim]
            start_pos: 当前位置（用于 KV 缓存）

        返回:
            输出张量，形状 [batch, seqlen, dim]
        """
        bsz, seqlen, _ = x.size()
        freqs_cis = self.freqs_cis[start_pos:start_pos+seqlen]
        win = self.window_size
        ratio = self.compress_ratio
        rd = self.rope_head_dim

        # 懒初始化 KV 缓存
        if self.compress_ratio and self.compressor.kv_cache is None:
            self.compressor.kv_cache = self.kv_cache[:, win:]
            self.compressor.freqs_cis = self.freqs_cis
            if self.indexer is not None:
                self.indexer.freqs_cis = self.freqs_cis

        # Q 计算
        qr = q = self.q_norm(self.wq_a(x))
        q = self.wq_b(q).unflatten(-1, (self.n_local_heads, self.head_dim))
        q *= torch.rsqrt(q.square().mean(-1, keepdim=True) + self.eps)
        apply_rotary_emb(q[..., -rd:], freqs_cis)

        # KV 计算
        kv = self.wkv(x)
        kv = self.kv_norm(kv)
        apply_rotary_emb(kv[..., -rd:], freqs_cis)
        act_quant(kv[..., :-rd], 64, scale_fmt, scale_dtype, True)

        # 生成 topk 索引
        topk_idxs = get_window_topk_idxs(win, bsz, seqlen, start_pos)
        if self.compress_ratio:
            offset = kv.size(1) if start_pos == 0 else win
            if self.indexer is not None:
                compress_topk_idxs = self.indexer(x, qr, start_pos, offset)
            else:
                compress_topk_idxs = get_compress_topk_idxs(ratio, bsz, seqlen, start_pos, offset)
            topk_idxs = torch.cat([topk_idxs, compress_topk_idxs], dim=-1)
        topk_idxs = topk_idxs.int()

        # 更新 KV 缓存并计算稀疏注意力
        if start_pos == 0:
            if seqlen <= win:
                self.kv_cache[:bsz, :seqlen] = kv
            else:
                cutoff = seqlen % win
                self.kv_cache[:bsz, cutoff: win], self.kv_cache[:bsz, :cutoff] = kv[:, -win:].split([win - cutoff, cutoff], dim=1)
            if self.compress_ratio:
                if (kv_compress := self.compressor(x, start_pos)) is not None:
                    kv = torch.cat([kv, kv_compress], dim=1)
            o = sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
        else:
            self.kv_cache[:bsz, start_pos % win] = kv.squeeze(1)
            if self.compress_ratio:
                self.compressor(x, start_pos)
            o = sparse_attn(q, self.kv_cache[:bsz], self.attn_sink, topk_idxs, self.softmax_scale)

        apply_rotary_emb(o[..., -rd:], freqs_cis, inverse=True)

        # O 投影
        o = o.view(bsz, seqlen, self.n_local_groups, -1)
        wo_a = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)
        o = torch.einsum("bsgd,grd->bsgr", o, wo_a)
        x = self.wo_b(o.flatten(2))
        return x


class Gate(nn.Module):
    """
    MoE 路由门控。

    计算每个 token 到各专家的路由分数，并选择 top-k 专家。

    两种路由模式：
    1. Hash 路由：前 n_hash_layers 层，使用 token ID 哈希确定专家（确定性好）
    2. Score 路由：其余层，使用可学习网络计算分数（动态性好）

    参数:
        layer_id: 层索引
        args: 模型配置
    """
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.dim = args.dim
        self.topk = args.n_activated_experts
        self.score_func = args.score_func
        self.route_scale = args.route_scale
        self.hash = layer_id < args.n_hash_layers
        self.weight = nn.Parameter(torch.empty(args.n_routed_experts, args.dim))
        if self.hash:
            # Token ID 到专家 ID 的预计算映射
            self.tid2eid = nn.Parameter(torch.empty(args.vocab_size, args.n_activated_experts, dtype=torch.int32), requires_grad=False)
            self.bias = None
        else:
            self.bias = nn.Parameter(torch.empty(args.n_routed_experts, dtype=torch.float32))

    def forward(self, x: torch.Tensor, input_ids: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算路由权重和专家索引。

        参数:
            x: 输入张量，形状 [batch*seqlen, dim]
            input_ids: token IDs（用于 hash 路由）

        返回:
            weights: 路由权重，形状 [batch*seqlen, topk]
            indices: 专家索引，形状 [batch*seqlen, topk]
        """
        scores = linear(x.float(), self.weight.float())

        # 计算概率分布
        if self.score_func == "softmax":
            scores = scores.softmax(dim=-1)
        elif self.score_func == "sigmoid":
            scores = scores.sigmoid()
        else:  # sqrtsoftplus
            scores = F.softplus(scores).sqrt()

        original_scores = scores
        if self.bias is not None:
            scores = scores + self.bias

        # 选择 top-k 专家
        if self.hash:
            indices = self.tid2eid[input_ids]
        else:
            indices = scores.topk(self.topk, dim=-1)[1]

        # 计算归一化权重
        weights = original_scores.gather(1, indices)
        if self.score_func != "softmax":
            weights /= weights.sum(dim=-1, keepdim=True)
        weights *= self.route_scale
        return weights, indices


class Expert(nn.Module):
    """
    单个 MoE 专家：SwiGLU FFN。

    SwiGLU 公式: gate(x) = SiLU(W1*x) * W3*x, output = W2*gate(x)
    计算使用 FP32 以保证数值稳定性。

    参数:
        dim: 输入/输出维度
        inter_dim: 中间层维度
        dtype: 权重数据类型
        swiglu_limit: SwiGLU 门控值的 Clamp 限制
    """
    def __init__(self, dim: int, inter_dim: int, dtype=None, swiglu_limit=0):
        super().__init__()
        self.w1 = Linear(dim, inter_dim, dtype=dtype)
        self.w2 = Linear(inter_dim, dim, dtype=dtype)
        self.w3 = Linear(dim, inter_dim, dtype=dtype)
        self.swiglu_limit = swiglu_limit

    def forward(self, x: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        dtype = x.dtype
        gate = self.w1(x).float()
        up = self.w3(x).float()
        if self.swiglu_limit > 0:
            up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
            gate = torch.clamp(gate, max=self.swiglu_limit)
        x = F.silu(gate) * up
        if weights is not None:
            x = weights * x
        return self.w2(x.to(dtype))


class MoE(nn.Module):
    """
    混合专家层。

    每个 token 被路由到：
    - n_activated_experts 个路由专家（Routed Experts）
    - 1 个共享专家（Shared Expert，始终激活）

    专家权重按 TP 分片，每个 rank 处理 n_routed_experts // world_size 个专家。

    参数:
        layer_id: 层索引
        args: 模型配置
    """
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.layer_id = layer_id
        self.dim = args.dim
        assert args.n_routed_experts % world_size == 0, f"专家数量必须能被 world_size 整除 (world_size={world_size})"
        self.n_routed_experts = args.n_routed_experts
        self.n_local_experts = args.n_routed_experts // world_size
        self.n_activated_experts = args.n_activated_experts
        self.experts_start_idx = rank * self.n_local_experts
        self.experts_end_idx = self.experts_start_idx + self.n_local_experts
        self.gate = Gate(layer_id, args)
        expert_dtype = torch.float4_e2m1fn_x2 if args.expert_dtype == "fp4" else None
        self.experts = nn.ModuleList([
            Expert(args.dim, args.moe_inter_dim, dtype=expert_dtype, swiglu_limit=args.swiglu_limit)
            if self.experts_start_idx <= i < self.experts_end_idx else None
            for i in range(self.n_routed_experts)
        ])
        assert args.n_shared_experts == 1
        self.shared_experts = Expert(args.dim, args.moe_inter_dim, swiglu_limit=args.swiglu_limit)

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        """
        前向传播。

        参数:
            x: 输入张量，形状 [batch, seqlen, dim]
            input_ids: token IDs

        返回:
            输出张量，形状 [batch, seqlen, dim]
        """
        shape = x.size()
        x = x.view(-1, self.dim)
        weights, indices = self.gate(x, input_ids.flatten())

        # 累加各专家输出
        y = torch.zeros_like(x, dtype=torch.float32)
        counts = torch.bincount(indices.flatten(), minlength=self.n_routed_experts).tolist()
        for i in range(self.experts_start_idx, self.experts_end_idx):
            if counts[i] == 0:
                continue
            expert = self.experts[i]
            idx, top = torch.where(indices == i)
            y[idx] += expert(x[idx], weights[idx, top, None])

        if world_size > 1:
            dist.all_reduce(y)

        # 加上共享专家输出
        y += self.shared_experts(x)
        return y.type_as(x).view(shape)


class Block(nn.Module):
    """
    Transformer 块，包含 Attention + MoE + Hyper-Connections。

    Hyper-Connections (HC) 替代传统残差连接：
    - hc_pre: 将 hc_mult 份隐藏状态合并为 1 份（通过 Sinkhorn 归一化的混合权重）
    - hc_post: 将 1 份隐藏状态扩展为 hc_mult 份

    参数:
        layer_id: 层索引
        args: 模型配置
    """
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.layer_id = layer_id
        self.norm_eps = args.norm_eps
        self.attn = Attention(layer_id, args)
        self.ffn = MoE(layer_id, args)
        self.attn_norm = RMSNorm(args.dim, self.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, self.norm_eps)
        self.hc_mult = hc_mult = args.hc_mult
        self.hc_sinkhorn_iters = args.hc_sinkhorn_iters
        self.hc_eps = args.hc_eps
        mix_hc = (2 + hc_mult) * hc_mult
        hc_dim = hc_mult * args.dim

        # HC 混合权重（双副本：attention 和 ffn 各有一套）
        with set_dtype(torch.float32):
            self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim))
            self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim))
            self.hc_attn_base = nn.Parameter(torch.empty(mix_hc))
            self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc))
            self.hc_attn_scale = nn.Parameter(torch.empty(3))
            self.hc_ffn_scale = nn.Parameter(torch.empty(3))

    def hc_pre(self, x: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor):
        """
        HC 前处理：将多份隐藏状态合并为一份。

        参数:
            x: 输入张量，形状 [batch, seqlen, hc_mult, dim]
            hc_fn: 混合函数权重
            hc_scale: 可学习缩放因子
            hc_base: 可学习偏置

        返回:
            y: 合并后的张量，形状 [batch, seqlen, dim]
            post: 后混合权重，用于 hc_post
            comb: 组合矩阵，用于 hc_post
        """
        shape, dtype = x.size(), x.dtype
        x = x.flatten(2).float()
        rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(x, hc_fn) * rsqrt
        pre, post, comb = hc_split_sinkhorn(mixes, hc_scale, hc_base, self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps)
        y = torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=2)
        return y.to(dtype), post, comb

    def hc_post(self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor):
        """
        HC 后处理：将一份隐藏状态扩展为多份。

        公式: y = post * x + sum_k(comb[:,:,k] * residual[:,:,k])

        参数:
            x: 输入张量，形状 [batch, seqlen, dim]
            residual: 原始多份隐藏状态，形状 [batch, seqlen, hc_mult, dim]
            post: 前混合权重
            comb: 组合矩阵

        返回:
            y: 扩展后的张量，形状 [batch, seqlen, hc_mult, dim]
        """
        y = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)
        return y.type_as(x)

    def forward(self, x: torch.Tensor, start_pos: int, input_ids: Optional[torch.Tensor]) -> torch.Tensor:
        """
        前向传播。

        参数:
            x: 输入张量，形状 [batch, seqlen, hc_mult, dim]
            start_pos: 当前位置
            input_ids: token IDs

        返回:
            输出张量，形状 [batch, seqlen, hc_mult, dim]
        """
        residual = x
        x, post, comb = self.hc_pre(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        x = self.attn_norm(x)
        x = self.attn(x, start_pos)
        x = self.hc_post(x, residual, post, comb)

        residual = x
        x, post, comb = self.hc_pre(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        x = self.ffn_norm(x)
        x = self.ffn(x, input_ids)
        x = self.hc_post(x, residual, post, comb)
        return x


class ParallelHead(nn.Module):
    """
    并行语言模型头。

    用于 Multi-Token Prediction (MTP)，将 hc_mult 份隐藏状态合并后计算 logits。

    参数:
        vocab_size: 词表大小
        dim: 隐藏层维度
        norm_eps: 归一化 epsilon
        hc_eps: HC epsilon
    """
    def __init__(self, vocab_size: int, dim: int, norm_eps: float = 1e-6, hc_eps: float = 1e-6):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.norm_eps = norm_eps
        self.hc_eps = hc_eps
        self.part_vocab_size = (vocab_size // world_size)
        self.weight = nn.Parameter(torch.empty(self.part_vocab_size, dim, dtype=torch.float32))

    def get_logits(self, x):
        """计算 logits。"""
        return F.linear(x[:, -1].float(), self.weight)

    def forward(self, x: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor, norm: RMSNorm):
        """
        前向传播。

        参数:
            x: 输入张量，形状 [batch, seqlen, hc_mult, dim]
            hc_fn, hc_scale, hc_base: HC 混合参数
            norm: 最终归一化层

        返回:
            logits: 形状 [batch, vocab_size]
        """
        x = self.hc_head(x, hc_fn, hc_scale, hc_base)
        logits = self.get_logits(norm(x))
        if world_size > 1:
            all_logits = [torch.empty_like(logits) for _ in range(world_size)]
            dist.all_gather(all_logits, logits)
            logits = torch.cat(all_logits, dim=-1)
        return logits

    def hc_head(self, x: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor):
        """
        HC 头部处理：将多份隐藏状态合并为一份。
        """
        shape, dtype = x.size(), x.dtype
        x = x.flatten(2).float()
        rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(x, hc_fn) * rsqrt
        pre = torch.sigmoid(mixes * hc_scale + hc_base) + self.hc_eps
        y = torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=2)
        return y.to(dtype)


class MTPBlock(nn.Module):
    """
    Multi-Token Prediction (MTP) 块。

    MTP 通过额外的预测头来预测多个未来 token。
    包含自己的 embed 和 head（引用主模型的）。

    参数:
        layer_id: 层索引
        args: 模型配置
    """
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__(layer_id, args)
        self.e_proj = Linear(args.dim, args.dim)
        self.h_proj = Linear(args.dim, args.dim)
        self.enorm = RMSNorm(args.dim, args.norm_eps)
        self.hnorm = RMSNorm(args.dim, args.norm_eps)
        self.norm = RMSNorm(args.dim, args.norm_eps)
        self.hc_mult = hc_mult = args.hc_mult
        hc_dim = hc_mult * args.dim
        with set_dtype(torch.float32):
            self.hc_head_fn = nn.Parameter(torch.empty(hc_mult, hc_dim))
            self.hc_head_base = nn.Parameter(torch.empty(hc_mult))
            self.hc_head_scale = nn.Parameter(torch.empty(1))
        self.embed: ParallelEmbedding = None  # 懒绑定到主模型
        self.head: ParallelHead = None

    @torch.inference_mode()
    def forward(self, x: torch.Tensor, start_pos: int, input_ids: torch.Tensor) -> torch.Tensor:
        """
        前向传播。

        融合嵌入：e = embed(input_ids), h = hidden_state
        预测: pred = Block(e + h)
        logits = head(pred)

        参数:
            x: 隐藏状态，形状 [batch, seqlen, hc_mult, dim]
            start_pos: 当前位置
            input_ids: token IDs

        返回:
            logits: 形状 [batch, vocab_size]
        """
        assert self.embed is not None and self.head is not None
        e = self.embed(input_ids)
        e = self.enorm(e)
        x = self.hnorm(x)
        x = self.e_proj(e).unsqueeze(2) + self.h_proj(x)
        x = super().forward(x, start_pos, input_ids)
        logits = self.head(x, self.hc_head_fn, self.hc_head_scale, self.hc_head_base, self.norm)
        return logits


class Transformer(nn.Module):
    """
    完整的 DeepSeek-V4 模型。

    模型流程：
    1. Embed: token_ids -> hidden_states
    2. HC Expand: hidden_states -> hc_mult 份副本
    3. N 个 Block: 交替 Attention 和 MoE
    4. Norm: 最终归一化
    5. HC Head: hc_mult 份 -> 1 份
    6. Head: hidden_states -> logits

    参数:
        args: 模型配置
    """
    def __init__(self, args: ModelArgs):
        global world_size, rank, default_dtype, scale_fmt, scale_dtype
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        default_dtype = torch.float8_e4m3fn if args.dtype == "fp8" else torch.bfloat16
        scale_fmt = "ue8m0" if args.scale_dtype == "fp8" else args.scale_fmt
        scale_dtype = torch.float8_e8m0fnu if args.scale_dtype == "fp8" else torch.float32

        super().__init__()
        self.max_seq_len = args.max_seq_len
        self.norm_eps = args.norm_eps
        self.hc_eps = args.hc_eps

        # 主体结构
        self.embed = ParallelEmbedding(args.vocab_size, args.dim)
        self.layers = torch.nn.ModuleList()
        for layer_id in range(args.n_layers):
            self.layers.append(Block(layer_id, args))
        self.norm = RMSNorm(args.dim, self.norm_eps)
        self.head = ParallelHead(args.vocab_size, args.dim, self.norm_eps, self.hc_eps)

        # MTP 块
        self.mtp = torch.nn.ModuleList()
        for layer_id in range(args.n_mtp_layers):
            self.mtp.append(MTPBlock(args.n_layers + layer_id, args))
            self.mtp[-1].embed = self.embed
            self.mtp[-1].head = self.head

        # 最终 HC Head 参数
        self.hc_mult = hc_mult = args.hc_mult
        hc_dim = hc_mult * args.dim
        with set_dtype(torch.float32):
            self.hc_head_fn = nn.Parameter(torch.empty(hc_mult, hc_dim))
            self.hc_head_base = nn.Parameter(torch.empty(hc_mult))
            self.hc_head_scale = nn.Parameter(torch.empty(1))

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, start_pos: int = 0):
        """
        前向传播。

        参数:
            input_ids: token IDs，形状 [batch, seqlen]
            start_pos: 当前位置（用于 KV 缓存）

        返回:
            logits: 形状 [batch, vocab_size]
        """
        h = self.embed(input_ids)
        # HC Expand: 扩展到 hc_mult 份
        h = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        for layer in self.layers:
            h = layer(h, start_pos, input_ids)
        logits = self.head(h, self.hc_head_fn, self.hc_head_scale, self.hc_head_base, self.norm)
        return logits


if __name__ == "__main__":
    # 测试代码
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("cuda")
    torch.manual_seed(0)
    args = ModelArgs(n_hash_layers=0)
    x = torch.randint(0, args.vocab_size, (2, 128))
    model = Transformer(args)

    print(model(x).size())
    for i in range(128, 150):
        print(i, model(x[:, 0:1], i).size())

    h = torch.randn(2, 128, args.hc_mult, args.dim)
    mtp = model.mtp[0]
    print(mtp(h, 0, x).size())
    print(mtp(h[:, 0:1], 1, x[:, 0:1]).size())
