"""
DeepSeek-V4 GPU 计算核心 (Kernel)

使用 TileLang DSL 编写的高性能 GPU kernel 实现，主要包括：
- FP8/FP4 激活量化
- FP8/FP4 GEMM（矩阵乘法）
- 稀疏注意力机制
- Hyper-Connection Sinkhorn 归一化

TileLang: 一个用于编写 GPU kernel 的领域特定语言，通过 Python DSL 形式
自动生成 CUDA/TMA kernel，支持 warp specializations、swizzle 等优化。

依赖库说明：
- tilelang: TileLang Python SDK，用于编写和 JIT 编译 GPU kernel
- tilelang.language: TileLang 的 DSL 语法，@tilelang.jit 装饰器用于 JIT 编译
"""

import torch
import tilelang
import tilelang.language as T
from typing import Tuple, Optional


# 设置 TileLang 日志级别，只显示警告及以上
tilelang.set_log_level("WARNING")

# TileLang 编译优化配置
# TL_DISABLE_WARP_SPECIALIZED: 禁用 warp specialized 优化
# TL_DISABLE_TMA_LOWER: 禁用 TMA (Tensor Memory Access) 优化
pass_configs = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
}

# 数据类型别名定义
FP8 = "float8_e4m3"      # FP8 E4M3 格式，动态范围 -448 到 448
FP4 = "float4_e2m1fn"    # FP4 E2M1FN 格式，动态范围 -6 到 6
FE8M0 = "float8_e8m0fnu" # FP8 E8M0 格式，用于存储缩放因子
BF16 = "bfloat16"         # BF16 格式，Transformer 默认精度
FP32 = "float32"         # FP32 格式，用于中间计算
INT32 = "int32"          # INT32，用于索引


def fast_log2_ceil(x):
    """
    通过 IEEE 754 位操作快速计算 ceil(log2(x))，避免慢速的 log/ceil intrinsic。

    原理：IEEE 754 单精度浮点数格式中，指数部分存储在 bits[30:23]
    通过位操作提取指数可以直接得到 log2(x) 的值。

    参数:
        x: 输入浮点数

    返回:
        ceil(log2(x)) 的整数值
    """
    bits_x = T.reinterpret("uint32", x)
    exp_x = (bits_x >> 23) & 0xFF
    man_bits = bits_x & ((1 << 23) - 1)
    return T.Cast("int32", exp_x - 127 + T.if_then_else(man_bits != 0, 1, 0))


def fast_pow2(x):
    """
    通过 IEEE 754 位操作快速计算 2^x（x 为整数）。

    原理：将 x + 127 作为 IEEE 754 指数部分，构建单精度浮点数
    result = reinterpret<float32>((x + 127) << 23)

    参数:
        x: 整数指数

    返回:
        2^x 的浮点数值
    """
    bits_x = (x + 127) << 23
    return T.reinterpret("float32", bits_x)


def fast_round_scale(amax, fp8_max_inv):
    """
    将缩放因子舍入到最近的 2 的幂次方（用于 MXFP 量化）。

    通过 log2 向上取整和 pow2 操作实现高效计算。

    参数:
        amax: 输入的最大绝对值
        fp8_max_inv: FP8 最大值的倒数 (1/448)

    返回:
        最近的 2 的幂次方作为缩放因子
    """
    return fast_pow2(fast_log2_ceil(amax * fp8_max_inv))


@tilelang.jit(pass_configs=pass_configs)
def act_quant_kernel(
    N, block_size=128, in_dtype=BF16, out_dtype=FP8, scale_dtype=FP32,
    round_scale=False, inplace=False
):
    """
    块级 FP8 激活量化 kernel。

    量化流程：
    1. 将输入划分为 block_size 大小的块
    2. 对每块计算最大绝对值 (amax)
    3. 将值缩放到 FP8 范围 [-448, 448]

    inplace=True 时，融合量化+反量化，直接输出 BF16 格式。

    参数:
        N: 输入最后一维大小（必须是 block_size 的倍数）
        block_size: 量化块大小，默认 128
        in_dtype: 输入数据类型
        out_dtype: 输出数据类型
        scale_dtype: 缩放因子数据类型
        round_scale: 是否将缩放因子舍入到 2 的幂
        inplace: 是否进行原地量化+反量化
    """
    M = T.symbolic("M")
    fp8_min = -448.0
    fp8_max = 448.0
    fp8_max_inv = 1 / fp8_max
    num_stages = 0 if round_scale or inplace else 2
    blk_m = 32
    group_size = block_size
    compute_dtype = FP32
    out_dtype = in_dtype if inplace else out_dtype

    @T.prim_func
    def act_quant_kernel_(
        X: T.Tensor[(M, N), in_dtype],
        Y: T.Tensor[(M, N), out_dtype],
        S: T.Tensor[(M, T.ceildiv(N, group_size)), scale_dtype],
    ):
        with T.Kernel(T.ceildiv(M, blk_m), T.ceildiv(N, group_size), threads=128) as (
            pid_m,
            pid_n,
        ):
            # 分配共享内存和寄存器
            x_shared = T.alloc_shared((blk_m, group_size), in_dtype)
            x_local = T.alloc_fragment((blk_m, group_size), in_dtype)
            amax_local = T.alloc_fragment((blk_m,), compute_dtype)
            s_local = T.alloc_fragment((blk_m,), compute_dtype)
            y_local = T.alloc_fragment((blk_m, group_size), out_dtype)
            y_shared = T.alloc_shared((blk_m, group_size), out_dtype)

            for _ in T.Pipelined(1, num_stages=num_stages):
                # 复制数据到共享内存
                T.copy(X[pid_m * blk_m, pid_n * group_size], x_shared)
                T.copy(x_shared, x_local)

                # 计算块级最大绝对值
                T.reduce_absmax(x_local, amax_local, dim=1)

                # 计算缩放因子
                for i in T.Parallel(blk_m):
                    amax_local[i] = T.max(amax_local[i], 1e-4)  # 防止除零
                    if round_scale:
                        s_local[i] = fast_round_scale(amax_local[i], fp8_max_inv)
                    else:
                        s_local[i] = amax_local[i] * fp8_max_inv

                # 量化操作
                if inplace:
                    # 融合量化+反量化到 BF16
                    for i, j in T.Parallel(blk_m, group_size):
                        y_local[i, j] = T.Cast(
                            out_dtype,
                            T.Cast(compute_dtype, T.Cast(out_dtype, T.clamp(
                                x_local[i, j] / s_local[i], fp8_min, fp8_max
                            ))) * s_local[i],
                        )
                else:
                    # 纯量化
                    for i, j in T.Parallel(blk_m, group_size):
                        y_local[i, j] = T.clamp(
                            x_local[i, j] / s_local[i], fp8_min, fp8_max
                        )

                # 保存缩放因子
                for i in T.Parallel(blk_m):
                    S[pid_m * blk_m + i, pid_n] = T.Cast(scale_dtype, s_local[i])

                # 写回结果
                T.copy(y_local, y_shared)
                T.copy(y_shared, Y[pid_m * blk_m, pid_n * group_size])

    return act_quant_kernel_


def act_quant(
    x: torch.Tensor, block_size: int = 128, scale_fmt: Optional[str] = None,
    scale_dtype: torch.dtype = torch.float32, inplace: bool = False,
) -> torch.Tensor:
    """
    块级 FP8 激活量化函数（PyTorch 接口）。

    当 scale_fmt 设置时，缩放因子会被舍入到 2 的幂（MXFP 量化格式）。
    inplace=True 时执行融合的量化+反量化，直接修改输入张量。

    参数:
        x: 输入张量，形状 [..., N]，N 必须是 block_size 的倍数
        block_size: 量化块大小，默认 128
        scale_fmt: 缩放因子格式，"ue8m0" 表示 MXFP 格式
        scale_dtype: 缩放因子数据类型
        inplace: 是否原地操作

    返回:
        inplace=False: (量化后的张量, 缩放因子)
        inplace=True: 修改后的输入张量
    """
    N = x.size(-1)
    assert N % block_size == 0
    tl_dtype = FE8M0 if scale_dtype == torch.float8_e8m0fnu else FP32
    z = x.contiguous()
    y = torch.empty_like(z) if inplace else torch.empty_like(z, dtype=torch.float8_e4m3fn)
    s = z.new_empty(*z.size()[:-1], N // block_size, dtype=scale_dtype)
    kernel = act_quant_kernel(
        N, block_size, scale_dtype=tl_dtype,
        round_scale=scale_fmt is not None, inplace=inplace,
    )
    kernel(z.view(-1, N), y.view(-1, N), s.view(-1, N // block_size))
    if inplace:
        x.copy_(y)
        return x
    return y, s


@tilelang.jit(pass_configs=pass_configs)
def fp4_quant_kernel(
    N, block_size=32, in_dtype=BF16, scale_dtype=FE8M0, inplace=False
):
    """
    块级 FP4 激活量化 kernel。

    FP4 动态范围较小 (-6 到 6)，使用特殊的位操作实现高效量化。
    支持 power-of-2 缩放因子。

    参数:
        N: 输入最后一维大小（必须是 block_size 的倍数）
        block_size: 量化块大小，默认 32
        in_dtype: 输入数据类型
        scale_dtype: 缩放因子数据类型
        inplace: 是否进行原地量化+反量化
    """
    M = T.symbolic("M")
    fp4_max = 6.0
    fp4_max_inv = 1.0 / fp4_max
    blk_m = 32
    group_size = block_size
    compute_dtype = FP32
    out_dtype = in_dtype if inplace else FP4

    @T.prim_func
    def fp4_quant_kernel_(
        X: T.Tensor[(M, N), in_dtype],
        Y: T.Tensor[(M, N), out_dtype],
        S: T.Tensor[(M, T.ceildiv(N, group_size)), scale_dtype],
    ):
        with T.Kernel(T.ceildiv(M, blk_m), T.ceildiv(N, group_size), threads=128) as (
            pid_m,
            pid_n,
        ):
            x_shared = T.alloc_shared((blk_m, group_size), in_dtype)
            x_local = T.alloc_fragment((blk_m, group_size), in_dtype)
            amax_local = T.alloc_fragment((blk_m,), compute_dtype)
            s_local = T.alloc_fragment((blk_m,), compute_dtype)
            y_local = T.alloc_fragment((blk_m, group_size), out_dtype)
            y_shared = T.alloc_shared((blk_m, group_size), out_dtype)

            for _ in T.Pipelined(1, num_stages=2):
                T.copy(X[pid_m * blk_m, pid_n * group_size], x_shared)
                T.copy(x_shared, x_local)
                T.reduce_absmax(x_local, amax_local, dim=1)
                for i in T.Parallel(blk_m):
                    amax_local[i] = T.max(amax_local[i], 6 * (2**-126))  # FP4 最小正规数
                    s_local[i] = fast_round_scale(amax_local[i], fp4_max_inv)
                if inplace:
                    for i, j in T.Parallel(blk_m, group_size):
                        y_local[i, j] = T.Cast(
                            out_dtype,
                            T.Cast(compute_dtype, T.Cast(FP4, T.clamp(
                                x_local[i, j] / s_local[i], -fp4_max, fp4_max
                            ))) * s_local[i],
                        )
                else:
                    for i, j in T.Parallel(blk_m, group_size):
                        y_local[i, j] = T.clamp(
                            x_local[i, j] / s_local[i], -fp4_max, fp4_max
                        )
                for i in T.Parallel(blk_m):
                    S[pid_m * blk_m + i, pid_n] = T.Cast(scale_dtype, s_local[i])
                T.copy(y_local, y_shared)
                T.copy(y_shared, Y[pid_m * blk_m, pid_n * group_size])

    return fp4_quant_kernel_


def fp4_act_quant(
    x: torch.Tensor, block_size: int = 32, inplace: bool = False,
) -> torch.Tensor:
    """
    块级 FP4 激活量化函数（PyTorch 接口）。

    参数:
        x: 输入张量
        block_size: 量化块大小，默认 32
        inplace: 是否原地操作

    返回:
        inplace=False: (量化后的张量, 缩放因子)
        inplace=True: 修改后的输入张量
    """
    N = x.size(-1)
    assert N % block_size == 0
    z = x.contiguous()
    y = torch.empty_like(z) if inplace else z.new_empty(*z.shape[:-1], N // 2, dtype=torch.float4_e2m1fn_x2)
    s = z.new_empty(*z.size()[:-1], N // block_size, dtype=torch.float8_e8m0fnu)
    kernel = fp4_quant_kernel(N, block_size, inplace=inplace)
    kernel(z.view(-1, N), y.view(-1, y.size(-1)), s.view(-1, N // block_size))
    if inplace:
        x.copy_(y)
        return x
    return y, s


@tilelang.jit(pass_configs=pass_configs)
def fp8_gemm_kernel(N, K, out_dtype=BF16, accum_dtype=FP32, scale_dtype=FP32):
    """
    FP8 GEMM (矩阵乘法) kernel，支持双侧缩放因子。

    计算: C[M,N] = A[M,K] @ B[N,K]^T

    A 和 B 都使用 FP8 格式存储，每 128 个 K 维度元素有一个缩放因子。
    使用 FlashAttention 风格的在线 softmax 归一化提高数值稳定性。

    参数:
        N: 输出列数（矩阵 B 的行数）
        K: 矩阵 A 的列数 / 矩阵 B 的列数
        out_dtype: 输出数据类型
        accum_dtype: 累加器数据类型
        scale_dtype: 缩放因子数据类型
    """
    assert out_dtype in [BF16, FP32]

    M = T.symbolic("M")
    group_size = 128
    block_M = 32
    block_N = 128
    block_K = 128

    @T.prim_func
    def fp8_gemm_kernel_(
        A: T.Tensor[(M, K), FP8],
        B: T.Tensor[(N, K), FP8],
        C: T.Tensor[(M, N), out_dtype],
        scales_a: T.Tensor[(M, T.ceildiv(K, group_size)), scale_dtype],
        scales_b: T.Tensor[(T.ceildiv(N, group_size), T.ceildiv(K, group_size)), scale_dtype],
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (
            bx,
            by,
        ):
            # 分配共享内存
            A_shared = T.alloc_shared((block_M, block_K), FP8)
            B_shared = T.alloc_shared((block_N, block_K), FP8)
            C_shared = T.alloc_shared((block_M, block_N), out_dtype)
            Scale_C_shared = T.alloc_shared((block_M), FP32)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            C_local_accum = T.alloc_fragment((block_M, block_N), accum_dtype)

            # 启用 swizzle 优化，提高 L2 cache 利用率
            T.use_swizzle(panel_size=10)
            T.clear(C_local)
            T.clear(C_local_accum)

            K_iters = T.ceildiv(K, block_K)
            for k in T.Pipelined(K_iters, num_stages=4):
                # 复制 A 和 B 的块到共享内存
                T.copy(A[by * block_M, k * block_K], A_shared)
                T.copy(B[bx * block_N, k * block_K], B_shared)

                # 获取缩放因子
                Scale_B = T.Cast(FP32, scales_b[bx * block_N // group_size, k])
                for i in T.Parallel(block_M):
                    Scale_C_shared[i] = T.Cast(FP32, scales_a[by * block_M + i, k]) * Scale_B

                # 执行 GEMM
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)

                # 使用高精度累加器进行缩放后的累加
                for i, j in T.Parallel(block_M, block_N):
                    C_local_accum[i, j] += C_local[i, j] * Scale_C_shared[i]
                T.clear(C_local)

            # 写回结果
            T.copy(C_local_accum, C_shared)
            T.copy(C_shared, C[by * block_M, bx * block_N])

    return fp8_gemm_kernel_


def fp8_gemm(
    a: torch.Tensor, a_s: torch.Tensor, b: torch.Tensor, b_s: torch.Tensor,
    scale_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    FP8 GEMM 的 PyTorch 接口。

    计算: C[M,N] = A[M,K] @ B[N,K]^T

    A 和 B 都有各自的 per-128 块缩放因子。

    参数:
        a: FP8 格式的输入张量 A，形状 [M, K]
        a_s: A 的缩放因子，形状 [M, K//128]
        b: FP8 格式的输入张量 B，形状 [N, K]
        b_s: B 的缩放因子，形状 [N//128, K//128]
        scale_dtype: 缩放因子数据类型

    返回:
        结果张量 C，形状 [M, N]
    """
    assert a.is_contiguous() and b.is_contiguous(), "输入张量必须是连续的"
    assert a_s.is_contiguous() and b_s.is_contiguous(), "缩放因子张量必须是连续的"
    tl_dtype = FE8M0 if scale_dtype == torch.float8_e8m0fnu else FP32
    K = a.size(-1)
    M = a.numel() // K
    N = b.size(0)
    c = a.new_empty(*a.size()[:-1], N, dtype=torch.get_default_dtype())
    kernel = fp8_gemm_kernel(N, K, scale_dtype=tl_dtype)
    kernel(a.view(M, K), b, c.view(M, N), a_s.view(M, -1), b_s)
    return c


@tilelang.jit(pass_configs=pass_configs)
def sparse_attn_kernel(h: int, d: int, scale=None):
    """
    稀疏多头注意力 kernel，使用 FlashAttention 风格的在线 softmax 计算。

    对于每个 (batch, seq_pos)，通过 topk_idxs 收集 top-k 个 KV 位置，
    计算注意力时使用数值稳定的在线 max/sum 归一化方法。
    包含一个可学习的 attn_sink 偏置，用于稳定长序列注意力。

    参数:
        h: 注意力头数
        d: 每头维度
        scale: 注意力缩放因子，默认 1/sqrt(d)
    """
    b = T.symbolic("b")
    m = T.symbolic("m")
    n = T.symbolic("n")
    topk = T.symbolic("topk")
    if scale is None:
        scale = (1.0 / d) ** 0.5

    num_stages = 2
    threads = 256
    block = 64
    num_blocks = tilelang.cdiv(topk, block)

    @T.prim_func
    def sparse_attn_kernel_(
        q: T.Tensor[(b, m, h, d), BF16],
        kv: T.Tensor[(b, n, d), BF16],
        o: T.Tensor[(b, m, h, d), BF16],
        attn_sink: T.Tensor[(h,), FP32],
        topk_idxs: T.Tensor[(b, m, topk), INT32],
    ):
        with T.Kernel(m, b, threads=threads) as (bx, by):
            # 分配内存
            q_shared = T.alloc_shared((h, d), BF16)
            kv_shared = T.alloc_shared((block, d), BF16)
            o_shared = T.alloc_shared((h, d), BF16)
            acc_s_cast = T.alloc_shared((h, block), BF16)

            idxs = T.alloc_fragment(block, INT32)
            acc_s = T.alloc_fragment((h, block), FP32)
            acc_o = T.alloc_fragment((h, d), FP32)
            scores_max = T.alloc_fragment(h, FP32)
            scores_max_prev = T.alloc_fragment(h, FP32)
            scores_scale = T.alloc_fragment(h, FP32)
            scores_sum = T.alloc_fragment(h, FP32)
            sum_exp = T.alloc_fragment(h, FP32)

            T.clear(acc_o)
            T.clear(sum_exp)
            T.fill(scores_max, -T.infinity(FP32))
            T.copy(q[by, bx, :, :], q_shared)

            # 主循环：处理每个 topk 块
            for t in T.Pipelined(num_blocks, num_stages=num_stages):
                # 获取 topk 索引
                for i in T.Parallel(block):
                    idxs[i] = T.if_then_else(t * block + i < topk, topk_idxs[by, bx, t * block + i], -1)

                # 根据索引收集 KV
                for i, j in T.Parallel(block, d):
                    kv_shared[i, j] = T.if_then_else(idxs[i] != -1, kv[by, idxs[i], j], 0)

                # 初始化无效位置的分数为负无穷
                for i, j in T.Parallel(h, block):
                    acc_s[i, j] = T.if_then_else(idxs[j] != -1, 0, -T.infinity(FP32))

                # QK^T 计算
                T.gemm(q_shared, kv_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(h, block):
                    acc_s[i, j] *= scale

                # 在线 softmax：更新 max 和 sum
                T.copy(scores_max, scores_max_prev)
                T.reduce_max(acc_s, scores_max, dim=1, clear=False)
                for i in T.Parallel(h):
                    scores_scale[i] = T.exp(scores_max_prev[i] - scores_max[i])
                for i, j in T.Parallel(h, block):
                    acc_s[i, j] = T.exp(acc_s[i, j] - scores_max[i])
                T.reduce_sum(acc_s, scores_sum, dim=1)
                for i in T.Parallel(h):
                    sum_exp[i] = sum_exp[i] * scores_scale[i] + scores_sum[i]

                # 累加到输出
                T.copy(acc_s, acc_s_cast)
                for i, j in T.Parallel(h, d):
                    acc_o[i, j] *= scores_scale[i]
                T.gemm(acc_s_cast, kv_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)

            # 添加 attention sink
            for i in T.Parallel(h):
                sum_exp[i] += T.exp(attn_sink[i] - scores_max[i])

            # 最终归一化
            for i, j in T.Parallel(h, d):
                acc_o[i, j] /= sum_exp[i]

            T.copy(acc_o, o_shared)
            T.copy(o_shared, o[by, bx, :, :])

    return sparse_attn_kernel_


def sparse_attn(
    q: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor, topk_idxs: torch.Tensor, softmax_scale: float
) -> torch.Tensor:
    """
    稀疏注意力 PyTorch 接口。

    参数:
        q: Query 张量，形状 [batch, seq, heads, dim]
        kv: Key/Value 张量，形状 [batch, seq, dim]
        attn_sink: 每头的 sink 偏置
        topk_idxs: 每个位置的 top-k KV 索引
        softmax_scale: 注意力缩放因子

    返回:
        注意力输出，形状 [batch, seq, heads, dim]
    """
    b, s, h, d = q.size()
    # 填充头数到 16 以提高 kernel 效率
    if h < 16:
        q = torch.cat([q, q.new_zeros(b, s, 16 - h, d)], dim=2)
        attn_sink = torch.cat([attn_sink, attn_sink.new_zeros(16 - h)])
    o = torch.empty_like(q)
    kernel = sparse_attn_kernel(q.size(2), d, softmax_scale)
    kernel(q, kv, o, attn_sink, topk_idxs)
    if h < 16:
        o = o.narrow(2, 0, h).contiguous()
    return o


@tilelang.jit(pass_configs=pass_configs)
def hc_split_sinkhorn_kernel(hc: int, sinkhorn_iters: int, eps: float):
    """
    Hyper-Connection Split Sinkhorn 归一化 kernel。

    使用交替行/列归一化的 Sinkhorn 算法对混合权重进行归一化。
    循环：comb = comb / comb.sum(-1) -> comb = comb / comb.sum(-2)

    参数:
        hc: Hyper-Connection 多重度
        sinkhorn_iters: Sinkhorn 迭代次数
        eps: 数值稳定性的 epsilon
    """
    n = T.symbolic("n")
    mix_hc = (2 + hc) * hc
    threads = 64

    @T.prim_func
    def hc_split_sinkhorn_kernel_(
        mixes: T.Tensor[(n, mix_hc), FP32],
        hc_scale: T.Tensor[(3,), FP32],
        hc_base: T.Tensor[(mix_hc,), FP32],
        pre: T.Tensor[(n, hc), FP32],
        post: T.Tensor[(n, hc), FP32],
        comb: T.Tensor[(n, hc, hc), FP32],
    ):
        with T.Kernel(n, threads=threads) as i:
            mixes_shared = T.alloc_shared(mix_hc, FP32)
            comb_frag = T.alloc_fragment((hc, hc), FP32)
            T.copy(mixes[i, :], mixes_shared)

            # 计算 pre、post 和 comb 的基础值
            for j in T.Parallel(hc):
                pre[i, j] = T.sigmoid(mixes_shared[j] * hc_scale[0] + hc_base[j]) + eps
            for j in T.Parallel(hc):
                post[i, j] = 2 * T.sigmoid(mixes_shared[j + hc] * hc_scale[1] + hc_base[j + hc])
            for j, k in T.Parallel(hc, hc):
                comb_frag[j, k] = mixes_shared[j * hc + k + hc * 2] * hc_scale[2] + hc_base[j * hc + k + hc * 2]

            # 分配临时变量
            row_sum = T.alloc_fragment(hc, FP32)
            col_sum = T.alloc_fragment(hc, FP32)

            # 行归一化 + epsilon
            row_max = T.alloc_fragment(hc, FP32)
            T.reduce_max(comb_frag, row_max, dim=1)
            for j, k in T.Parallel(hc, hc):
                comb_frag[j, k] = T.exp(comb_frag[j, k] - row_max[j])
            T.reduce_sum(comb_frag, row_sum, dim=1)
            for j, k in T.Parallel(hc, hc):
                comb_frag[j, k] = comb_frag[j, k] / row_sum[j] + eps

            # 列归一化
            T.reduce_sum(comb_frag, col_sum, dim=0)
            for j, k in T.Parallel(hc, hc):
                comb_frag[j, k] = comb_frag[j, k] / (col_sum[k] + eps)

            # 交替 Sinkhorn 迭代
            for _ in T.serial(sinkhorn_iters - 1):
                # 行归一化
                T.reduce_sum(comb_frag, row_sum, dim=1)
                for j, k in T.Parallel(hc, hc):
                    comb_frag[j, k] = comb_frag[j, k] / (row_sum[j] + eps)
                # 列归一化
                T.reduce_sum(comb_frag, col_sum, dim=0)
                for j, k in T.Parallel(hc, hc):
                    comb_frag[j, k] = comb_frag[j, k] / (col_sum[k] + eps)

            T.copy(comb_frag, comb[i, :, :])

    return hc_split_sinkhorn_kernel_


def hc_split_sinkhorn(mixes: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor, hc_mult: int = 4, sinkhorn_iters: int = 20, eps: float = 1e-6):
    """
    Hyper-Connection Split Sinkhorn PyTorch 接口。

    参数:
        mixes: 混合权重，形状 [batch, seq, (2+hc_mult)*hc_mult]
        hc_scale: 可学习的缩放因子
        hc_base: 可学习的偏置
        hc_mult: Hyper-Connection 多重度
        sinkhorn_iters: 迭代次数
        eps: 数值稳定性参数

    返回:
        pre: 形状 [batch, seq, hc_mult]
        post: 形状 [batch, seq, hc_mult]
        comb: 形状 [batch, seq, hc_mult, hc_mult]
    """
    b, s, _ = mixes.size()
    pre = mixes.new_empty(b, s, hc_mult)
    post = mixes.new_empty(b, s, hc_mult)
    comb = mixes.new_empty(b, s, hc_mult, hc_mult)
    kernel = hc_split_sinkhorn_kernel(hc_mult, sinkhorn_iters, eps)
    kernel(mixes.view(-1, (2 + hc_mult) * hc_mult), hc_scale, hc_base,
           pre.view(-1, hc_mult), post.view(-1, hc_mult), comb.view(-1, hc_mult, hc_mult))
    return pre, post, comb


@tilelang.jit(pass_configs=pass_configs)
def fp4_gemm_kernel(N, K, out_dtype=BF16, accum_dtype=FP32, scale_dtype=FP32):
    """
    FP4 GEMM (矩阵乘法) kernel。

    计算: C[M, N] = A_fp8[M, K] @ B_fp4[N, K]^T

    A 使用 FP8 格式，每 128 个 K 元素一个缩放因子。
    B 使用 FP4 格式，每 32 个 K 元素一个 E8M0 缩放因子。
    B 实际存储为 [N, K//2] 的 float4_e2m1fn_x2 格式（每字节2个FP4值）。

    参数:
        N: 输出列数
        K: 矩阵乘法维度
        out_dtype: 输出数据类型
        accum_dtype: 累加器数据类型
        scale_dtype: 缩放因子数据类型
    """
    M = T.symbolic("M")
    act_group_size = 128
    weight_group_size = 32
    block_M = 32
    block_N = 128
    block_K = 32
    n_sub = act_group_size // block_K  # 每个 act 缩放组包含 4 个子块

    @T.prim_func
    def fp4_gemm_kernel_(
        A: T.Tensor[(M, K), FP8],
        B: T.Tensor[(N, K), FP4],
        C: T.Tensor[(M, N), out_dtype],
        scales_a: T.Tensor[(M, T.ceildiv(K, act_group_size)), scale_dtype],
        scales_b: T.Tensor[(N, T.ceildiv(K, weight_group_size)), scale_dtype],
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (
            bx,
            by,
        ):
            A_shared = T.alloc_shared((block_M, block_K), FP8)
            B_fp4_shared = T.alloc_shared((block_N, block_K), FP4)
            B_shared = T.alloc_shared((block_N, block_K), FP8)
            C_shared = T.alloc_shared((block_M, block_N), out_dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            C_local_accum = T.alloc_fragment((block_M, block_N), accum_dtype)
            scale_a_frag = T.alloc_fragment((block_M,), FP32)
            scale_b_frag = T.alloc_fragment((block_N,), FP32)

            T.use_swizzle(panel_size=10)
            T.clear(C_local)
            T.clear(C_local_accum)

            K_iters = T.ceildiv(K, block_K)
            for k in T.Pipelined(K_iters, num_stages=2):
                T.copy(A[by * block_M, k * block_K], A_shared)
                T.copy(B[bx * block_N, k * block_K], B_fp4_shared)

                # FP4 -> FP8 转换（必须通过 FP32 避免歧义）
                for i, j in T.Parallel(block_N, block_K):
                    B_shared[i, j] = T.Cast(FP8, T.Cast(FP32, B_fp4_shared[i, j]))

                # 获取权重缩放因子（每 32 个 K 元素一个）
                for i in T.Parallel(block_N):
                    scale_b_frag[i] = T.Cast(FP32, scales_b[bx * block_N + i, k])

                # 获取激活缩放因子（每 128 个 K 元素一个）
                for i in T.Parallel(block_M):
                    scale_a_frag[i] = T.Cast(FP32, scales_a[by * block_M + i, k // n_sub])

                T.gemm(A_shared, B_shared, C_local, transpose_B=True)

                # 融合缩放的累加
                for i, j in T.Parallel(block_M, block_N):
                    C_local_accum[i, j] += C_local[i, j] * scale_a_frag[i] * scale_b_frag[j]
                T.clear(C_local)

            T.copy(C_local_accum, C_shared)
            T.copy(C_shared, C[by * block_M, bx * block_N])

    return fp4_gemm_kernel_


def fp4_gemm(
    a: torch.Tensor, a_s: torch.Tensor, b: torch.Tensor, b_s: torch.Tensor,
    scale_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    FP4 GEMM 的 PyTorch 接口。

    计算: C[M, N] = A_fp8[M, K] @ B_fp4[N, K]^T

    参数:
        a: FP8 格式的输入张量 A，形状 [M, K]
        a_s: A 的缩放因子，形状 [M, K//128]
        b: FP4 格式的输入张量 B，形状 [N, K//2]，存储为 float4_e2m1fn_x2
        b_s: B 的缩放因子，形状 [N, K//32]，E8M0 格式
        scale_dtype: 缩放因子数据类型

    返回:
        结果张量 C，形状 [M, N]
    """
    assert a.is_contiguous() and b.is_contiguous(), "输入张量必须是连续的"
    assert a_s.is_contiguous() and b_s.is_contiguous(), "缩放因子张量必须是连续的"
    tl_dtype = FE8M0 if scale_dtype == torch.float8_e8m0fnu else FP32
    K = a.size(-1)
    M = a.numel() // K
    N = b.size(0)
    c = a.new_empty(*a.size()[:-1], N, dtype=torch.get_default_dtype())
    kernel = fp4_gemm_kernel(N, K, scale_dtype=tl_dtype)
    kernel(a.view(M, K), b, c.view(M, N), a_s.view(M, -1), b_s)
    return c
