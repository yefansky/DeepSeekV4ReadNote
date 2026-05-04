"""
DeepSeek-V4 模型权重转换脚本

将 HuggingFace 格式的模型权重转换为自定义格式，支持：
- 模型并行 (Model Parallelism)：将权重分片到多个 GPU
- 专家并行 (Expert Parallelism)：将 MoE 专家分配到不同 GPU
- 量化支持：FP8 和 FP4 量化格式

主要功能：
1. 将 safetensors 格式的 HuggingFace 权重读取并重新映射命名
2. 按指定维度切分权重，实现模型并行
3. 支持 FP8/FP4 量化格式转换
4. 复制 tokenizer 文件到输出目录
"""

import os
import shutil
from argparse import ArgumentParser
from glob import glob
from tqdm import tqdm, trange

import torch
from safetensors.torch import safe_open, save_file


# FP4 查找表：将 4-bit 值 (0-15) 映射到实际浮点数值
# 低4位和高4位分别存储，共16个值
# 正数: 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
# 负数: 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
FP4_TABLE = torch.tensor([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
], dtype=torch.float32)


def cast_e2m1fn_to_e4m3fn(x: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    将权重从 FP4 (e2m1fn) 格式转换为 FP8 (e4m3fn) 格式，实现无损转换。

    FP4 动态范围有限 (-6.0 到 6.0)，通过缩放因子将其映射到 FP8 的更大动态范围。

    参数:
        x: int8 类型的张量，每字节存储两个 FP4 值
        scale: 缩放因子，用于将 FP4 值扩展到 FP8 范围

    返回:
        转换后的 FP8 张量和缩放因子
    """
    assert x.dtype == torch.int8
    assert x.ndim == 2
    out_dim, in_dim = x.size()
    in_dim *= 2  # 每个字节存储2个FP4值
    fp8_block_size = 128
    fp4_block_size = 32
    assert in_dim % fp8_block_size == 0 and out_dim % fp8_block_size == 0
    assert scale.size(0) == out_dim and scale.size(1) == in_dim // fp4_block_size

    # 将int8拆分为高低4位，分别转换为浮点值
    x = x.view(torch.uint8)
    low  = x & 0x0F       # 低4位
    high = (x >> 4) & 0x0F  # 高4位
    # 使用查找表将4位索引转换为实际FP4值
    x = torch.stack([FP4_TABLE[low.long()], FP4_TABLE[high.long()]], dim=-1).flatten(2)

    # 计算最大偏移量：FP8最大值448，FP4最大值6.0
    # 6.0 * 2^6 = 384 < 448; 6.0 * 2^7 = 768 > 448
    MAX_OFFSET_BITS = 6

    bOut = out_dim // fp8_block_size
    bIn = in_dim // fp8_block_size
    # 重塑为 (bOut, fp8_block_size, bIn, fp8_block_size) 然后转置为 (bOut, bIn, fp8_block_size, fp8_block_size)
    x = x.view(bOut, fp8_block_size, bIn, fp8_block_size).transpose(1, 2)
    # scale 也做相同重塑
    scale = scale.float().view(bOut, fp8_block_size, bIn, -1).transpose(1, 2).flatten(2)
    # 计算每块的缩放偏移：scale_max / 2^MAX_OFFSET_BITS
    scale_max_offset_bits = scale.amax(dim=-1, keepdim=True) / (2**MAX_OFFSET_BITS)
    # 计算偏移量
    offset = scale / scale_max_offset_bits
    # 恢复原始形状并重复以匹配FP4块大小
    offset = offset.unflatten(-1, (fp8_block_size, -1)).repeat_interleave(fp4_block_size, dim=-1)
    x = (x * offset).transpose(1, 2).reshape(out_dim, in_dim)
    return x.to(torch.float8_e4m3fn), scale_max_offset_bits.squeeze(-1).to(torch.float8_e8m0fnu)


# 权重名称映射表：从 HuggingFace 格式映射到内部格式
# 格式: (新名称, 切分维度) - 维度为None表示不切分
mapping = {
    # Embedding 层
    "embed_tokens": ("embed", 0),
    # LayerNorm 层
    "input_layernorm": ("attn_norm", None),
    "post_attention_layernorm": ("ffn_norm", None),
    # Attention 权重
    "q_proj": ("wq", 0),
    "q_a_proj": ("wq_a", None),
    "q_a_layernorm": ("q_norm", None),
    "q_b_proj": ("wq_b", 0),
    "kv_a_proj_with_mqa": ("wkv_a", None),
    "kv_a_layernorm": ("kv_norm", None),
    "kv_b_proj": ("wkv_b", 0),
    "o_proj": ("wo", 1),
    # FFN/MoE 权重
    "gate_proj": ("w1", 0),
    "down_proj": ("w2", 1),
    "up_proj": ("w3", 0),
    # LM Head
    "lm_head": ("head", 0),

    # 内部格式的映射（直接复制）
    "embed": ("embed", 0),
    "wq_b": ("wq_b", 0),
    "wo_a": ("wo_a", 0),
    "wo_b": ("wo_b", 1),
    "head": ("head", 0),
    "attn_sink": ("attn_sink", 0),
    "weights_proj": ("weights_proj", 0),
}


def main(hf_ckpt_path, save_path, n_experts, mp, expert_dtype):
    """
    转换并保存模型权重文件为指定格式。

    参数:
        hf_ckpt_path (str): 输入的 HuggingFace checkpoint 目录路径
        save_path (str): 转换后权重的保存目录路径
        n_experts (int): 模型中专家的总数
        mp (int): 模型并行度（将模型分配到多少个 GPU）
        expert_dtype (str): 专家权重的量化格式，"fp8" 或 "fp4"

    返回:
        None
    """
    torch.set_num_threads(8)
    n_local_experts = n_experts // mp  # 每个 GPU 上的专家数量
    state_dicts = [{} for _ in range(mp)]  # 为每个 GPU 创建一个 state_dict

    # 遍历所有 safetensors 文件
    for file_path in tqdm(glob(os.path.join(hf_ckpt_path, "*.safetensors"))):
        with safe_open(file_path, framework="pt", device="cpu") as f:
            for name in f.keys():
                param: torch.Tensor = f.get_tensor(name)
                # 移除 "model." 前缀
                if name.startswith("model."):
                    name = name[len("model."):]
                # 跳过 MTP 相关的 embedding 和 head 权重
                if name.startswith("mtp.") and ("emb" in name or name.endswith("head.weight")):
                    continue
                # 名称标准化替换
                name = name.replace("self_attn", "attn")
                name = name.replace("mlp", "ffn")
                name = name.replace("weight_scale_inv", "scale")
                name = name.replace("e_score_correction_bias", "bias")
                # 提取权重类型键名
                if any(x in name for x in ["hc", "attn_sink", "tie2eid", "ape"]):
                    key = name.split(".")[-1]
                else:
                    key = name.split(".")[-2]
                # 应用映射转换
                if key in mapping:
                    new_key, dim = mapping[key]
                else:
                    new_key, dim = key, None
                name = name.replace(key, new_key)

                # 根据模型并行度分配权重
                for i in range(mp):
                    new_param = param
                    # MoE 专家权重：根据专家索引分配到对应 GPU
                    if "experts" in name and "shared_experts" not in name:
                        idx = int(name.split(".")[-3])
                        if idx < i * n_local_experts or idx >= (i + 1) * n_local_experts:
                            continue
                    # 按维度切分权重（用于张量并行）
                    elif dim is not None:
                        assert param.size(dim) % mp == 0, f"维度 {dim} 必须能被 {mp} 整除"
                        shard_size = param.size(dim) // mp
                        new_param = param.narrow(dim, i * shard_size, shard_size).contiguous()
                    state_dicts[i][name] = new_param

    # 创建输出目录
    os.makedirs(save_path, exist_ok=True)

    # 保存每个 GPU 的权重
    for i in trange(mp):
        names = list(state_dicts[i].keys())
        for name in names:
            # wo_a 权重特殊处理：需要解压缩并乘以缩放因子
            if name.endswith("wo_a.weight"):
                weight = state_dicts[i][name]
                scale = state_dicts[i].pop(name.replace("weight", "scale"))
                weight = weight.unflatten(0, (-1, 128)).unflatten(-1, (-1, 128)).float() * scale[:, None, :, None].float()
                state_dicts[i][name] = weight.flatten(2, 3).flatten(0, 1).bfloat16()
            # MoE 专家权重量化处理
            elif "experts" in name and state_dicts[i][name].dtype == torch.int8:
                if expert_dtype == "fp8":
                    # FP4 -> FP8 转换
                    scale_name = name.replace("weight", "scale")
                    weight = state_dicts[i].pop(name)
                    scale = state_dicts[i].pop(scale_name)
                    state_dicts[i][name], state_dicts[i][scale_name] = cast_e2m1fn_to_e4m3fn(weight, scale)
                else:
                    # 保持 FP4 格式
                    state_dicts[i][name] = state_dicts[i][name].view(torch.float4_e2m1fn_x2)
        # 保存为 safetensors 格式
        save_file(state_dicts[i], os.path.join(save_path, f"model{i}-mp{mp}.safetensors"))

    # 复制 tokenizer 文件
    for file in ["tokenizer.json", "tokenizer_config.json"]:
        old_file_path = os.path.join(hf_ckpt_path, file)
        new_file_path = os.path.join(save_path, file)
        if os.path.exists(old_file_path):
            shutil.copyfile(old_file_path, new_file_path)


if __name__ == "__main__":
    parser = ArgumentParser(description="转换 DeepSeek-V4 模型权重格式")
    parser.add_argument("--hf-ckpt-path", type=str, required=True, help="HuggingFace checkpoint 目录路径")
    parser.add_argument("--save-path", type=str, required=True, help="转换后权重的保存目录路径")
    parser.add_argument("--n-experts", type=int, required=True, help="模型中专家的总数")
    parser.add_argument("--model-parallel", type=int, required=True, help="模型并行度 (GPU 数量)")
    parser.add_argument("--expert-dtype", type=str, choices=["fp8", "fp4"], default=None, help="专家权重量化格式")
    args = parser.parse_args()
    assert args.n_experts % args.model_parallel == 0, "专家数量必须能被模型并行度整除"
    main(args.hf_ckpt_path, args.save_path, args.n_experts, args.model_parallel, args.expert_dtype)
