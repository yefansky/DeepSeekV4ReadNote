"""
DeepSeek-V4 推理脚本

实现模型批量生成功能，支持：
- 交互式对话模式
- 批量输入文件模式
- 多 GPU 分布式推理
- 温度采样和贪心解码

主要功能：
1. 批量 token 生成（prefill + decode 两阶段）
2. 左填充（left-padded）批处理支持变长提示
3. 分布式推理支持（NVIDIA NCCL）
4. DeepSeek 特殊消息格式编码（包含 thinking_mode）
"""

import os
import json
import sys
from argparse import ArgumentParser
from typing import List

import torch
import torch.distributed as dist
from transformers import AutoTokenizer
from safetensors.torch import load_model

from model import Transformer, ModelArgs


current_dir = os.path.dirname(os.path.abspath(__file__))
encoding_dir = os.path.join(current_dir, '../encoding')
sys.path.insert(0, os.path.abspath(encoding_dir))
from encoding_dsv4 import encode_messages, parse_message_from_completion_text


def sample(logits, temperature: float = 1.0):
    """
    Gumbel-max 采样：等价于 multinomial 采样但 GPU 效率更高。

    使用指数噪声的 Gumbel-max trick 避免 multinomial 的 GPU->CPU 同步开销。
    原理：exp(logits / T) / sum(exp(logits / T)) 等价于从分布中采样

    参数:
        logits: 模型输出的原始 logits，形状 [vocab_size]
        temperature: 温度参数，T越大分布越平滑，T=0等同于贪心解码

    返回:
        采样的 token ID
    """
    logits = logits / max(temperature, 1e-5)
    probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
    return probs.div_(torch.empty_like(probs).exponential_(1)).argmax(dim=-1)


@torch.inference_mode()
def generate(
    model: Transformer,
    prompt_tokens: List[List[int]],
    max_new_tokens: int,
    eos_id: int,
    temperature: float = 1.0
) -> List[List[int]]:
    """
    批量生成函数，支持左填充的变长提示。

    生成流程分为两个阶段：
    1. Prefill 阶段：处理完整的提示 token，计算初始隐藏状态
    2. Decode 阶段：逐个生成新 token，直到达到 max_new_tokens 或遇到 EOS

    对于提示中的位置，使用真实 token 覆盖模型预测；对于新生成的位置，使用采样结果。

    参数:
        model: Transformer 模型实例
        prompt_tokens: 批量的提示 token 列表，每个元素是一个 token ID 列表
        max_new_tokens: 最多生成的 token 数量
        eos_id: 序列结束 token 的 ID
        temperature: 采样温度，0 表示贪心解码

    返回:
        生成的 completion token 列表（不包含原始提示）
    """
    prompt_lens = [len(t) for t in prompt_tokens]
    assert max(prompt_lens) <= model.max_seq_len, f"提示长度超过模型最大序列长度 (max_seq_len={model.max_seq_len})"
    total_len = min(model.max_seq_len, max_new_tokens + max(prompt_lens))

    # 初始化 token 矩阵，填充为 -1（表示无效位置）
    tokens = torch.full((len(prompt_tokens), total_len), -1, dtype=torch.long)
    for i, t in enumerate(prompt_tokens):
        tokens[i, :len(t)] = torch.tensor(t, dtype=torch.long)

    prev_pos = 0
    finished = torch.tensor([False] * len(prompt_tokens))
    prompt_mask = tokens != -1  # 标记哪些位置是有效的提示 token

    # 生成循环
    for cur_pos in range(min(prompt_lens), total_len):
        # Prefill: 第一次迭代处理所有提示 token；后续迭代每次只处理一个位置
        logits = model.forward(tokens[:, prev_pos:cur_pos], prev_pos)

        # 采样下一个 token
        if temperature > 0:
            next_token = sample(logits, temperature)
        else:
            next_token = logits.argmax(dim=-1)

        # 对于提示位置使用真实 token；对于新生成位置使用采样结果
        next_token = torch.where(prompt_mask[:, cur_pos], tokens[:, cur_pos], next_token)
        tokens[:, cur_pos] = next_token

        # 检查是否生成结束
        finished |= torch.logical_and(~prompt_mask[:, cur_pos], next_token == eos_id)

        prev_pos = cur_pos
        if finished.all():
            break

    # 提取生成的 token（不包含原始提示）
    completion_tokens = []
    for i, toks in enumerate(tokens.tolist()):
        toks = toks[prompt_lens[i]:prompt_lens[i]+max_new_tokens]
        if eos_id in toks:
            toks = toks[:toks.index(eos_id)]
        toks.append(eos_id)
        completion_tokens.append(toks)

    return completion_tokens


def main(
    ckpt_path: str,
    config: str,
    input_file: str = "",
    interactive: bool = True,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
) -> None:
    """
    主推理函数，初始化分布式环境、加载模型并运行推理。

    参数:
        ckpt_path: 模型 checkpoint 目录路径
        config: 模型配置文件 (JSON) 路径
        input_file: 批量推理时的输入文件路径（每行一个 prompt，以空行分隔）
        interactive: 是否启用交互式对话模式
        max_new_tokens: 每次生成的最大 token 数
        temperature: 采样温度，0 为贪心解码
    """
    # 获取分布式训练环境变量
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0"))
    local_rank = int(os.getenv("LOCAL_RANK", "0"))

    # 初始化分布式进程组（NCCL 后端用于 NVIDIA GPU 通信）
    if world_size > 1:
        dist.init_process_group("nccl")

    # 只在 rank 0 打印输出
    global print
    if rank != 0:
        print = lambda *_, **__: None

    # 设置 CUDA 设备
    torch.cuda.set_device(local_rank)
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")

    # 设置 PyTorch 默认 dtype 和线程数
    torch.set_default_dtype(torch.bfloat16)
    torch.set_num_threads(8)
    torch.manual_seed(33377335)

    # 加载模型配置
    with open(config) as f:
        args = ModelArgs(**json.load(f))

    if interactive:
        args.max_batch_size = 1

    print(args)

    # 创建模型并移动到 CUDA
    with torch.device("cuda"):
        model = Transformer(args)

    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(ckpt_path)

    print("load model")

    # 加载模型权重（支持模型并行）
    load_model(model, os.path.join(ckpt_path, f"model{rank}-mp{world_size}.safetensors"), strict=False)

    torch.set_default_device("cuda")
    print("I'm DeepSeek 👋")

    if interactive:
        # 交互式对话模式
        messages = []
        while True:
            # 获取用户输入
            if world_size == 1:
                prompt = input(">>> ")
            elif rank == 0:
                prompt = input(">>> ")
                # 广播提示到所有进程
                objects = [prompt]
                dist.broadcast_object_list(objects, 0)
            else:
                objects = [None]
                dist.broadcast_object_list(objects, 0)
                prompt = objects[0]

            # 处理特殊命令
            if prompt == "/exit":
                break
            elif prompt == "/clear":
                messages.clear()
                continue

            # 添加用户消息
            messages.append({"role": "user", "content": prompt})

            # 编码消息（DeepSeek 特殊格式，支持 thinking_mode）
            prompt_tokens = tokenizer.encode(encode_messages(messages, thinking_mode="chat"))

            # 生成回复
            completion_tokens = generate(model, [prompt_tokens], max_new_tokens, tokenizer.eos_token_id, temperature)

            # 解码回复
            completion = tokenizer.decode(completion_tokens[0])
            print(completion)

            # 解析并保存助手回复
            messages.append(parse_message_from_completion_text(completion, thinking_mode="chat"))
    else:
        # 批量推理模式
        with open(input_file) as f:
            prompts = f.read().split("\n\n")

        prompt_tokens = [
            tokenizer.encode(encode_messages([{"role": "user", "content": prompt}], thinking_mode="chat"))
            for prompt in prompts
        ]

        completion_tokens = generate(model, prompt_tokens, max_new_tokens, tokenizer.eos_token_id, temperature)
        completions = tokenizer.batch_decode(completion_tokens)

        for prompt, completion in zip(prompts, completions):
            print("Prompt:", prompt)
            print("Completion:", completion)
            print()

    # 清理分布式进程组
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = ArgumentParser(description="DeepSeek-V4 推理脚本")
    parser.add_argument("--ckpt-path", type=str, required=True, help="模型 checkpoint 目录路径")
    parser.add_argument("--config", type=str, required=True, help="模型配置文件 (JSON) 路径")
    parser.add_argument("--input-file", type=str, default="", help="批量推理时的输入文件路径")
    parser.add_argument("--interactive", action="store_true", help="启用交互式对话模式")
    parser.add_argument("--max-new-tokens", type=int, default=300, help="每次生成的最大 token 数")
    parser.add_argument("--temperature", type=float, default=0.6, help="采样温度，0 为贪心解码")
    args = parser.parse_args()
    assert args.input_file or args.interactive, "必须指定 input-file 或启用 interactive 模式"
    main(args.ckpt_path, args.config, args.input_file, args.interactive, args.max_new_tokens, args.temperature)
