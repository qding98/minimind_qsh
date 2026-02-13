# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

MiniMind 是一个从零开始训练的超小型语言模型项目（最小仅 25.8M 参数），旨在以极低成本（约3元人民币 + 2小时）完成大语言模型的全流程训练。项目包含预训练(Pretrain)、监督微调(SFT)、LoRA微调、直接偏好优化(DPO)、强化学习训练(PPO/GRPO/SPO)、模型蒸馏等完整训练流程。

**重要提示**: 这是从云服务器（autodl）迁移的项目，部分脚本中的路径仍然是 autodl 服务器路径，需要根据实际情况调整。训练好的模型保存在 `out/` 文件夹下。

## 核心架构

### 模型结构
- **基础架构**: Transformer Decoder-Only（类似 Llama3.1）
- **位置编码**: RoPE (Rotary Position Embedding)，支持 YaRN 算法进行长度外推
- **归一化**: RMSNorm（预标准化）
- **激活函数**: SwiGLU
- **注意力机制**: 支持 Flash Attention 和 KV Cache
- **MoE 支持**: 可选的混合专家模型（基于 DeepSeek-V2 的 MixFFN）

### 模型配置文件
- `model/model_minimind.py`: 核心模型定义
  - `MiniMindConfig`: 模型配置类
  - `MiniMind`: 主模型类（继承自 PreTrainedModel 和 GenerationMixin）
  - 支持 Dense 和 MoE 两种架构
- `model/model_lora.py`: LoRA 微调相关实现

### 数据处理
- `dataset/lm_dataset.py`: 数据集加载和预处理
  - `PretrainDataset`: 预训练数据集
  - `SFTDataset`: 监督微调数据集
  - `DPODataset`: DPO 训练数据集
- 数据格式:
  - 预训练: `{"text": "..."}`
  - SFT: `{"conversations": [{"role": "user/assistant", "content": "..."}]}`
  - DPO: `{"chosen": [...], "rejected": [...]}`

## 训练流程

### 1. 预训练 (Pretrain)
```bash
cd trainer
python train_pretrain.py
# 或多卡训练
torchrun --nproc_per_node N train_pretrain.py
```
- 脚本: `trainer/train_pretrain.py`
- 数据: `dataset/pretrain_hq.jsonl` (推荐)
- 输出: `out/pretrain_*.pth`
- 关键参数:
  - `--hidden_size`: 隐藏层维度（512/768）
  - `--num_hidden_layers`: 层数（8/16）
  - `--max_seq_len`: 最大序列长度（约340 tokens）
  - `--use_moe`: 是否使用 MoE 架构

### 2. 监督微调 (SFT)
```bash
cd trainer
python train_full_sft.py
```
- 脚本: `trainer/train_full_sft.py`
- 数据: `dataset/sft_mini_512.jsonl` (推荐快速训练)
- 输出: `out/full_sft_*.pth`
- 基于预训练模型进行微调

### 3. LoRA 微调
```bash
cd trainer
python train_lora.py
```
- 脚本: `trainer/train_lora.py`
- 输出: `out/lora_xxx_*.pth`
- 用于领域适配（医疗、自我认知等）

### 4. DPO 训练 (RLHF)
```bash
cd trainer
python train_dpo.py
```
- 脚本: `trainer/train_dpo.py`
- 数据: `dataset/dpo.jsonl`
- 输出: `out/dpo_*.pth`

### 5. RLAIF 训练 (PPO/GRPO/SPO)
```bash
cd trainer
python train_ppo.py    # PPO
python train_grpo.py   # GRPO
python train_spo.py    # SPO (实验性)
```
- 需要奖励模型: `internlm2-1_8b-reward` (放在项目同级目录)
- 数据: `dataset/rlaif-mini.jsonl`

### 6. 推理模型训练 (Reasoning)
```bash
cd trainer
python train_reason.py
```
- 数据: `dataset/r1_mix_1024.jsonl`
- 输出格式: `<think>...</think><answer>...</answer>`

## 模型推理和评估

### 命令行推理
```bash
# 使用 PyTorch 原生模型
python eval_llm.py --weight full_sft --save_dir out

# 使用 Transformers 格式模型
python eval_llm.py --load_from ./MiniMind2

# 使用 LoRA 权重
python eval_llm.py --weight dpo --lora_weight lora_medical
```

### WebUI 启动
```bash
streamlit run web_demo.py
```

### 模型转换
```bash
# PyTorch <-> Transformers 互转
python scripts/convert_model.py
```

## 路径配置注意事项

**重要**: 项目从 autodl 服务器迁移，需要检查和修改以下路径：

1. **训练脚本中的默认路径**:
   - `train_pretrain.py`: `--save_dir` 默认为 `/root/autodl-tmp/out`
   - 其他训练脚本可能也有类似的 autodl 路径
   - **建议**: 修改为相对路径 `../out` 或当前环境的绝对路径

2. **数据集路径**:
   - 默认数据路径: `../dataset/`
   - 确保数据文件已下载到 `dataset/` 目录

3. **模型保存路径**:
   - 训练模型保存在 `out/` 文件夹
   - 检查点保存在 `checkpoints/` 文件夹

## 断点续训

所有训练脚本支持断点续训：
```bash
python train_xxx.py --from_resume 1
```
- 自动检测 `checkpoints/` 目录下的检查点
- 支持跨 GPU 数量恢复
- 支持 wandb 记录连续性

## 第三方工具集成

### vLLM 推理
```bash
vllm serve ./MiniMind2 --served-model-name "minimind"
```

### llama.cpp
1. 转换模型: `python convert_hf_to_gguf.py ../minimind/MiniMind2`
2. 量化: `./build/bin/llama-quantize ... Q4_K_M`
3. 推理: `./build/bin/llama-cli -m ...`

### Ollama
```bash
ollama run jingyaogong/minimind2
```

## 开发建议

1. **环境配置**:
   - Python >= 3.10
   - PyTorch >= 2.0（支持 CUDA）
   - 安装依赖: `pip install -r requirements.txt`

2. **训练建议**:
   - 单卡 3090: 可训练 26M-104M 参数模型
   - 使用梯度累积降低显存需求
   - 推荐使用 bfloat16 混合精度训练

3. **数据准备**:
   - 从 ModelScope/HuggingFace 下载数据集
   - 最小配置: `pretrain_hq.jsonl` + `sft_mini_512.jsonl`

4. **模型选择**:
   - MiniMind2-Small (26M): 快速实验
   - MiniMind2 (104M): 更好效果
   - MiniMind2-MoE (145M): 混合专家模型

## 常见问题

1. **路径错误**: 检查所有 autodl 相关路径，改为当前环境路径
2. **显存不足**: 减小 batch_size 或增加 accumulation_steps
3. **数据格式**: 确保 jsonl 文件每行是合法的 JSON 对象
4. **模型加载**: PyTorch 模型需要先转换为 Transformers 格式才能使用 transformers 库

## 项目特色

- **完全从零实现**: 不依赖第三方抽象接口，所有核心算法使用 PyTorch 原生实现
- **极低成本**: 单卡 3090 约 2 小时 + 3 元成本即可训练出可用模型
- **全流程开源**: 包含从 Tokenizer 训练到 RLAIF 的完整代码
- **教学友好**: 代码注释详细，适合 LLM 初学者学习

## 参考资源

- 官方仓库: https://github.com/jingyaogong/minimind
- ModelScope: https://www.modelscope.cn/models/gongjy/MiniMind2
- HuggingFace: https://huggingface.co/jingyaogong/MiniMind2
