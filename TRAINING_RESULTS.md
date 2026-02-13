# 训练结果汇总

本文档汇总了项目中各阶段训练/微调的关键产物（命令、训练曲线图片、示例推理结果），以及人工评估结果汇总（见 `manual_eval_all.csv`）。下面按常见训练阶段列出代表性模型目录与示例。

**说明**：图片、命令与推理样例均存放于 `logs/<model>/` 目录下；若需查看完整内容，请打开相应目录。

---

## 目录与总体评分
- 手动评分文件：[manual_eval_all.csv](manual_eval_all.csv)

（该 CSV 包含每个模型的 accuracy/completeness/logic/code_quality/total 评分与简短备注。）

---

## 1. 预训练（pretrain）
- 目录：[logs/pretrain](logs/pretrain)
- 训练曲线：
  ![pretrain](logs/pretrain/pretrain_figure.jpg)
- 训练命令（摘录）：

```bash
nohup python /root/minimind/trainer/train_pretrain.py \
    --data_path "/root/minimind/dataset/pretrain_hq.jsonl" \
    --save_dir "/root/autodl-tmp/out" \
    --save_weight "pretrain_final" \
    --epochs "1" \
    --use_wandb \
    --wandb_project "MiniMind-Pretrain" \
    > logs\pretrain\pretrain.log 2>&1 &
```

- 推理示例（从 `logs/pretrain/eval_responses.txt` 中摘录）：

PROMPT: 你有什么特长？

RESPONSE: 我喜欢这个世界的文化，它可以说是美的。

（注：预训练模型在通用问答上的表现较差，存在脱节与生成失败的情况，详见 `manual_eval_all.csv`。）

---

## 2. 指令微调（SFT）
- 目录：[logs/sft](logs/sft)
- 训练曲线：
  ![sft](logs/sft/sft_figure.jpg)
- 训练命令（摘录）：

```bash
nohup python /root/minimind/trainer/train_full_sft.py \
    --save_dir "/root/autodl-tmp/out" \
    --from_weight "pretrain_final" \
    --data_path "/root/minimind/dataset/sft_mini_512.jsonl" \
    --save_weight "full_sft_final" \
    --batch_size "32" \
    --epochs "5" \
    --learning_rate "1e-5" \
    --max_seq_len "512" \
    --use_wandb \
    > logs\sft\sft.log 2>&1 &
```

- 推理示例（摘录自 `logs/sft/eval_responses.txt`）：

PROMPT: 你有什么特长？

RESPONSE: 我是一个大型语言模型，可以生成与给定主题相关的文本，包括文章、故事、诗歌、论文等。

（SFT 在表达稳定性上显著优于预训练权重，详见手动评分）

---

## 3. DPO（偏好优化）
- 目录：[logs/dpo](logs/dpo)
- 训练曲线：
  ![dpo](logs/dpo/dpo_figure.jpg)
- 训练命令（摘录）：

```bash
nohup python trainer/train_dpo.py \
    --save_dir "/root/autodl-tmp/out" \
    --from_weight "full_sft_final" \
    --save_weight "dpo" \
    --data_path "/root/minimind/dataset/dpo.jsonl" \
    --batch_size "4" \
    --epochs "1" \
    --learning_rate "4e-8" \
    --use_wandb \
    > logs\dpo\dpo.log 2>&1 &
```

- 推理示例（摘录自 `logs/dpo/eval_responses.txt`）：

PROMPT: 你有什么特长？

RESPONSE: 我是一个大型语言模型，被设计为能够理解、生成和翻译人类语言，以提供准确、有用的信息。

（DPO 对常规回答的准确性有一定改善，但仍存在事实错误与重复）

---

## 4. GRPO / RLAIF（策略优化与对比学习类）
- 目录：[logs/grpo](logs/grpo)（另有 `grpo_moren`、`grpo_v2` 等变体）
- 训练曲线示例：
  ![grpo](logs/grpo/grpo_figures.jpg)
- 训练命令（摘录）：

```bash
nohup python trainer/train_grpo.py \
    --save_dir "/root/autodl-tmp/out" \
    --save_weight "grpo" \
    --data_path "/root/minimind/dataset/rlaif-mini.jsonl" \
    --reward_model_path "/root/minimind/model/internlm2-1_8b-reward" \
    --learning_rate "5e-7" \
    --num_generations "4" \
    --batch_size "2" \
    --epochs "1" \
    --reasoning "0" \
    --use_wandb \
    > logs\grpo\grpo.log 2>&1 &
```

- 推理示例（摘录自 `logs/grpo/eval_responses.txt`）：

PROMPT: 你有什么特长？

RESPONSE: 作为一个AI模型，我具备广泛的知识和编程经验。我通过分析大量的数据和算法，来生成高质量的文本。

（GRPO 系列在生成连贯性上一般表现良好，但仍有重复与轻微错误）

---

## 5. PPO（强化学习）
- 目录：[logs/ppo](logs/ppo)（另有 `ppo_moren`, `ppo_v2`）
- 训练曲线：
  ![ppo](logs/ppo/ppo_figure.jpg)
- 训练命令（摘录）：

```bash
nohup python trainer/train_ppo.py \
    --save_dir "/root/autodl-tmp/out" \
    --save_weight "ppo_actor" \
    --data_path "/root/minimind/dataset/rlaif-mini.jsonl" \
    --reward_model_path "/root/minimind/model/internlm2-1_8b-reward" \
    --learning_rate "5e-7" \
    --critic_learning_rate "5e-7" \
    --batch_size "1" \
    --accumulation_steps "4" \
    --max_gen_len "512" \
    --epochs "1" \
    --reasoning "0" \
    --use_wandb \
    > logs\ppo\ppo.log 2>&1 &
```

- 推理示例（摘录自 `logs/ppo/eval_responses.txt`）：

PROMPT: 你有什么特长？

RESPONSE: 我是一个大型语言模型，没有具体的领域或任务。我的目标是提供信息、解答问题、进行对话、生成文本等。

---

## 6. 推理 / Reasoning（带思考链）
- 目录：[logs/reason](logs/reason)（另有 `reason_moren`）
- 训练曲线：
  ![reason](logs/reason/reason_figure.jpg)
- 训练命令（摘录）：

```bash
nohup python trainer/train_reason.py \
    --save_dir "/root/autodl-tmp/out" \
    --save_weight "reason_model" \
    --data_path "/root/minimind/dataset/r1_mix_1024.jsonl" \
    --from_weight "full_sft_final" \
    --learning_rate "1e-6" \
    --batch_size "2" \
    --accumulation_steps "8" \
    --max_seq_len "1024" \
    --epochs "1" \
    --use_wandb \
    --wandb_project "MiniMind-Reasoning" \
    > logs\reason\reason.log 2>&1 &
```

- 推理示例（摘录自 `logs/reason/eval_responses.txt`）：

PROMPT: 你有什么特长？

RESPONSE: （带思考/答案分段的结构，摘要与解释均呈现，详见 `logs/reason/eval_responses.txt`）

（Reasoning 模型在“思考+答案”结构上表现出更清晰的推理链，但需要进一步改善重复与细节准确性。）

---

## 附：人工评分摘要
- 完整人工评分文件：[manual_eval_all.csv](manual_eval_all.csv)
- 摘要说明：SFT/Reasoning/PPO 系列总体评分较高（总分 30+），Pretrain 与部分实验性 trial 输出质量很差或为乱码，请参阅 CSV 中的 `notes` 列获取逐模型细节。

---

## 下一步建议
- 对于表现较好的模型（见 `manual_eval_all.csv` 总分前几名），可挑选若干 prompt 执行更大规模的人类评测（A/B 测试）。
- 对于输出乱码或不稳定的模型，检查训练数据与 checkpoint 保存/加载流程（可能的数据格式或 tokenization 问题）。
- 将此文件与 [MODIFICATIONS.md](MODIFICATIONS.md) 一并提交为变更说明与结果报告。

---

## 额外变体与实验性 checkpoint
下面列出仓库中存在但未在上文单独展开的若干变体，包含训练图片与 `commands.txt`（已按原样摘录）。

### sft_v2
- 目录：[logs/sft_v2](logs/sft_v2)
- 训练曲线：
  ![sft_v2](logs/sft_v2/sft_v2.jpg)
- 训练命令（`logs/sft_v2/commands.txt`）：

```bash
nohup python /root/autodl-tmp/minimind/trainer/train_full_sft.py \
    --save_dir "/root/autodl-tmp/out" \
    --save_weight "sft_v2" \
    --from_weight "pretrain_final" \
    --data_path "./dataset/sft_mini_512.jsonl" \
    --accumulation_steps "1" \
    --batch_size "64" \
    --learning_rate "2e-5" \
    --max_seq_len "512" \
    --epochs "2" \
    --use_wandb \
    > logs\sft_v2\sft_v2.log 2>&1 &
```

### dpo_trial_2
- 目录：[logs/dpo_trial_2](logs/dpo_trial_2)
- 训练曲线：
  ![dpo_trial_2](logs/dpo_trial_2/dpo_trial_2_figure.jpg)
- 训练命令（`logs/dpo_trial_2/commands.txt`）：

```bash
nohup python trainer/train_dpo.py \
    --learning_rate "7.980611435443712e-06" \
    --beta "0.5" \
    --accumulation_steps "2" \
    --save_weight "dpo_trial_2" \
    --save_dir "/root/autodl-tmp/out" \
    --from_weight "full_sft_final" \
    --data_path "./dataset/dpo.jsonl" \
    --epochs "3" \
    --batch_size "32" \
    --device "cuda:0" \
    --use_wandb \
    > logs\dpo_trial_2\dpo_trial_2.log 2>&1 &
```

### ppo_moren
- 目录：[logs/ppo_moren](logs/ppo_moren)
- 训练曲线：
  ![ppo_moren](logs/ppo_moren/ppo_moren_figure.jpg)
- 训练命令（`logs/ppo_moren/commands.txt`）：

```bash
nohup python trainer/train_ppo.py \
    --save_dir "/root/autodl-tmp/out" \
    --save_weight "ppo_moren" \
    --data_path "./dataset/rlaif-mini.jsonl" \
    --use_wandb \
    --wandb_project "MiniMind-PPO" \
    > logs\ppo_moren\ppo_moren.log 2>&1 &
```

### ppo_v2
- 目录：[logs/ppo_v2](logs/ppo_v2)
- 训练曲线：
  ![ppo_v2](logs/ppo_v2/ppo_v2_figure.jpg)
- 训练命令（`logs/ppo_v2/commands.txt`）：

```bash
nohup python trainer/train_ppo.py \
    --save_dir "/root/autodl-tmp/out" \
    --save_weight "ppo_v2" \
    --data_path "./dataset/rlaif-mini.jsonl" \
    --learning_rate "1e-6" \
    --batch_size "32" \
    --max_seq_len "512" \
    --epochs "1" \
    --accumulation_steps "2" \
    --num_workers "12" \
    --use_wandb \
    --use_compile "0" \
    --max_gen_len "512" \
    --wandb_project "MiniMind-PPO" \
    > logs\ppo_v2\ppo_v2.log 2>&1 &
```

### reason_moren
- 目录：[logs/reason_moren](logs/reason_moren)
- 训练曲线：
  ![reason_moren](logs/reason_moren/reason_moren_figure.jpg)
- 训练命令（`logs/reason_moren/commands.txt`）：

```bash
nohup python trainer/train_reason.py \
    --save_dir "/root/autodl-tmp/out" \
    --save_weight "reason_moren" \
    --from_weight "dpo_trial_8" \
    --data_path "./dataset/r1_mix_1024.jsonl" \
    --use_wandb \
    --wandb_project "MiniMind-Reasoning" \
    > logs\reason_moren\reason_moren.log 2>&1 &
```

### lora_medical
- 目录：[logs/lora_medical](logs/lora_medical)
- 训练曲线：
  ![lora_medical](logs/lora_medical/lora_medical_figure.jpg)
- 训练命令（`logs/lora_medical/commands.txt`）：

```bash
nohup python trainer/train_lora.py \
    --save_dir "/root/autodl-tmp/out" \
    --from_weight "dpo" \
    --data_path "/root/minimind/dataset/lora_medical.jsonl" \
    --lora_name "lora_medical" \
    --epochs "10" \
    --batch_size "16" \
    --learning_rate "2e-4" \
    --use_wandb \
    > logs\lora_medical\lora_medical.log 2>&1 &
```

### grpo_moren
- 目录：[logs/grpo_moren](logs/grpo_moren)
- 训练曲线：
  ![grpo_moren](logs/grpo_moren/grpo_moren_figure.jpg)
- 训练命令（`logs/grpo_moren/commands.txt`）：

```bash
nohup python trainer/train_grpo.py \
    --save_dir "/root/autodl-tmp/out" \
    --save_weight "grpo_moren" \
    --data_path "./dataset/rlaif-mini.jsonl" \
    --use_wandb \
    --wandb_project "MiniMind-GRPO" \
    > logs\grpo_moren\grpo_moren.log 2>&1 &
```

### grpo_v2
- 目录：[logs/grpo_v2](logs/grpo_v2)
- 训练曲线：
  ![grpo_v2](logs/grpo_v2/grpo_v2_figure.jpg)
- 训练命令（`logs/grpo_v2/commands.txt`）：

```bash
# (commands file is present but empty)
```
