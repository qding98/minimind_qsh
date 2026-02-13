# minimind 学习总结

## 一、训练总结

我在 AutoDL 上租用了一台 RTX 4090D，完成了多次训练尝试，包含：

- 预训练（1次）
- 指令微调 SFT（2 次）
- DPO（10 次试验）
- GRPO 与 PPO（各 3 次尝试）
- 推理/Reasoning（2 次）

其中：

- 预训练使用了 MiniMind 的默认参数。SFT 分别跑过一次默认参数与一次自定义参数的训练，SFT 在 5 个 epoch 内将 loss 从约 2.0 降到约 1.5。 
- 由于 DPO 的训练数据集较小，我编写了一个基于 Optuna 的调参脚本，调参后能把 loss 降到约 0.3 左右。 
- GRPO 和 PPO 的调参与运行耗时较多；为增大 batch size 我在有限资源下做了工程优化——例如把 PPO 的 reward model 放在 CPU，在计算 reward 时再移动到 GPU，这样能把 PPO 的 batch size 提升到 32，但 GPU 利用率只有 ~20%。

## 二、算法原理学习

在学习过程中我梳理并掌握了若干关键点：

- 预训练输出矩阵的含义：对于 logits 矩阵，`logits[i,j,:]` 表示第 i 个样本基于前 j 个 token 对第 j+1 个 token 的预测分数（经过 softmax 后为概率分布）。
- SFT（指令微调）通常只计算回答部分的 loss，对提问和填充部分采用 mask 策略。
- 强化学习基础与算法结构：复习了贝尔曼方程、策略梯度与 actor-critic 架构，理解了 PPO 中涉及的多个网络及其分工。

## 三、工程实践与经验

实践中积累的要点与流水线技巧：

- 启动前检查显卡状态：运行 `nvidia-smi` 确认显存与 utilization 空闲。
- 后台运行任务：使用 `nohup` 将任务放到后台并把输出写入日志；用 `swanlog`（或 `tail -f`）实时查看日志。
- 进程管理：通过 `ps -aux | grep python` 查看进程，使用 `pkill -f <pattern>` 停止指定进程，或 `pkill -9 python`（谨慎）终止所有 Python 进程。
- 调参经验：增大 batch size 有助于降低训练方差；强化学习类算法的调参复杂度更高，仍需更多尝试与数据支持。

