import optuna
import subprocess
import re
import os

# ================= 配置区 =================
# 目标脚本路径
SCRIPT_PATH = "trainer/train_dpo.py"

# 固定参数 (对应你的需求)
FIXED_ARGS = {
    "save_dir": "/root/autodl-tmp/out",
    "from_weight": "full_sft_final",  # 你的 SFT 权重名
    "data_path": "./dataset/dpo.jsonl",
    "epochs": "3",
        "batch_size": "32",                # 物理显存限制，请保持小（如 4）              # 调参时建议关闭 wandb，避免生成几百个 run 污染面板
    "device": "cuda:0"
}

# 目标 Global Batch Size
TARGET_GLOBAL_BATCH_SIZE = 64
# ===========================================

def objective(trial):
    """
    Optuna 的目标函数：
    1. 定义参数空间
    2. 拼接命令行
    3. 运行训练
    4. 解析日志返回 Loss
    """
    
    # 1. 定义超参数搜索空间
    # 学习率：在 1e-7 到 1e-5 之间对数搜索
    learning_rate = trial.suggest_float("learning_rate", 1e-7, 1e-5, log=True)
    
    # Beta：在 0.1 到 0.5 之间搜索 (DPO 的温度系数)
    beta = trial.suggest_categorical("beta", [0.1, 0.2, 0.3, 0.4, 0.5])
    
    # 2. 计算梯度累积步数以凑齐 Global BS = 64（检查并修正不整除的情况）
    try:
        physical_bs = int(FIXED_ARGS["batch_size"])
        if physical_bs <= 0:
            raise ValueError
    except Exception:
        physical_bs = 1
    if TARGET_GLOBAL_BATCH_SIZE % physical_bs != 0:
        accumulation_steps = max(1, TARGET_GLOBAL_BATCH_SIZE // physical_bs)
    else:
        accumulation_steps = TARGET_GLOBAL_BATCH_SIZE // physical_bs
    
    # 3. 生成本次试验的唯一模型名，防止文件覆盖
    trial_name = f"dpo_trial_{trial.number}"
    
    # 4. 构建命令行参数列表
    # 这里把命令打散成列表传入 subprocess，避免 shell注入问题，也更安全
    # 实际上我们还需要拆分 k=v 格式给 argparse
    cmd = ["python", SCRIPT_PATH]
    cmd.extend(["--learning_rate", str(learning_rate)])
    cmd.extend(["--beta", str(beta)])
    cmd.extend(["--accumulation_steps", str(accumulation_steps)])
    cmd.extend(["--save_weight", trial_name])
    for k, v in FIXED_ARGS.items():
        cmd.extend([f"--{k}", str(v)])
    cmd.extend(["--use_wandb"])  # wandb 是 flag 参数，单独添加
    print(f"\n🚀 [Trial {trial.number}] 启动: LR={learning_rate:.2e}, Beta={beta}")
    
    # 5. 执行训练并捕获输出（把每个 trial 的输出写入单独日志，方便离线查看）
    trial_log = f"dpo_trial_{trial.number}.log"
    print(f"运行命令: {' '.join(cmd)} -> 输出日志: {trial_log}")
    try:
        # 实时流式读取子进程 stdout/stderr 并写入 logs/dpo_trial，这样可以集中管理所有 trial 日志
        trial_log_dir = os.path.join("logs", "dpo_trial")
        os.makedirs(trial_log_dir, exist_ok=True)
        trial_log = os.path.join(trial_log_dir, f"dpo_trial_{trial.number}.log")
        print(f"运行命令: {' '.join(cmd)} -> 输出日志: {trial_log}")

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        log_output = ""
        with open(trial_log, 'w', encoding='utf-8') as f:
            f.write('--- STREAM START ---\n')
            f.flush()
            # 逐行读取并写入文件，同时累积到 log_output 以便后续解析
            for line in proc.stdout:
                f.write(line)
                f.flush()
                log_output += line

        proc.wait()
        ret = proc.returncode

        if ret != 0:
            print(f"❌ 训练脚本报错 (Exit Code {ret}), 详见 {trial_log}")
            return float('inf')

        # 6. 使用正则从日志中提取 dpo_loss
        losses = re.findall(r"dpo_loss:\s*([\d\.]+)", log_output)

        if not losses:
            print(f"❌ 未找到 Loss，训练可能失败，详见 {trial_log}")
            return float('inf')

        # 策略：取最后 10% 的 step 的平均 loss 作为本轮表现
        last_n = max(1, len(losses) // 10)
        final_loss = sum(map(float, losses[-last_n:])) / last_n

        print(f"✅ [Trial {trial.number}] 结束, Final DPO Loss: {final_loss:.4f}")
        return final_loss

    except Exception as e:
        print(f"❌ 调用训练脚本异常: {e}")
        return float('inf')

if __name__ == "__main__":
    # 创建 Study 对象，方向是 minimize (最小化 Loss)
    # storage="sqlite:///dpo_optuna.db" 可以保存断点，这里为了简单用内存
    study = optuna.create_study(direction="minimize")
    
    # 运行 10 次试验 (你可以根据时间调整，10次 * 6分钟 = 1小时)
    print("🤖 开始 Optuna 自动调参...")
    study.optimize(objective, n_trials=10)
    
    # 输出结果
    print("\n" + "="*40)
    print("🏆 调参完成！最优参数如下：")
    print(f"Best Trial: {study.best_trial.number}")
    print(f"Best Loss:  {study.best_value:.4f}")
    print("Best Params:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")
    print("="*40)