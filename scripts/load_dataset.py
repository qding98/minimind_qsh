import os
from modelscope.hub.file_download import dataset_file_download
from modelscope.hub.snapshot_download import snapshot_download

#Path configuration
dataset_save_dir = './dataset'
model_save_dir = './model/internlm2-1_8b-reward'

# === 任务 1: 下载 RLHF/PPO 需要的数据集 ===
dataset_id = 'gongjy/minimind_dataset'
target_data_files = [
    'r1_mix_1024.jsonl',
]

# === 任务 2: 下载 Reward Model (InternLM2-1.8B) ===
# 🚨 修正点：这里改成了官方正确的 ModelScope ID
reward_model_id = 'Shanghai_AI_Laboratory/internlm2-1_8b-reward'

if __name__ == "__main__":
    # --- 1. 下载数据集 ---
    print(f"\n=== 📦 任务 1: 下载数据集到 {dataset_save_dir} ===")
    os.makedirs(dataset_save_dir, exist_ok=True)
    
    for file_name in target_data_files:
        print(f"\n⬇️  正在下载数据集文件: {file_name} ...")
        try:
            file_path = dataset_file_download(
                dataset_id,
                file_name,
                local_dir=dataset_save_dir
            )
            print(f"✅ 数据集下载成功: {file_path}")
        except Exception as e:
            print(f"❌ 数据集下载失败 {file_name}: {e}")

    # --- 2. 下载 Reward Model ---
    print(f"\n=== 🤖 任务 2: 下载 Reward Model 到 {model_save_dir} ===")
    
    try:
        print(f"⬇️  正在从 {reward_model_id} 拉取模型 (这可能需要几分钟)...")
        model_path = snapshot_download(
            reward_model_id,
            local_dir=model_save_dir
        )
        print(f"✅ 模型下载成功！路径: {model_path}")

    except Exception as e:
        print(f"❌ 模型下载失败: {e}")

    print("\n=== 🎉 所有下载任务完成 ===")
