import os
from modelscope.hub.api import HubApi

# === 配置区 ===
# 1. 请去 modelscope.cn 创建一个新模型仓库（比如叫 minimind_test）
# 2. 填入你的 ModelScope Access Token (头像->访问令牌)
MY_TOKEN = "ms-96f08d90-b7b9-48e2-b3d0-798ff2de635f" 

# 3. 你的用户名/仓库名
REPO_ID = "qding98/minimind_test" 

# 4. 要上传的本地文件夹 (对应训练脚本的 --save_dir)
LOCAL_DIR = "/root/autodl-tmp/out"
# =============

def upload_files():
    print(f"🚀 开始上传 {LOCAL_DIR} 到 {REPO_ID}...")
    
    api = HubApi()
    api.login(MY_TOKEN)
    
    try:
        api.push_model(
            model_id=REPO_ID, 
            model_dir=LOCAL_DIR,
            visibility=1 # 1: Private(私有), 5: Public(公开)
        )
        print("✅ 模型上传成功！请在 ModelScope 查看。")
    except Exception as e:
        print(f"❌ 上传失败: {e}")

if __name__ == "__main__":
    if os.path.exists(LOCAL_DIR):
        upload_files()
    else:
        print(f"❌ 找不到目录: {LOCAL_DIR}，训练可能失败了。")
