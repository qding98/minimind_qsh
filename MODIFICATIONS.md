# MiniMind 项目 — 新增/修改脚本说明

本文档总结了我在原有 MiniMind 项目基础上新增或修改的脚本（均位于 `scripts/`），并给出简要使用示例与注意事项。

**新增 / 修改的脚本列表**

- `web_streamlit.py` (新增/用于部署)
  - 路径：scripts/web_streamlit.py
  - 作用：基于 Streamlit 快速搭建一个 Web UI，用于加载指定 `.pth` 权重并进行对话式推理；对 `reason` 型模型支持把 `<think>` 区块折叠显示。
  - 用法示例：
    ```bash
    streamlit run scripts/web_streamlit.py -- --model_path "logs/sft/full_sft_final_512.pth" --model_type sft --hidden_size 512
    ```
  - 说明：脚本会自动在若干候选路径查找 tokenizer（`./model`, `./dataset/tokenizer_root` 等），请确保仓库中存在 tokenizer 文件或指定合适路径。

- `upload_model.py` (新增/用于上传)
  - 路径：scripts/upload_model.py
  - 作用：将本地训练产物（`--save_dir`）上传到 ModelScope（使用 `modelscope` SDK）。
  - 配置：在文件顶部填写 `MY_TOKEN`, `REPO_ID`, `LOCAL_DIR` 后运行。
  - 用法示例：
    ```bash
    python scripts/upload_model.py
    ```

- `tune_dpo.py` (新增/或改写用于超参搜索)
  - 路径：scripts/tune_dpo.py
  - 作用：使用 Optuna 自动搜索 DPO 训练超参数（示例搜索 `learning_rate` 与 `beta`），每个 trial 会通过子进程运行 `trainer/train_dpo.py` 并把输出写到 `logs/dpo_trial/`。
  - 用法示例：
    ```bash
    python scripts/tune_dpo.py
    ```
  - 输出：每个 trial 的日志保存在 `logs/dpo_trial/dpo_trial_{i}.log`。

- `batch_eval_and_score.py` (新增/评估)
  - 路径：scripts/batch_eval_and_score.py
  - 作用：遍历 `logs/` 下的 `.pth` 权重，按 `scripts/eval_llm.py` 的 `prompts` 逐条生成回答，保存每个模型的 `eval_responses.txt`，并把自动评分写入 `eval_scores.csv`（脚本默认使用启发式评分）。
  - 运行示例（建议先小批量测试）：
    ```bash
    conda activate minimind
    python scripts/batch_eval_and_score.py --device cpu --limit 2
    ```
  - 说明：脚本会尝试把仓库根目录加入 `sys.path` 以便导入本地 `model` 包；若你的环境中已安装 `transformers`/依赖并配置好 `minimind` 环境，直接运行即可。

- `load_dataset.py` (新增/下载数据集)
  - 路径：scripts/load_dataset.py
  - 作用：使用 ModelScope SDK 下载公开数据集与 reward 模型（示例 `internlm2-1_8b-reward`），保存到 `./dataset` 与 `./model/...`。
  - 用法示例：
    ```bash
    python scripts/load_dataset.py
    ```

**其他辅助脚本**

- `scripts/organize_logs.py`：把 `logs` 下的 `.log` 文件移动到以文件名为目录的子文件夹中（已运行，用于整理 logs）。
- `scripts/patch_commands.py`：把 `logs/*/commands.txt` 批量转换为 `nohup python ... \` 多行格式并追加日志重定向（运行前会备份 `commands.txt.bak.*`）。

---

备注与建议：

- 若要在服务器上长期运行推理或训练任务，建议将 `web_streamlit.py` 的 `--device` 指向 GPU（例如 `cuda:0`），并确保 tokenizer 路径可用。
- `tune_dpo.py` 与 `batch_eval_and_score.py` 会产生大量日志与训练/评估文件（位于 `logs/`），请确保磁盘空间充足并定期清理不需要的 trial 日志。
