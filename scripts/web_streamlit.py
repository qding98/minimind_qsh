"""
MiniMind 通用 Streamlit WebUI
支持通过命令行参数指定模型路径和模型类型

使用方法:
    streamlit run web_streamlit.py -- --model_path "out/full_sft_512.pth" --model_type "sft"
    streamlit run web_streamlit.py -- --model_path "out/dpo_512.pth" --model_type "dpo"
    streamlit run web_streamlit.py -- --model_path "out/reason_512.pth" --model_type "reason"

参数说明:
    --model_path: 模型权重文件路径 (.pth 文件)
    --model_type: 模型类型 (sft/dpo/reason)，默认为 sft
    --hidden_size: 隐藏层维度，默认为 512
    --num_hidden_layers: 隐藏层数量，默认为 8
    --use_moe: 是否使用 MoE 架构，默认为 False
    --device: 运行设备 (cuda/cpu)，默认自动检测
"""

import os
import re
import sys
import argparse
import torch
import streamlit as st
from threading import Thread
from transformers import AutoTokenizer, TextIteratorStreamer
from model.model_minimind import MiniMindForCausalLM, MiniMindConfig


# ================= 解析命令行参数 =================
def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="MiniMind Streamlit WebUI")
    parser.add_argument("--model_path", type=str, required=True, help="模型权重文件路径 (.pth)")
    parser.add_argument("--model_type", type=str, default="sft", choices=["sft", "dpo", "reason"],
                        help="模型类型: sft/dpo/reason")
    parser.add_argument("--hidden_size", type=int, default=512, help="隐藏层维度")
    parser.add_argument("--num_hidden_layers", type=int, default=8, help="隐藏层数量")
    parser.add_argument("--use_moe", action="store_true", help="是否使用 MoE 架构")
    parser.add_argument("--device", type=str, default="auto", help="运行设备 (cuda/cpu/auto)")

    # Streamlit 会在 -- 之后传递参数
    args = parser.parse_args()
    return args


# 解析参数
try:
    args = parse_args()
except SystemExit:
    # 如果没有提供参数，显示帮助信息
    st.error("❌ 请通过命令行参数指定模型路径和类型！")
    st.code("""
使用示例:
streamlit run web_streamlit.py -- --model_path "out/full_sft_512.pth" --model_type "sft"
streamlit run web_streamlit.py -- --model_path "out/reason_512.pth" --model_type "reason"
    """)
    st.stop()


# 设置设备
if args.device == "auto":
    device = "cuda" if torch.cuda.is_available() else "cpu"
else:
    device = args.device


# ================= 页面配置 =================
MODEL_TYPE_NAMES = {
    "sft": "SFT (监督微调)",
    "dpo": "DPO (直接偏好优化)",
    "reason": "Reasoning (推理模型)"
}

st.set_page_config(
    page_title=f"MiniMind-{args.model_type.upper()} Chat",
    page_icon="🤖",
    layout="centered"
)

# 添加自定义样式
st.markdown("""
    <style>
        /* 推理内容折叠样式 */
        details {
            font-style: italic;
            background: rgba(222, 222, 222, 0.5);
            padding: 10px;
            border-radius: 10px;
            margin: 10px 0;
        }
        details summary {
            font-weight: bold;
            cursor: pointer;
            user-select: none;
        }
        details[open] summary {
            margin-bottom: 10px;
        }
        /* 答案内容样式 */
        .answer-content {
            background: rgba(200, 230, 255, 0.3);
            padding: 10px;
            border-radius: 10px;
            margin: 10px 0;
        }
    </style>
""", unsafe_allow_html=True)

st.title(f"🤖 MiniMind-{args.model_type.upper()} 模型对话")
st.caption(f"模型类型: {MODEL_TYPE_NAMES[args.model_type]} | 设备: {device.upper()}")


# ================= 处理 Reasoning 模型输出 =================
def process_reasoning_output_streaming(content, is_complete=False):
    """
    实时处理 Reasoning 模型的流式输出

    Args:
        content: 当前累积的模型输出
        is_complete: 是否生成完成

    Returns:
        处理后的 HTML 内容
    """
    if args.model_type != "reason":
        return content

    processed = content

    # 处理完整的 <think>...</think> 标签
    if '<think>' in processed and '</think>' in processed:
        # 如果生成完成，折叠显示
        if is_complete:
            processed = re.sub(
                r'<think>(.*?)</think>',
                r'<details><summary>💭 推理过程（点击展开）</summary><div style="white-space: pre-wrap;">\1</div></details>',
                processed,
                flags=re.DOTALL
            )
        else:
            # 生成中，展开显示
            processed = re.sub(
                r'<think>(.*?)</think>',
                r'<details open><summary>💭 推理过程</summary><div style="white-space: pre-wrap;">\1</div></details>',
                processed,
                flags=re.DOTALL
            )

    # 处理未闭合的 <think> 标签（生成中）
    elif '<think>' in processed and '</think>' not in processed:
        processed = re.sub(
            r'<think>(.*?)$',
            r'<details open><summary>💭 推理中...</summary><div style="white-space: pre-wrap; color: #666;">\1</div></details>',
            processed,
            flags=re.DOTALL
        )

    # 处理 <answer> 标签
    if '<answer>' in processed:
        if '</answer>' in processed:
            # 完整的 answer 标签
            processed = re.sub(
                r'<answer>(.*?)</answer>',
                r'<div class="answer-content">📝 <b>回答:</b><br><div style="white-space: pre-wrap;">\1</div></div>',
                processed,
                flags=re.DOTALL
            )
        else:
            # 未闭合的 answer 标签（生成中）
            processed = re.sub(
                r'<answer>(.*?)$',
                r'<div class="answer-content">📝 <b>回答:</b><br><div style="white-space: pre-wrap;">\1</div></div>',
                processed,
                flags=re.DOTALL
            )

    return processed


# ================= 加载模型 =================
@st.cache_resource
def load_model(model_path, hidden_size, num_hidden_layers, use_moe):
    """
    加载 MiniMind 模型和 Tokenizer

    Args:
        model_path: 模型权重文件路径
        hidden_size: 隐藏层维度
        num_hidden_layers: 隐藏层数量
        use_moe: 是否使用 MoE 架构

    Returns:
        model, tokenizer
    """
    print(f"正在加载模型: {model_path}")
    print(f"配置: hidden_size={hidden_size}, num_hidden_layers={num_hidden_layers}, use_moe={use_moe}")

    # 创建模型配置
    config = MiniMindConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        vocab_size=6400,
        use_moe=use_moe
    )

    # 初始化模型
    model = MiniMindForCausalLM(config)

    # 加载权重
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"找不到模型文件: {model_path}")

    state_dict = torch.load(model_path, map_location=device)

    # 清理 state_dict 中的前缀
    new_state_dict = {}
    for k, v in state_dict.items():
        # 移除 DDP 的 'module.' 前缀
        if k.startswith('module.'):
            k = k[7:]
        # 移除 torch.compile 的 '_orig_mod.' 前缀
        if k.startswith('_orig_mod.'):
            k = k[10:]
        new_state_dict[k] = v

    model.load_state_dict(new_state_dict, strict=False)
    model = model.to(device).eval()

    # 加载 Tokenizer
    tokenizer_paths = [
        './dataset/tokenizer_root',
        './model/minimind_tokenizer',
        './model',
        './MiniMind2',
        '../MiniMind2'
    ]

    tokenizer = None
    for path in tokenizer_paths:
        if os.path.exists(path):
            try:
                tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
                print(f"✓ Tokenizer 加载成功: {path}")
                break
            except Exception as e:
                print(f"✗ 尝试加载 {path} 失败: {e}")
                continue

    if tokenizer is None:
        raise RuntimeError("找不到 Tokenizer！请检查以下路径是否存在 tokenizer 文件:\n" +
                          "\n".join(tokenizer_paths))

    return model, tokenizer


# 加载模型
try:
    with st.spinner("正在加载模型，请稍候..."):
        model, tokenizer = load_model(
            args.model_path,
            args.hidden_size,
            args.num_hidden_layers,
            args.use_moe
        )
    st.success(f"✓ 模型加载成功！权重文件: {os.path.basename(args.model_path)}")
except Exception as e:
    st.error(f"❌ 模型加载失败: {e}")
    st.stop()


# ================= 侧边栏配置 =================
st.sidebar.title("⚙️ 生成参数设置")
st.sidebar.markdown("---")

max_new_tokens = st.sidebar.slider(
    "最大生成长度",
    min_value=128,
    max_value=2048,
    value=512,
    step=128,
    help="模型一次生成的最大 token 数量"
)

temperature = st.sidebar.slider(
    "Temperature",
    min_value=0.1,
    max_value=2.0,
    value=0.7,
    step=0.1,
    help="控制生成的随机性，越大越随机"
)

top_p = st.sidebar.slider(
    "Top-p (Nucleus Sampling)",
    min_value=0.1,
    max_value=1.0,
    value=0.85,
    step=0.05,
    help="核采样阈值"
)

repetition_penalty = st.sidebar.slider(
    "重复惩罚",
    min_value=1.0,
    max_value=2.0,
    value=1.1,
    step=0.1,
    help="防止模型重复生成相同内容"
)

history_turns = st.sidebar.slider(
    "历史对话轮数",
    min_value=0,
    max_value=10,
    value=3,
    step=1,
    help="携带的历史对话轮数（每轮包含用户和助手各一条消息）"
)

st.sidebar.markdown("---")
st.sidebar.markdown(f"""
**模型信息:**
- 路径: `{args.model_path}`
- 类型: {MODEL_TYPE_NAMES[args.model_type]}
- 维度: {args.hidden_size}
- 层数: {args.num_hidden_layers}
- MoE: {'是' if args.use_moe else '否'}
""")

if st.sidebar.button("🗑️ 清空对话历史"):
    st.session_state.messages = []
    st.rerun()


# ================= 对话界面 =================
# 初始化对话历史
if "messages" not in st.session_state:
    st.session_state.messages = []

# 显示历史对话
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and args.model_type == "reason":
            st.markdown(process_reasoning_output(msg["content"]), unsafe_allow_html=True)
        else:
            st.write(msg["content"])

# 用户输入
if prompt := st.chat_input("请输入你的问题..."):
    # 显示用户消息
    with st.chat_message("user"):
        st.write(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 生成助手回复
    with st.chat_message("assistant"):
        placeholder = st.empty()

        # 构建输入 prompt（使用 ChatML 格式）
        input_str = ""
        # 只取最近的 N 轮对话
        recent_messages = st.session_state.messages[-(history_turns * 2 + 1):]

        for msg in recent_messages:
            role = msg["role"]
            content = msg["content"]
            input_str += f"<|im_start|>{role}\n{content}<|im_end|>\n"
        input_str += "<|im_start|>assistant\n"

        # 调试信息
        print(f"\n{'='*50}")
        print(f"模型类型: {args.model_type}")
        print(f"输入 Prompt:\n{input_str}")
        print(f"{'='*50}\n")

        # Tokenize
        inputs = tokenizer(input_str, return_tensors='pt').to(device)

        # 生成回复
        with torch.no_grad():
            outputs = model.generate(
                inputs.input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                do_sample=True
            )

        # 解码输出（只取新生成的部分）
        new_tokens = outputs[0][inputs.input_ids.shape[1]:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True)

        # 调试信息
        print(f"模型原始输出:\n{response}")
        print(f"{'='*50}\n")

        # 处理空输出
        if not response.strip():
            response = "⚠️ [模型输出为空，请尝试调整生成参数或检查模型]"

        # 显示回复（Reasoning 模型需要特殊处理）
        if args.model_type == "reason":
            placeholder.markdown(process_reasoning_output(response), unsafe_allow_html=True)
        else:
            placeholder.write(response)

    # 保存助手回复
    st.session_state.messages.append({"role": "assistant", "content": response})


# ================= 页面底部信息 =================
st.markdown("---")
st.caption("💡 提示: 如果模型输出不理想，可以尝试调整侧边栏的生成参数")