#!/usr/bin/env python3
"""批量评估并评分脚本

功能：
- 遍历 `logs` 目录下的所有 `.pth` 模型文件（形如：<name>_<hidden_size>[_moe].pth）
- 对每个模型，加载模型与 tokenizer（使用仓库中的 `model` 目录作为 tokenizer 源）
- 使用 `scripts/eval_llm.py` 中定义的 `prompts` 作为输入，对每个 prompt 生成回答
- 对回答按 四项指标 进行启发式评分：准确性(30), 完整性(30), 逻辑性(20), 代码质量(20)
- 将每个模型的分数写入 CSV，并把每个模型的回答保存到对应的 `logs/<model_dir>/eval_responses.txt`

注意：评分使用基于关键字/结构的启发式规则，不是人工判分或大模型判分。脚本提供 `--limit` 参数可限制评估模型数以节省时间和显存。
"""
from pathlib import Path
import os
import sys

# ensure repo root on sys.path so local packages (model, trainer, etc.) can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import re
import argparse
import csv
import torch
import time
from transformers import AutoTokenizer

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
import eval_llm


def parse_pth_name(pth: Path):
    """解析文件名，返回 (weight, hidden_size, use_moe)"""
    m = re.match(r"(?P<weight>.+)_(?P<hidden>\d+)(?P<moe>_moe)?\.pth$", pth.name)
    if not m:
        return None
    weight = m.group('weight')
    hidden = int(m.group('hidden'))
    use_moe = bool(m.group('moe'))
    return weight, hidden, use_moe


def score_response(prompt: str, response: str):
    """基于启发式规则给出四项子分数并返回总分。

    返回 (accuracy, completeness, logic, code_quality, total)
    分值范围：accuracy 0-30, completeness 0-30, logic 0-20, code_quality 0-20
    """
    # 规范化
    r = response.strip()
    p = prompt.strip()

    # Accuracy: 依据 prompt 中关键词在 response 中的覆盖比例
    tokens = re.findall(r"[\u4e00-\u9fff\w]+", p)
    tokens = [t for t in tokens if len(t) > 1]
    if tokens:
        hits = sum(1 for t in tokens if t in r)
        acc = min(30, 30 * (hits / len(tokens)))
    else:
        acc = 15.0

    # Completeness: 按句子数衡量（期望 >=3 句为较完整）
    sentences = re.split(r'[。！？\n]+', r)
    sentences = [s for s in sentences if s.strip()]
    completeness = min(30, 30 * (len(sentences) / 3))

    # Logic: 简单度量连接词和因果词的出现（如 因此, 所以, 因为, 但是）
    connectors = ['因此', '所以', '因为', '但是', '然而', '因此', '总之', '另外']
    conn_count = sum(r.count(c) for c in connectors)
    logic = min(20, 5 + conn_count * 3)

    # Code quality: 对于编程类 prompt（包含关键词 '写' 和 '函数' 或 'Python'），检测代码片段和关键词
    is_code_task = any(k in p for k in ['Python', '函数', '写一个', '写', '代码'])
    code_quality = 0.0
    if is_code_task:
        has_def = 'def ' in r or 'def\n' in r
        has_return = 'return ' in r
        has_import = 'import ' in r
        # 简单评分
        code_quality = 0
        if has_def and has_return:
            code_quality = 20.0
        elif has_def or has_return:
            code_quality = 12.0
        elif '```' in r or '\n    ' in r:
            code_quality = 8.0
        else:
            code_quality = 2.0

    total = acc + completeness + logic + code_quality
    # Ensure not exceed 100
    total = min(100.0, total)
    return round(acc, 2), round(completeness, 2), round(logic, 2), round(code_quality, 2), round(total, 2)


def load_model_from_pth(pth: Path, device: str):
    info = parse_pth_name(pth)
    if not info:
        raise ValueError(f"无法从文件名解析模型信息: {pth.name}")
    weight, hidden_size, use_moe = info
    num_hidden_layers = 8 if hidden_size in (512, 640) else 16
    cfg = MiniMindConfig(hidden_size=hidden_size, num_hidden_layers=num_hidden_layers, use_moe=use_moe)
    model = MiniMindForCausalLM(cfg)
    state = torch.load(str(pth), map_location='cpu')
    # load_state_dict 允许部分加载
    model.load_state_dict(state, strict=False)
    model = model.to(device).eval()
    return model, weight, hidden_size, use_moe


def main():
    parser = argparse.ArgumentParser(description='批量用 eval_llm prompts 测评 logs 下的模型并评分')
    parser.add_argument('--logs-dir', type=str, default='logs', help='存放模型的根目录（默认 logs）')
    parser.add_argument('--output-csv', type=str, default='eval_scores.csv', help='结果 CSV 文件路径')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--max_new_tokens', type=int, default=256)
    parser.add_argument('--temperature', type=float, default=0.85)
    parser.add_argument('--top_p', type=float, default=0.85)
    parser.add_argument('--limit', type=int, default=0, help='限制模型数量 (0 表示全部)')
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    pths = sorted(logs_dir.rglob('*.pth'))
    if not pths:
        print(f'在 {logs_dir} 中未找到任何 .pth 文件')
        return

    if args.limit > 0:
        pths = pths[:args.limit]

    # tokenizer 使用仓库里的 model 目录
    tokenizer = AutoTokenizer.from_pretrained('model')

    # 尝试从 eval_llm 模块获取 prompts；若未以全局变量暴露，则解析文件提取列表字面量
    prompts = getattr(eval_llm, 'prompts', None)
    if prompts is None:
        try:
            import ast
            eval_path = Path(__file__).parent / 'eval_llm.py'
            text = eval_path.read_text(encoding='utf-8')
            m = re.search(r"prompts\s*=\s*(\[[\s\S]*?\])", text)
            if not m:
                print('无法从 eval_llm.py 中取得 prompts 列表')
                return
            prompts = ast.literal_eval(m.group(1))
        except Exception as e:
            print(f'解析 prompts 失败: {e}')
            return

    rows = []
    for pth in pths:
        print(f'==> 评估模型: {pth}')
        try:
            device = args.device
            model, weight, hidden_size, use_moe = load_model_from_pth(pth, device)
        except Exception as e:
            print(f'加载模型失败: {e}')
            continue

        # 逐 prompt 生成回答并评分
        model_responses = []
        acc_sum = comp_sum = logic_sum = code_sum = total_sum = 0.0
        for prompt in prompts:
            # 构造输入模板（复用 eval_llm 的逻辑）
            conversation = [{"role": "user", "content": prompt}]
            templates = {"conversation": conversation, "tokenize": False, "add_generation_prompt": True}
            if weight == 'reason':
                templates["enable_thinking"] = True
            inputs_text = tokenizer.apply_chat_template(**templates) if weight != 'pretrain' else (tokenizer.bos_token + prompt)
            enc = tokenizer(inputs_text, return_tensors='pt', truncation=True).to(device)

            with torch.no_grad():
                gen_ids = model.generate(
                    inputs=enc['input_ids'], attention_mask=enc['attention_mask'],
                    max_new_tokens=args.max_new_tokens, do_sample=True,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                    top_p=args.top_p, temperature=args.temperature
                )
            resp = tokenizer.decode(gen_ids[0][enc['input_ids'].shape[1]:], skip_special_tokens=True)
            model_responses.append((prompt, resp))

            a, b, c, d, tot = score_response(prompt, resp)
            acc_sum += a; comp_sum += b; logic_sum += c; code_sum += d; total_sum += tot

        n = len(prompts)
        avg_acc = round(acc_sum / n, 2)
        avg_comp = round(comp_sum / n, 2)
        avg_logic = round(logic_sum / n, 2)
        avg_code = round(code_sum / n, 2)
        avg_total = round(total_sum / n, 2)

        rows.append({
            'model_path': str(pth),
            'weight': weight,
            'hidden_size': hidden_size,
            'use_moe': use_moe,
            'avg_accuracy': avg_acc,
            'avg_completeness': avg_comp,
            'avg_logic': avg_logic,
            'avg_code_quality': avg_code,
            'avg_total': avg_total,
        })

        # 保存回答到对应 logs 子目录
        out_file = pth.parent / 'eval_responses.txt'
        with open(out_file, 'w', encoding='utf-8') as f:
            for prompt, resp in model_responses:
                f.write('PROMPT:\n')
                f.write(prompt + '\n')
                f.write('RESPONSE:\n')
                f.write(resp + '\n')
                f.write('\n' + ('-'*60) + '\n')

        # 释放显存
        del model
        torch.cuda.empty_cache()

    # 写 CSV
    out_csv = Path(args.output_csv)
    with open(out_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['model_path','weight','hidden_size','use_moe','avg_accuracy','avg_completeness','avg_logic','avg_code_quality','avg_total'])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f'评估完成，结果已写入: {out_csv}')


if __name__ == '__main__':
    import argparse
    main()
