#!/usr/bin/env python3
"""批量修改 logs/*/commands.txt 文件为 nohup 多行格式并追加日志重定向。

行为：
- 遍历 `logs` 目录下所有子目录，寻找名为 `commands.txt` 的文件。
- 读取原始命令行（支持一行命令），将其转换为：
  nohup python <script> \
      --arg "value" \
      --flag \
  > logs\<dir>\<dir>.log 2>&1 &
- 修改前会保存备份为 `commands.txt.bak`（除非使用 `--no-backup`）。
- 支持 `--dry-run` 仅打印将被修改的文件和新内容，不写文件。
"""
from pathlib import Path
import shlex
import argparse
import shutil
import os
import datetime


def format_command(tokens, log_dir_name):
    # tokens: list of shell tokens, first token may be 'python' or a script path
    i = 0
    if tokens and tokens[0] == 'python':
        i = 1

    if i >= len(tokens):
        raise ValueError('无法解析命令：缺少脚本路径')

    script = tokens[i]
    args = tokens[i+1:]

    lines = []
    lines.append(f"nohup python {script} \\")

    j = 0
    while j < len(args):
        tok = args[j]
        # 长选项或短选项
        if tok.startswith('--'):
            # 如果下一个存在且不是以 -- 开头，则把它当作该选项的值
            if j + 1 < len(args) and not args[j+1].startswith('--'):
                val = args[j+1]
                # 使用双引号包裹值
                lines.append(f"    {tok} \"{val}\" \\")
                j += 2
            else:
                # 纯 flag
                lines.append(f"    {tok} \\")
                j += 1
        else:
            # 位置参数或其他，直接作为一行
            lines.append(f"    {tok} \\")
            j += 1

    # 最后一行的反斜杠保持（示例中每行结尾都有 \），然后添加重定向行
    log_path = f"logs\\{log_dir_name}\\{log_dir_name}.log"
    lines.append(f"    > {log_path} 2>&1 &")
    return '\n'.join(lines) + '\n'


def process_file(p: Path, dry_run: bool = False, backup: bool = True):
    text = p.read_text(encoding='utf-8').strip()
    if not text:
        print(f"跳过空文件: {p}")
        return

    # 若文件已经以 nohup 开头，跳过
    if text.lstrip().startswith('nohup'):
        print(f"已是 nohup 格式，跳过: {p}")
        return

    try:
        tokens = shlex.split(text)
    except Exception:
        # 如果无法用 shlex 解析，退回到简单按空格分割
        tokens = text.split()

    parent = p.parent
    log_dir_name = parent.name

    new_content = format_command(tokens, log_dir_name)

    if dry_run:
        print(f"[DRY-RUN] {p}\n--- 新内容 ---\n{new_content}\n")
        return

    # 备份
    if backup:
        bak = p.with_suffix(p.suffix + '.bak')
        timestamp = datetime.datetime.now().strftime('%Y%m%d%H%M%S')
        bak = p.with_name(p.name + f'.bak.{timestamp}')
        shutil.copy2(p, bak)
        print(f"已备份: {p} -> {bak}")

    p.write_text(new_content, encoding='utf-8')
    print(f"已修改: {p}")


def main():
    parser = argparse.ArgumentParser(description='批量将 logs/*/commands.txt 转为 nohup 多行并追加日志重定向')
    parser.add_argument('--logs-dir', type=str, default='logs', help='logs 目录路径，默认 ./logs')
    parser.add_argument('--dry-run', action='store_true', help='仅显示修改内容，不写入')
    parser.add_argument('--no-backup', action='store_true', help='不创建备份文件')
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    if not logs_dir.exists():
        print(f"目录不存在: {logs_dir}")
        return

    # 找到所有 commands.txt
    files = list(logs_dir.rglob('commands.txt'))
    if not files:
        print(f"未找到任何 commands.txt 于 {logs_dir}")
        return

    for f in files:
        try:
            process_file(f, dry_run=args.dry_run, backup=not args.no_backup)
        except Exception as e:
            print(f"处理 {f} 时出错: {e}")


if __name__ == '__main__':
    main()
