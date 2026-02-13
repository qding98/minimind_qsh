#!/usr/bin/env python3
"""脚本：按文件名为子文件夹整理 logs 目录下的日志文件。

行为：
- 遍历指定目录下的文件（默认 `logs`），仅处理文件（非子目录）。
- 默认只处理后缀为 `.log` 的文件（可通过 `--ext` 改变或使用 `all` 处理所有文件）。
- 为每个文件创建一个以不含后缀的文件名为名的子目录，并把文件移动进去。
- 支持 `--dry-run` 查看将要执行的动作，支持 `--overwrite` 覆盖目标已存在文件。
"""
from pathlib import Path
import argparse
import shutil


def organize_logs(logs_dir: Path, exts, dry_run: bool = False, overwrite: bool = False):
    logs_dir = Path(logs_dir)
    if not logs_dir.exists():
        print(f"目录不存在: {logs_dir}")
        return

    files = [p for p in logs_dir.iterdir() if p.is_file()]
    if not files:
        print(f"在 {logs_dir} 中未发现文件。")
        return

    for p in files:
        if exts != "all":
            if p.suffix.lower() not in exts:
                continue

        name = p.stem
        dest_dir = logs_dir / name
        dest_file = dest_dir / p.name

        if p.parent == dest_dir:
            # 已经在目标目录里，跳过
            continue

        if dry_run:
            print(f"[DRY-RUN] 将: {p} -> {dest_file}")
            continue

        dest_dir.mkdir(parents=True, exist_ok=True)

        if dest_file.exists():
            if overwrite:
                shutil.move(str(p), str(dest_file))
                print(f"已覆盖并移动: {p} -> {dest_file}")
            else:
                # 找到一个不冲突的名字
                i = 1
                while True:
                    new_name = f"{p.stem}_{i}{p.suffix}"
                    new_dest = dest_dir / new_name
                    if not new_dest.exists():
                        shutil.move(str(p), str(new_dest))
                        print(f"目标已存在，移动为: {p} -> {new_dest}")
                        break
                    i += 1
        else:
            shutil.move(str(p), str(dest_file))
            print(f"移动: {p} -> {dest_file}")


def parse_exts(exts_str):
    if exts_str == "all":
        return "all"
    parts = [e.strip().lower() for e in exts_str.split(",") if e.strip()]
    # ensure leading dot
    parts = [e if e.startswith(".") else f".{e}" for e in parts]
    return set(parts)


def main():
    parser = argparse.ArgumentParser(description="按文件名整理 logs 目录下的日志文件到子目录")
    parser.add_argument("--logs-dir", type=str, default="logs", help="要整理的日志目录，默认：logs")
    parser.add_argument("--ext", type=str, default="log", help="处理的后缀名，逗号分隔（例如: log,txt）或'all' 表示所有文件，默认：log")
    parser.add_argument("--dry-run", action="store_true", help="仅显示将要执行的操作，不实际移动")
    parser.add_argument("--overwrite", action="store_true", help="当目标文件已存在时覆盖（默认是不覆盖，会重命名）")
    args = parser.parse_args()

    exts = parse_exts(args.ext)
    organize_logs(Path(args.logs_dir), exts, dry_run=args.dry_run, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""脚本：按文件名为子文件夹整理 logs 目录下的日志文件。

行为：
- 遍历指定目录下的文件（默认 `logs`），仅处理文件（非子目录）。
- 默认只处理后缀为 `.log` 的文件（可通过 `--ext` 改变或使用 `all` 处理所有文件）。
- 为每个文件创建一个以不含后缀的文件名为名的子目录，并把文件移动进去。
- 支持 `--dry-run` 查看将要执行的动作，支持 `--overwrite` 覆盖目标已存在文件。
"""
from pathlib import Path
import argparse
import shutil


def organize_logs(logs_dir: Path, exts, dry_run: bool = False, overwrite: bool = False):
    logs_dir = Path(logs_dir)
    if not logs_dir.exists():
        print(f"目录不存在: {logs_dir}")
        return

    files = [p for p in logs_dir.iterdir() if p.is_file()]
    if not files:
        print(f"在 {logs_dir} 中未发现文件。")
        return

    for p in files:
        if exts != "all":
            if p.suffix.lower() not in exts:
                continue

        name = p.stem
        dest_dir = logs_dir / name
        dest_file = dest_dir / p.name

        if p.parent == dest_dir:
            # 已经在目标目录里，跳过
            continue

        if dry_run:
            print(f"[DRY-RUN] 将: {p} -> {dest_file}")
            continue

        dest_dir.mkdir(parents=True, exist_ok=True)

        if dest_file.exists():
            if overwrite:
                shutil.move(str(p), str(dest_file))
                print(f"已覆盖并移动: {p} -> {dest_file}")
            else:
                # 找到一个不冲突的名字
                i = 1
                while True:
                    new_name = f"{p.stem}_{i}{p.suffix}"
                    new_dest = dest_dir / new_name
                    if not new_dest.exists():
                        shutil.move(str(p), str(new_dest))
                        print(f"目标已存在，移动为: {p} -> {new_dest}")
                        break
                    i += 1
        else:
            shutil.move(str(p), str(dest_file))
            print(f"移动: {p} -> {dest_file}")


def parse_exts(exts_str):
    if exts_str == "all":
        return "all"
    parts = [e.strip().lower() for e in exts_str.split(",") if e.strip()]
    # ensure leading dot
    parts = [e if e.startswith(".") else f".{e}" for e in parts]
    return set(parts)


def main():
    parser = argparse.ArgumentParser(description="按文件名整理 logs 目录下的日志文件到子目录")
    parser.add_argument("--logs-dir", type=str, default="logs", help="要整理的日志目录，默认：logs")
    parser.add_argument("--ext", type=str, default="log", help="处理的后缀名，逗号分隔（例如: log,txt）或'all' 表示所有文件，默认：log")
    parser.add_argument("--dry-run", action="store_true", help="仅显示将要执行的操作，不实际移动")
    parser.add_argument("--overwrite", action="store_true", help="当目标文件已存在时覆盖（默认是不覆盖，会重命名）")
    args = parser.parse_args()

    exts = parse_exts(args.ext)
    organize_logs(Path(args.logs_dir), exts, dry_run=args.dry_run, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
