# 功能：递归扫描指定根目录，寻找同名的 CSV/STP 文件对，并逐一调用
# render_step_multi_views.py 进行多视角渲染，处理过程输出进度条便于监控。
# python other_tools/batch_render_multi_views.py

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

# === 可配置参数（无需命令行传参，直接修改这里） ===
# 待扫描的根目录，脚本会递归查找其中的 .csv 和 .stp/.step 文件
#INPUT_ROOT = Path("/workspace/Gjj Doc/Code/BRepPFNs/BRepViewer/test")
INPUT_ROOT = Path("/workspace/Gjj Doc/Code/BRepPFNs/BRepViewer/find_parts_by_rules_out")
# 渲染脚本的绝对路径，不修改 render_step_multi_views.py 本身
RENDER_SCRIPT = Path("/workspace/Gjj Doc/Code/BRepPFNs/BRepViewer/render_step_multi_views.py")
# 渲染输出的基础目录，render_step_multi_views.py 会在该目录旁生成带文件名后缀的子目录
OUTPUT_BASE_DIR = Path("/workspace/Gjj Doc/Code/BRepPFNs/BRepViewer/output_multi_views")
# 输出文件名前缀，便于区分不同批次
FILENAME_PREFIX = "view"
# 遇到缺失配对时是否打印警告（不会中断主流程）
WARN_ON_INCOMPLETE_PAIR = True
# 进度条宽度（字符数），影响视觉长度
PROGRESS_BAR_WIDTH = 40
# === 配置结束 ===


def expected_output_dir(step_path: Path) -> Path:
    """根据 render_step_multi_views.py 的命名规则推算输出目录。"""
    base = OUTPUT_BASE_DIR.expanduser().resolve()
    return base.parent / f"{base.name}_{step_path.stem}"


def find_step_csv_pairs(root: Path) -> List[Tuple[Path, Path]]:
    """使用 os.walk 递归查找同名的 CSV 与 STEP 对。"""
    root = root.expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"输入目录不存在: {root}")

    pairs: List[Tuple[Path, Path]] = []
    for dirpath, _, filenames in os.walk(root):
        stem_to_paths: Dict[str, Dict[str, Path]] = {}
        for name in filenames:
            path = Path(dirpath) / name
            suffix = path.suffix.lower()
            if suffix not in {".csv", ".stp", ".step"}:
                continue
            stem = path.stem
            record = stem_to_paths.setdefault(stem, {})
            if suffix == ".csv":
                record["csv"] = path.resolve()
            else:
                record["step"] = path.resolve()

        for stem, record in stem_to_paths.items():
            step_path = record.get("step")
            csv_path = record.get("csv")
            if step_path and csv_path:
                pairs.append((step_path, csv_path))
            elif WARN_ON_INCOMPLETE_PAIR and (step_path or csv_path):
                missing = "csv" if step_path else "stp/step"
                print(f"[WARN] 缺少配对文件（{missing}）: {Path(dirpath) / stem}")

    return pairs


def format_duration(seconds: float) -> str:
    """将秒数格式化为 H:MM:SS。"""
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


def print_progress(done: int, total: int, elapsed: float) -> None:
    """文本进度条 + 预估剩余时间。"""
    if total <= 0:
        print("没有任务可执行")
        return
    ratio = done / total
    filled = int(PROGRESS_BAR_WIDTH * ratio)
    bar = "#" * filled + "-" * (PROGRESS_BAR_WIDTH - filled)
    percent = f"{ratio * 100:6.2f}%"
    if done > 0:
        avg = elapsed / done
        eta_seconds = avg * (total - done)
        eta = format_duration(eta_seconds)
    else:
        eta = "--:--:--"
    print(f"\r[{bar}] {done}/{total} {percent} ETA {eta}", end="", flush=True)
    if done == total:
        print()  # 换行


def build_render_command(step_path: Path, csv_path: Path) -> List[str]:
    """构造调用 render_step_multi_views.py 的命令行。"""
    cmd = [
        sys.executable,
        str(RENDER_SCRIPT),
        "--step",
        str(step_path),
        "--csv",
        str(csv_path),
        "--out-dir",
        str(OUTPUT_BASE_DIR),
        "--prefix",
        FILENAME_PREFIX,
    ]
    return cmd


def render_batch(pairs: List[Tuple[Path, Path]]) -> None:
    """顺序处理所有配对的文件并输出进度条。"""
    total = len(pairs)
    if total == 0:
        print("未找到匹配的 CSV/STP 文件对")
        return

    batch_start = time.time()
    print_progress(0, total, 0.0)
    print(f"共找到 {total} 对文件，开始渲染...")
    for idx, (step_path, csv_path) in enumerate(pairs, start=1):
        out_dir = expected_output_dir(step_path)
        if out_dir.exists():
            print(f"\n[{idx}/{total}] 已存在输出目录，跳过: {out_dir}")
            print_progress(idx, total, time.time() - batch_start)
            continue

        cmd = build_render_command(step_path, csv_path)
        print(f"\n[{idx}/{total}] 渲染: {step_path.name}")
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as exc:
            print(f"[ERROR] 渲染失败，跳过: {step_path} (错误码 {exc.returncode})")
        print_progress(idx, total, time.time() - batch_start)


def main() -> None:
    pairs = find_step_csv_pairs(INPUT_ROOT)
    render_batch(pairs)


if __name__ == "__main__":
    main()
