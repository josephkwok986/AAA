#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
根据可配置规则，从 BRepNet CSV + STEP 目录中筛选零件 A/B/C 并复制对应的 .csv/.stp。

默认仅使用面标签统计，保证速度；几何细粒度规则（如小半径等）可后续按需扩展。

使用方式：直接修改文件开头的全局配置（路径、阈值、数量上限），保存后运行本脚本即可。
"""
import shutil
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd
from types import SimpleNamespace
try:
    from tqdm import tqdm
except Exception:
    tqdm = None

# python other_tools/find_parts_by_rules.py

# 标签含义：0 ExtrudeSide, 1 ExtrudeEnd, 2 CutSide, 3 CutEnd, 4 Fillet, 5 Chamfer, 6 RevolveSide, 7 RevolveEnd

# ====================== 全局配置（可直接修改） ======================
# 路径配置
CSV_ROOT = Path("/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/embeddings_brepnet_csv_step_1")
# STEP 根目录，包含所有 .stp；名称需与 CSV 中的 source_rel_path 文件名一致
STEP_ROOT = Path("/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/breps/step")
# 需要扫描的子目录（相对 CSV_ROOT），如 training_set / validation_set / test_set
SPLITS = ["training_set", "validation_set", "test_set"]
# 命中后复制到的目标根目录，实际会在其下创建 A/B/C 子目录
TARGET_DIR = Path("./find_parts_by_rules_out")
# 命中零件的复制上限；0 表示不限制，用于全量筛选，>0 可做快速抽样
LIMIT = 0

# A：小倒角/小圆角密集 —— 调高阈值可筛得更“密集”的倒角/圆角
A_MIN_FILLET_CHAMFER_RATIO = 0.15  # Fillet+Chamfer 面占比下限
A_MIN_FILLET_CHAMFER_CNT = 12      # Fillet+Chamfer 面数量下限
A_MIN_EXTRUDE_RATIO = 0.4          # Extrude 占比下限，保证主体仍以挤出为主

# B：复杂孔洞/凹槽 —— CutSide/CutEnd 丰富
B_MIN_CUT_RATIO = 0.18  # CutSide+CutEnd 占比下限
B_MIN_CUT_CNT = 10      # Cut 面数量下限

# C：回转混合 —— 需要足够 Revolve，同时与 Extrude 混合
C_MIN_REVOLVE_RATIO = 0.2  # Revolve 占比下限
C_MAX_REVOLVE_RATIO = 0.8  # Revolve 占比上限，避免几乎全回转体
C_MIN_REVOLVE_CNT = 6      # Revolve 面数量下限
C_MIN_EXTRUDE_RATIO = 0.1  # 需要一定量 Extrude 与之混合

# 将上述全局变量封装为简单命名空间，供内部函数使用
CFG = SimpleNamespace(
    csv_root=CSV_ROOT,
    step_root=STEP_ROOT,
    splits=SPLITS,
    target_dir=TARGET_DIR,
    limit=LIMIT,
    a_min_fillet_chamfer_ratio=A_MIN_FILLET_CHAMFER_RATIO,
    a_min_fillet_chamfer_cnt=A_MIN_FILLET_CHAMFER_CNT,
    a_min_extrude_ratio=A_MIN_EXTRUDE_RATIO,
    b_min_cut_ratio=B_MIN_CUT_RATIO,
    b_min_cut_cnt=B_MIN_CUT_CNT,
    c_min_revolve_ratio=C_MIN_REVOLVE_RATIO,
    c_max_revolve_ratio=C_MAX_REVOLVE_RATIO,
    c_min_revolve_cnt=C_MIN_REVOLVE_CNT,
    c_min_extrude_ratio=C_MIN_EXTRUDE_RATIO,
)
# ===============================================================


def build_step_index(step_root: Path) -> Dict[str, Path]:
    """建立 .stp 文件名到绝对路径的索引，便于快速定位。"""
    mapping: Dict[str, Path] = {}
    with os.scandir(step_root) as it:
        for entry in it:
            if entry.is_file() and entry.name.endswith(".stp"):
                mapping[entry.name] = Path(entry.path)
    return mapping


def read_labels(csv_path: Path) -> Tuple[Counter, str]:
    """
    读取单个 BRepNet CSV，仅取前 3 列：label, source_rel_path, face_index。
    返回标签计数和相对路径字符串。
    """
    df = pd.read_csv(csv_path, header=None, usecols=[0, 1, 2])
    counts = Counter(df[0].astype(int))
    rel_path = df.iloc[0, 1]
    return counts, rel_path


def ratio(counts: Counter, keys: Iterable[int], total: int) -> float:
    """计算指定标签占比。"""
    s = sum(counts.get(k, 0) for k in keys)
    return s / total if total else 0.0


def is_part_a(counts: Counter, total: int, cfg: SimpleNamespace) -> bool:
    fillet_chamfer_ratio = ratio(counts, [4, 5], total)
    fillet_chamfer_cnt = counts.get(4, 0) + counts.get(5, 0)
    extrude_ratio = ratio(counts, [0, 1], total)
    return (
        fillet_chamfer_ratio >= cfg.a_min_fillet_chamfer_ratio
        and fillet_chamfer_cnt >= cfg.a_min_fillet_chamfer_cnt
        and extrude_ratio >= cfg.a_min_extrude_ratio
    )


def is_part_b(counts: Counter, total: int, cfg: SimpleNamespace) -> bool:
    cut_ratio = ratio(counts, [2, 3], total)
    cut_cnt = counts.get(2, 0) + counts.get(3, 0)
    return cut_ratio >= cfg.b_min_cut_ratio and cut_cnt >= cfg.b_min_cut_cnt


def is_part_c(counts: Counter, total: int, cfg: SimpleNamespace) -> bool:
    revolve_ratio = ratio(counts, [6, 7], total)
    revolve_cnt = counts.get(6, 0) + counts.get(7, 0)
    extrude_ratio = ratio(counts, [0, 1], total)
    return (
        revolve_cnt >= cfg.c_min_revolve_cnt
        and revolve_ratio >= cfg.c_min_revolve_ratio
        and revolve_ratio <= cfg.c_max_revolve_ratio
        and extrude_ratio >= cfg.c_min_extrude_ratio
    )


def copy_pair(csv_path: Path, step_path: Path, dst_dir: Path):
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(csv_path, dst_dir / csv_path.name)
    shutil.copy2(step_path, dst_dir / step_path.name)


def iter_csv_files(split_dir: Path):
    """使用 scandir 遍历目录，避免 glob 造成的额外开销。"""
    if not split_dir.exists():
        return
    with os.scandir(split_dir) as it:
        for entry in it:
            if entry.is_file() and entry.name.endswith(".csv"):
                yield Path(entry.path)


def count_csv_files(csv_root: Path, splits: List[str]) -> int:
    """预统计 CSV 数量，供进度条使用。"""
    total = 0
    for split in splits:
        split_dir = csv_root / split
        if not split_dir.exists():
            continue
        with os.scandir(split_dir) as it:
            for entry in it:
                if entry.is_file() and entry.name.endswith(".csv"):
                    total += 1
    return total


def scan(
    csv_root: Path,
    step_root: Path,
    splits: List[str],
    cfg: SimpleNamespace,
) -> Dict[str, List[Tuple[Path, Path]]]:
    step_index = build_step_index(step_root)
    results: Dict[str, List[Tuple[Path, Path]]] = defaultdict(list)
    total_csv = count_csv_files(csv_root, splits)
    pbar = tqdm(total=total_csv, desc="扫描 CSV", unit="file") if tqdm else None

    try:
        for split in splits:
            split_dir = csv_root / split
            if not split_dir.exists():
                continue
            for csv_file in iter_csv_files(split_dir):
                counts, rel_path = read_labels(csv_file)
                total_faces = sum(counts.values())
                stp_name = Path(rel_path).name
                step_path = step_index.get(stp_name)
                if step_path is None:
                    if pbar:
                        pbar.update(1)
                    continue

                if is_part_a(counts, total_faces, cfg):
                    results["A"].append((csv_file, step_path))
                if is_part_b(counts, total_faces, cfg):
                    results["B"].append((csv_file, step_path))
                if is_part_c(counts, total_faces, cfg):
                    results["C"].append((csv_file, step_path))

                if pbar:
                    pbar.update(1)
                if cfg.limit and sum(len(v) for v in results.values()) >= cfg.limit:
                    return results
    finally:
        if pbar:
            pbar.close()
    return results


def main():
    cfg = CFG
    splits = list(cfg.splits)

    results = scan(cfg.csv_root, cfg.step_root, splits, cfg)
    copied = 0

    for cls_name, pairs in results.items():
        out_dir = cfg.target_dir / cls_name
        for csv_file, step_file in pairs:
            copy_pair(csv_file, step_file, out_dir)
            copied += 1
            if cfg.limit and copied >= cfg.limit:
                break
        if cfg.limit and copied >= cfg.limit:
            break

    print("筛选完成：A={} B={} C={}".format(len(results["A"]), len(results["B"]), len(results["C"])))
    print("输出目录：{}".format(cfg.target_dir))


if __name__ == "__main__":
    main()
