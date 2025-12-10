#!/usr/bin/env python3
# -*- coding: utf-8 -*-

'''
python other_tools/scan_csv_fast.py
扫描指定目录下所有 csv 指定列匹配指定值，输出所有符合的 csv
'''
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

'''
python other_tools/scan_csv_fast.py
扫描指定目录下所有 csv 指定列匹配指定值，输出所有符合的 csv
'''

import csv
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Optional


# ========= 配置区 =========
# 要扫描的根目录
#ROOT_DIR = Path(r"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict")
ROOT_DIR = Path(r"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted")
#ROOT_DIR = Path(r"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/embeddings_brepnet_csv_step_1/test_set")

# 情况 1：有表头时，优先用列名匹配（如 "col_0"）
TARGET_COLUMN_NAME = "col_0"

# 情况 2：如果文件没有表头（或者表头中找不到 TARGET_COLUMN_NAME），
#         则使用这个列索引（0-based）作为待匹配列
FALLBACK_COLUMN_INDEX = 0   # 例如 0 表示第一列

# 要匹配的值（会用字符串比较）
TARGET_VALUE = "7"

# 文件名匹配模式（这里只筛选 .csv）
FILE_SUFFIX = ".csv"

# 进程数量（默认使用 CPU 核心数）
MAX_WORKERS = os.cpu_count() or 4
# ========================


def file_has_match(
    file_path: Path,
    column_name: Optional[str],
    target_value: str,
    fallback_col_idx: Optional[int] = None,
) -> bool:
    """
    判断单个 CSV 文件中，是否存在某列 == 指定值 的行。
    逻辑：
      1. 尝试把第一行当作表头，如果能找到 column_name，就用列名索引；
      2. 否则视为“无表头”，用 fallback_col_idx 作为列索引（0-base），并且第一行也当作数据检查；
      3. 找到第一条匹配就立刻返回 True。
    """
    try:
        with file_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)

            # 读取第一行
            first_row = next(reader, None)
            if first_row is None:
                return False

            col_idx = None

            # 情况 1：有表头且包含指定列名
            if column_name is not None and column_name in first_row:
                col_idx = first_row.index(column_name)
                # first_row 作为表头，不参与数据匹配
                # 后续直接从 reader 里读数据行

            else:
                # 情况 2：没有表头，或表头里没有该列名 -> 使用 fallback 列索引
                if fallback_col_idx is None:
                    # 没有后备列索引，直接当作不匹配
                    return False
                col_idx = fallback_col_idx

                # 先把 first_row 当作数据行检查一次
                if col_idx < len(first_row) and first_row[col_idx] == target_value:
                    return True
                # 然后继续往下读

            # 逐行检查剩余行
            for row in reader:
                if col_idx < len(row) and row[col_idx] == target_value:
                    return True

    except Exception:
        # 出现编码/格式等异常时，按不匹配处理（需要可在此打印日志）
        return False

    return False


def iter_csv_files(root_dir: Path, suffix: str = ".csv"):
    """递归遍历目录，返回所有指定后缀的文件路径。"""
    return (p for p in root_dir.rglob(f"*{suffix}") if p.is_file())


def main():
    root = ROOT_DIR
    if not root.exists():
        raise SystemExit(f"目录不存在: {root}")

    print(f"扫描目录: {root}")
    print(
        f"条件: 列名={TARGET_COLUMN_NAME!r}，"
        f"无表头时使用列索引={FALLBACK_COLUMN_INDEX} (0-based)，"
        f"匹配值={TARGET_VALUE!r}"
    )
    print("开始并行扫描...\n")

    csv_files = list(iter_csv_files(root, FILE_SUFFIX))
    if not csv_files:
        print("未找到任何 CSV 文件。")
        return

    matched_files = []

    # 使用多进程并行扫描
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_file = {
            executor.submit(
                file_has_match,
                file_path,
                TARGET_COLUMN_NAME,
                TARGET_VALUE,
                FALLBACK_COLUMN_INDEX,
            ): file_path
            for file_path in csv_files
        }

        for future in as_completed(future_to_file):
            file_path = future_to_file[future]
            try:
                has_match = future.result()
            except Exception:
                # 调试时可以打印异常
                # print(f"{file_path} 处理出错: {exc}")
                continue

            if has_match:
                matched_files.append(file_path)
                print(f"[匹配] {file_path}")

    print("\n==== 扫描完成 ====")
    print(f"总文件数: {len(csv_files)}")
    print(f"满足条件的文件数: {len(matched_files)}")

    if matched_files:
        print("\n满足条件的文件列表：")
        for p in matched_files:
            print(p)


if __name__ == "__main__":
    main()
