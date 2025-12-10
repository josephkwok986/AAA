#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
# 扫描当前目录，col_0 唯一值数量 > 100 的 csv
python find_csv.py . -c col_0 -t 100

# 递归扫描 /data，col_1 唯一值数量 > 50，只输出文件名
python other_tools/find_csv.py '/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict' -c col_0 -t 4 -r -b

'''

import os
import glob
import csv
import argparse


def detect_dialect(file_path, sample_size=65536):
    """
    尝试自动探测分隔符等 CSV 方言；失败则退回逗号分隔。
    """
    try:
        with open(file_path, "r", encoding="utf-8-sig", errors="replace") as f:
            sample = f.read(sample_size)
        sniffer = csv.Sniffer()
        return sniffer.sniff(sample, delimiters=[",", "\t", ";", "|"])
    except Exception:
        return csv.excel  # 默认逗号


def exceeds_unique_threshold(file_path, col_name, threshold):
    """
    判断单个 CSV 文件中 col_name 列的唯一值数量是否 > threshold。
    超过则立刻返回 True（提前停止）。
    """
    dialect = detect_dialect(file_path)

    uniques = set()
    try:
        with open(file_path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
            reader = csv.reader(f, dialect)
            try:
                header = next(reader)
            except StopIteration:
                return False  # 空文件

            if col_name not in header:
                return False  # 没有该列

            idx = header.index(col_name)

            for row in reader:
                if idx >= len(row):
                    continue
                val = row[idx].strip()
                if not val or val.lower() == "nan":
                    continue

                uniques.add(val)
                if len(uniques) > threshold:
                    return True
    except Exception:
        # 读文件/解析异常时直接跳过该文件
        return False

    return False


def scan_directory(dir_path, col_name, threshold, recursive=False, basename_only=False):
    pattern = "**/*.csv" if recursive else "*.csv"
    search_path = os.path.join(dir_path, pattern)

    for fp in glob.iglob(search_path, recursive=recursive):
        if exceeds_unique_threshold(fp, col_name, threshold):
            print(os.path.basename(fp) if basename_only else fp)


def main():
    parser = argparse.ArgumentParser(
        description="在目录中查找指定列唯一值数量超过阈值的 CSV 文件"
    )
    parser.add_argument("directory", help="CSV 文件所在目录")
    parser.add_argument("-c", "--column", default="col_0", help="要检查的列名，默认 col_0")
    parser.add_argument("-t", "--threshold", type=int, required=True, help="唯一值数量阈值")
    parser.add_argument("-r", "--recursive", action="store_true", help="递归扫描子目录")
    parser.add_argument(
        "-b", "--basename-only", action="store_true",
        help="只输出文件名，不带路径"
    )
    args = parser.parse_args()

    scan_directory(
        args.directory,
        args.column,
        args.threshold,
        recursive=args.recursive,
        basename_only=args.basename_only
    )


if __name__ == "__main__":
    main()
