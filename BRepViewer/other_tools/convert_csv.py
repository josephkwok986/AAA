#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

python other_tools/convert_csv.py '/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/embeddings_brepnet_csv_step_1/test_set' '/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted'

将“附件1格式”的 CSV 批量转换为“附件2格式”的 CSV。

附件1列定义（无表头，直接数据）：
    第0列: 真实面类别
    第1列: 所属 stp 文件路径
    第2列: 面序号
    第3列: (由第1列解析得到的标识，程序只做透传)
    第4列: (由第1列解析得到的标识，程序只做透传)
    第5列及以后: 嵌入向量（本转换中不再使用）

附件2列定义（有表头）：
    prediction   : 直接使用附件1的第0列
    probabilities: 按 prediction 列取值（这里实现为 {prediction: 1.0} 的 JSON 字符串）
    col_0        : 附件1第0列
    col_1        : 附件1第1列
    col_2        : 附件1第2列
    col_3        : 附件1第3列
    col_4        : 附件1第4列
"""

import os
import csv
import json
from pathlib import Path
from typing import Union


def convert_one_file(in_path: Union[str, Path], out_path: Union[str, Path]) -> None:
    """
    将单个附件1格式的 CSV 转换为附件2格式的 CSV。

    :param in_path:  输入 CSV 路径（附件1格式，无表头）
    :param out_path: 输出 CSV 路径（附件2格式，有表头）
    """
    in_path = Path(in_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with in_path.open("r", newline="", encoding="utf-8") as fin, \
         out_path.open("w", newline="", encoding="utf-8") as fout:

        reader = csv.reader(fin)
        writer = csv.writer(fout)

        # 写附件2的表头
        writer.writerow(["prediction",
                         "probabilities",
                         "col_0",
                         "col_1",
                         "col_2",
                         "col_3",
                         "col_4"])

        for row in reader:
            # 跳过空行
            if not row:
                continue
            # 至少需要前 5 列
            if len(row) < 5:
                continue

            # 附件1的列
            label = row[0]   # 第0列: 真实面类别
            stp = row[1]     # 第1列: stp 文件路径
            face_idx = row[2]  # 第2列: 面序号
            col3 = row[3]    # 第3列
            col4 = row[4]    # 第4列

            # prediction 列 = 附件1第0列
            prediction = label

            # probabilities 列：按 prediction 列取值
            # 当前实现：概率为一个 JSON 字符串，仅给预测类概率 1.0
            # 例如 prediction == "3" -> {"3": 1.0}
            try:
                key = str(int(prediction))
            except ValueError:
                # 如果 prediction 不是纯数字，按原样做 key
                key = str(prediction)

            prob_json = json.dumps({key: 1.0})

            # col_0 ~ col_4 的映射
            out_row = [
                prediction,   # prediction
                prob_json,    # probabilities
                label,        # col_0 = 附件1第0列
                stp,          # col_1 = 附件1第1列
                face_idx,     # col_2 = 附件1第2列
                col3,         # col_3 = 附件1第3列
                col4          # col_4 = 附件1第4列
            ]

            writer.writerow(out_row)

def batch_convert(input_dir: Union[str, Path],
                  output_dir: Union[str, Path],
                  suffix: str = ".csv") -> None:
    """
    更快的批量转换：
    - 使用 os.scandir
    - 不排序，保持文件系统原始顺序
    - 用后缀过滤文件
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with os.scandir(input_dir) as it:
        for entry in it:
            # 只处理普通文件
            if not entry.is_file():
                continue
            # 只处理指定后缀
            if not entry.name.endswith(suffix):
                continue

            in_file = Path(entry.path)
            out_file = output_dir / entry.name
            convert_one_file(in_file, out_file)
            # 如果文件很多，建议注释掉这行，避免 I/O 成为瓶颈
            # print(f"Converted: {in_file} -> {out_file}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="将附件1格式的 CSV 批量转换为附件2格式的 CSV"
    )
    parser.add_argument("input_dir", help="输入目录（包含附件1格式的 CSV）")
    parser.add_argument("output_dir", help="输出目录（保存附件2格式的 CSV）")
    parser.add_argument(
        "--suffix",
        default=".csv",
        help="要处理的文件后缀（默认：.csv）"
    )

    args = parser.parse_args()
    batch_convert(args.input_dir, args.output_dir, args.suffix)