#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
python collect_and_render.py \
  --input-csv "/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict/tabicl-sample-219db2c0855f36f9818b.csv" \
  --csv-root "/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/embeddings_brepnet_csv_step_1" \
  --step-root "/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/breps/step" \
  --target-dir "/workspace/Gjj Local/data/1" \
  --render-script "/workspace/Gjj Doc/Code/BRepPFNs/BRepViewer/render_step_multi_views.py" \
  --render-out-dir "./multi_views" \
  --backend pyrender

帮我使用python3.8实现一个功能，输入是附件这样格式的csv文件全民（含目录）。
提取 col_1 的值 【breps/step/131466_90a4c082_1.stp】，处理得到【131466_90a4c082_1】这部分step文件名。
在指定目录中递归查找名字是【131466_90a4c082_1.csv】的文件，并复制到指定目标目录。
再在指定目录中递归查找名字是【131466_90a4c082_1.stp】的文件，也复制到上面指定的目标目录。
最后再通过命令行的方式，调用另一个 python 代码，代码如下：
python render_step_multi_views.py \
  --step "/workspace/Gjj Local/data/1/131466_90a4c082_1.stp" \
  --csv "/workspace/Gjj Local/data/1/131466_90a4c082_1.csv" \
  --out-dir ./multi_views \
  --backend pyrender
  
'''
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import csv
import shutil
import argparse
import subprocess
from collections import defaultdict

def read_basenames_from_csv(input_csv_path, col_name="col_1"):
    """
    读取输入CSV的col_1列，提取step基准名(去目录+去扩展名)。
    比如: breps/step/131466_90a4c082_1.stp -> 131466_90a4c082_1
    返回去重后的 basename 列表。
    """
    basenames = []
    with open(input_csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if col_name not in reader.fieldnames:
            raise ValueError(
                "CSV中未找到列名 '{}'. 实际列名: {}".format(col_name, reader.fieldnames)
            )
        for row in reader:
            v = row.get(col_name, "")
            if not v:
                continue
            v = v.replace("\\", "/")  # 兼容Windows路径
            step_file = os.path.basename(v)          # 131466_90a4c082_1.stp
            base, _ext = os.path.splitext(step_file) # 131466_90a4c082_1
            if base:
                basenames.append(base)

    # 去重但保持顺序
    seen = set()
    uniq = []
    for b in basenames:
        if b not in seen:
            uniq.append(b)
            seen.add(b)
    return uniq


def index_files_by_name(search_root):
    """
    递归扫描 search_root，下建立:
      文件名 -> [full_path1, full_path2, ...]
    以便快速按文件名查找。
    """
    mapping = defaultdict(list)
    for root, _dirs, files in os.walk(search_root):
        for fn in files:
            mapping[fn].append(os.path.join(root, fn))
    return mapping


def copy_first_match(file_map, filename, target_dir, overwrite=False, dry_run=False):
    """
    从 file_map 中找 filename 的所有匹配路径.
    如果有多个匹配，默认只复制第一个并给出提示。
    返回复制后的目标路径(或None)。
    """
    matches = file_map.get(filename, [])
    if not matches:
        print("[WARN] 未找到文件: {}".format(filename))
        return None

    if len(matches) > 1:
        print("[WARN] 找到多个匹配文件 {}, 仅复制第一个: {}".format(filename, matches[0]))

    src_path = matches[0]
    dst_path = os.path.join(target_dir, filename)

    if os.path.exists(dst_path) and not overwrite:
        print("[INFO] 目标已存在且不覆盖: {}".format(dst_path))
        return dst_path

    if dry_run:
        print("[DRY-RUN] copy {} -> {}".format(src_path, dst_path))
        return dst_path

    os.makedirs(target_dir, exist_ok=True)
    shutil.copy2(src_path, dst_path)
    print("[OK] copy {} -> {}".format(src_path, dst_path))
    return dst_path


def run_render(render_py, step_path, csv_path, out_dir, backend="pyrender", dry_run=False):
    """
    调用 render_step_multi_views.py
    """
    cmd = [
        "python", render_py,
        "--step", step_path,
        "--csv", csv_path,
        "--out-dir", out_dir,
        "--backend", backend
    ]
    if dry_run:
        print("[DRY-RUN] run:", " ".join(cmd))
        return True

    print("[RUN] " + " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
        return True
    except subprocess.CalledProcessError as e:
        print("[ERROR] 渲染失败: {}".format(e))
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Collect stp/csv files by col_1 in input CSV and render views."
    )
    parser.add_argument("--input-csv", required=True, help="输入CSV文件完整路径")
    parser.add_argument("--csv-root", required=True, help="递归查找 *.csv 的根目录")
    parser.add_argument("--step-root", required=True, help="递归查找 *.stp 的根目录")
    parser.add_argument("--target-dir", required=True, help="复制文件到该目录")
    parser.add_argument("--render-script", required=True, help="render_step_multi_views.py 的路径")
    parser.add_argument("--render-out-dir", required=True, help="渲染输出目录，例如 ./multi_views")
    parser.add_argument("--backend", default="pyrender", help="渲染后端，默认 pyrender")
    parser.add_argument("--overwrite", action="store_true", help="覆盖目标目录已存在文件")
    parser.add_argument("--dry-run", action="store_true", help="只打印动作不真正执行")
    args = parser.parse_args()

    input_csv = os.path.abspath(args.input_csv)
    csv_root = os.path.abspath(args.csv_root)
    step_root = os.path.abspath(args.step_root)
    target_dir = os.path.abspath(args.target_dir)
    render_script = os.path.abspath(args.render_script)
    render_out_dir = os.path.abspath(args.render_out_dir)

    # 1. 提取 basenames
    basenames = read_basenames_from_csv(input_csv, col_name="col_1")
    print("[INFO] basenames count:", len(basenames))

    if not basenames:
        print("[WARN] 未从CSV中提取到任何 basename，退出。")
        return

    # 2. 分别建立 CSV / STP 索引
    print("[INFO] indexing CSV files under:", csv_root)
    csv_file_map = index_files_by_name(csv_root)
    print("[INFO] indexed CSV filenames:", len(csv_file_map))

    print("[INFO] indexing STEP files under:", step_root)
    step_file_map = index_files_by_name(step_root)
    print("[INFO] indexed STEP filenames:", len(step_file_map))

    # 3. 逐个 basename 复制并渲染
    os.makedirs(target_dir, exist_ok=True)
    os.makedirs(render_out_dir, exist_ok=True)

    for base in basenames:
        csv_name = base + ".csv"
        stp_name = base + ".stp"

        csv_dst = copy_first_match(
            csv_file_map, csv_name, target_dir,
            overwrite=args.overwrite, dry_run=args.dry_run
        )
        stp_dst = copy_first_match(
            step_file_map, stp_name, target_dir,
            overwrite=args.overwrite, dry_run=args.dry_run
        )

        if not csv_dst or not stp_dst:
            print("[WARN] 缺少配对文件，跳过渲染: {}".format(base))
            continue

        run_render(
            render_script,
            step_path=stp_dst,
            csv_path=csv_dst,
            out_dir=render_out_dir,
            backend=args.backend,
            dry_run=args.dry_run
        )


if __name__ == "__main__":
    main()
