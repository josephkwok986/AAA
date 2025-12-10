"""
批量多视角渲染，同一零件输出 26 张 PNG：
- 上方九宫格 9 张
- 下方九宫格 9 张
- 水平环绕 8 张

依赖 render_step_to_png.py 中的渲染实现。

示例：
python render_step_multi_views.py \
  --step "/workspace/Gjj Local/data/1/107668_cf76b132_2.stp" \
  --csv "/workspace/Gjj Local/data/1/107668_cf76b132_2.csv" \
  --out-dir ./multi_views \
  --backend pyrender
"""

from pathlib import Path
from typing import Dict, List
import argparse

from render_step_to_png import (  # 复用已有实现
    _HAS_PYRENDER,
    load_labels,
    load_step,
    render_faces_matplotlib,
    render_faces_pyrender,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="批量渲染 STEP 为多角度 PNG")
    parser.add_argument("--step", required=True, type=Path, help="STEP/STP 文件路径")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--csv", type=Path, help="CSV 路径（列: label, ?, face_id）")
    group.add_argument("--seg", type=Path, help="直接提供 .seg 文件")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("multi_views"),
        help="输出目录（默认 multi_views）",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="view",
        help="输出文件名前缀（默认 view）",
    )
    parser.add_argument(
        "--quality",
        type=float,
        default=0.03,
        help="三角化质量，越小越细致（默认 1.0）",
    )
    parser.add_argument(
        "--show-edges",
        action="store_true",
        help="matplotlib 下是否绘制三角边框（默认不画）",
    )
    parser.add_argument(
        "--edge-deflection",
        type=float,
        default=0.01,
        help="边界离散化 deflection（越小越精细，默认 0.05）",
    )
    parser.add_argument(
        "--backend",
        choices=["pyrender", "matplotlib"],
        default="pyrender" if _HAS_PYRENDER else "matplotlib",
        help="渲染后端（默认 pyrender，若不可用则回退 matplotlib）",
    )
    return parser.parse_args()


def build_views() -> List[Dict[str, float]]:
    # 上方九宫格：高仰角，3x3 组合
    top_elevs = [90.0, 75.0, 60.0]
    top_azims = [-120.0, 0.0, 120.0]
    top_views = [
        {"name": f"top_r{r}_c{c}", "elev": elev, "azim": azim}
        for r, elev in enumerate(top_elevs, start=1)
        for c, azim in enumerate(top_azims, start=1)
    ]

    # 下方九宫格：向下观察
    bottom_elevs = [-90.0, -75.0, -60.0]
    bottom_azims = [-120.0, 0.0, 120.0]
    bottom_views = [
        {"name": f"bottom_r{r}_c{c}", "elev": elev, "azim": azim}
        for r, elev in enumerate(bottom_elevs, start=1)
        for c, azim in enumerate(bottom_azims, start=1)
    ]

    # 水平环绕 8 个等分角度
    ring_azims = [0, 45, 90, 135, 180, 225, 270, 315]
    ring_views = [
        {"name": f"ring_{i:02d}", "elev": 20.0, "azim": float(a)}
        for i, a in enumerate(ring_azims, start=1)
    ]

    return top_views + bottom_views + ring_views


def render_view(
    solid,
    labels_per_face,
    backend: str,
    quality: float,
    out_path: Path,
    elev: float,
    azim: float,
    show_edges: bool,
    edge_deflection: float,
):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if backend == "pyrender":
        render_faces_pyrender(
            solid,
            labels_per_face,
            quality,
            out_path,
            elev,
            azim,
            edge_deflection,
        )
    else:
        render_faces_matplotlib(
            solid,
            labels_per_face,
            quality,
            out_path,
            show_edges,
            elev,
            azim,
            edge_deflection,
        )

def main():
    args = parse_args()
    step_path = args.step.expanduser().resolve()
    assert step_path.exists(), f"STEP 文件不存在: {step_path}"

    seg_path = args.seg.expanduser().resolve() if args.seg else None
    csv_path = args.csv.expanduser().resolve() if args.csv else None
    if seg_path:
        assert seg_path.exists(), f".seg 文件不存在: {seg_path}"
    if csv_path:
        assert csv_path.exists(), f"CSV 文件不存在: {csv_path}"

    labels_per_face = load_labels(seg_path, csv_path)
    solids = load_step(step_path)
    assert len(solids) == 1, "只支持单 solid"
    solid = solids[0]

    backend = args.backend
    if backend == "pyrender" and not _HAS_PYRENDER:
        print("pyrender 不可用，自动回退 matplotlib")
        backend = "matplotlib"

    views = build_views()

    # 基础 out-dir（例如 ./multi_views）
    base_out_dir = args.out_dir.expanduser().resolve()
    # 取 STEP 文件名（不含扩展名），例如 107668_cf76b132_2
    step_stem = step_path.stem
    # 目标输出目录：multi_views_107668_cf76b132_2
    out_dir = base_out_dir.parent / f"{base_out_dir.name}_{step_stem}"
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, view in enumerate(views, start=1):
        filename = (
            f"{args.prefix}_{idx:02d}_{view['name']}"
            f"_e{int(view['elev'])}_a{int(view['azim'])}.png"
        )
        out_path = out_dir / filename
        render_view(
            solid,
            labels_per_face,
            backend,
            args.quality,
            out_path,
            view["elev"],
            view["azim"],
            args.show_edges,
            args.edge_deflection,
        )

    print(f"全部视角渲染完成，输出目录: {out_dir}")


if __name__ == "__main__":
    main()
