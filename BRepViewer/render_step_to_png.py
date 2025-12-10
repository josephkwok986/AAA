"""
离线渲染 STEP + per-face 分割到 PNG。
核心流程沿用 notebooks/display_step.ipynb：
1) 读取 STEP 与 CSV/.seg
2) 生成每个面的标签、颜色
3) 三角化并渲染

支持两种后端：
- pyrender（默认，如可用）：有深度测试，面边界会被遮挡剪裁，更接近浏览器效果
- matplotlib：纯 matplotlib 渲染，无真实遮挡剪裁

示例：
python render_step_to_png.py \
  --step "/workspace/Gjj Local/data/1/95528_33aa06e6_2.stp" \
  --csv "/workspace/Gjj Local/data/1/95528_33aa06e6_2.csv" \
  --out ./out.png \
  --quality 0.03 \
  --edge-deflection 0.01 \
  --elev 65 --azim 150 \
  --backend pyrender
"""

import os
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

from pathlib import Path
from typing import Optional, Tuple
import argparse
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# 可选高质量后端
try:
    import pyrender
    import trimesh

    _HAS_PYRENDER = True
except Exception:
    _HAS_PYRENDER = False

from OCC.Core.Tesselator import ShapeTesselator
from OCC.Extend.TopologyUtils import TopologyExplorer, discretize_edge

from pipeline.entity_mapper import EntityMapper
from occwl.io import load_step

'''
DEFAULT_COLORS = {
    0: (235, 85, 79),   # ExtrudeSide
    1: (220, 198, 73),  # ExtrudeEnd
    2: (113, 227, 76),  # CutSide
    3: (0, 226, 124),   # CutEnd
    4: (23, 213, 221),  # Fillet
    5: (92, 99, 222),   # Chamfer
    6: (176, 57, 223),  # RevolveSide
    7: (238, 61, 178),  # RevolveEnd
}
'''
DEFAULT_COLORS = {
    0: (40,  90, 160),   # ExtrudeSide   深蓝
    1: (110, 160, 220),  # ExtrudeEnd    浅蓝

    2: (180,  90,  10),  # CutSide       深橙
    3: (230, 160,  70),  # CutEnd        浅橙/黄橙

    4: (0,  150, 115),   # Fillet        蓝绿色（平滑过渡，柔和一点）
    5: (130, 130, 130),  # Chamfer       中性灰（几何上棱角分明，颜色上保持克制）

    6: (120,  70, 145),  # RevolveSide   深紫
    7: (190, 130, 190),  # RevolveEnd    浅紫
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="离线渲染 STEP + 分割为 PNG")
    parser.add_argument("--step", required=True, type=Path, help="STEP/STP 文件路径")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--csv", type=Path, help="CSV 路径（列: label, ?, face_id）")
    group.add_argument("--seg", type=Path, help="直接提供 .seg 文件")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("rendered.png"),
        help="输出 PNG 路径（默认 rendered.png）",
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
        help="matplotlib 下是否绘制三角边框（默认不画，避免密集网格线）",
    )
    parser.add_argument(
        "--elev",
        type=float,
        default=20.0,
        help="相机仰角，默认 20 度",
    )
    parser.add_argument(
        "--azim",
        type=float,
        default=35.0,
        help="相机方位角，默认 35 度",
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


def load_seg_from_csv(csv_path: Path) -> np.ndarray:
    df = pd.read_csv(csv_path, header=None)
    face_ids = df.iloc[:, 2].astype(int).to_numpy()
    face_labels = df.iloc[:, 0].astype(int).to_numpy()

    order = np.argsort(face_ids)
    face_ids = face_ids[order]
    face_labels = face_labels[order]

    num_faces = int(face_ids.max()) + 1
    labels_per_face = -np.ones(num_faces, dtype=int)
    labels_per_face[face_ids] = face_labels
    return labels_per_face


def load_labels(seg_path: Optional[Path], csv_path: Optional[Path]) -> np.ndarray:
    if seg_path is not None:
        return np.loadtxt(seg_path, dtype=int)
    return load_seg_from_csv(csv_path)


def tessellate_face(face, quality: float) -> np.ndarray:
    tess = ShapeTesselator(face.topods_shape())
    tess.Compute(compute_edges=False, mesh_quality=quality, parallel=True)
    verts = np.asarray(tess.GetVerticesPositionAsTuple(), dtype=float).reshape(-1, 3)
    if verts.size == 0:
        return np.empty((0, 3, 3))
    return verts.reshape(-1, 3, 3)


def to_rgb01(color_rgb255):
    return tuple(c / 255.0 for c in color_rgb255)


def build_color_map(unique_labels: np.ndarray):
    rng = np.random.RandomState(0)
    color_map = {}
    for sid in unique_labels:
        if sid in DEFAULT_COLORS:
            color_map[int(sid)] = to_rgb01(DEFAULT_COLORS[int(sid)])
        else:
            c = rng.rand(3)
            color_map[int(sid)] = (float(c[0]), float(c[1]), float(c[2]))
    return color_map


def render_faces_matplotlib(
    solid,
    labels_per_face: np.ndarray,
    quality: float,
    out_path: Path,
    show_edges: bool,
    elev: float,
    azim: float,
    edge_deflection: float,
):
    mapper = EntityMapper(solid.topods_shape())
    faces = list(solid.faces())

    unique_labels = np.unique(labels_per_face[labels_per_face >= 0])
    color_map = build_color_map(unique_labels)

    fig = plt.figure(figsize=(10, 8), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_axis_off()
    ax.set_facecolor("white")
    xs, ys, zs = [], [], []

    edge_segments = {}

    for face in faces:
        face_idx = mapper.face_index(face.topods_shape())
        if face_idx >= len(labels_per_face):
            continue
        label = labels_per_face[face_idx]
        if label < 0:
            continue
        tris = tessellate_face(face, quality)
        if tris.size == 0:
            continue
        color = color_map.get(int(label), (0.8, 0.8, 0.8))
        coll = Poly3DCollection(
            tris,
            facecolors=[color],
            linewidths=0.1 if show_edges else 0.0,
            edgecolors="k" if show_edges else "none",
            alpha=1.0,
        )
        ax.add_collection3d(coll)
        pts = tris.reshape(-1, 3)
        xs.append(pts[:, 0])
        ys.append(pts[:, 1])
        zs.append(pts[:, 2])

        top_face = TopologyExplorer(face.topods_shape())
        for edge in top_face.edges():
            h = edge.HashCode(2147483647)
            if h in edge_segments:
                continue
            coords = np.asarray(discretize_edge(edge, edge_deflection))
            if coords.size == 0:
                continue
            edge_segments[h] = coords

    for coords in edge_segments.values():
        ax.plot(
            coords[:, 0],
            coords[:, 1],
            coords[:, 2],
            color="k",
            linewidth=1.0,
            alpha=0.9,
            zorder=10,
        )

    if xs:
        xs = np.concatenate(xs)
        ys = np.concatenate(ys)
        zs = np.concatenate(zs)
        max_range = (np.max([xs.ptp(), ys.ptp(), zs.ptp()]) or 1.0) * 0.6
        mid_x, mid_y, mid_z = np.mean(xs), np.mean(ys), np.mean(zs)
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
        ax.view_init(elev=elev, azim=azim)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, transparent=True, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存渲染结果: {out_path} (matplotlib 后端)")


# =============== pyrender 后端 ===============

def build_face_mesh(solid, labels_per_face: np.ndarray, quality: float):
    mapper = EntityMapper(solid.topods_shape())
    faces = list(solid.faces())
    vertices = []
    tri_indices = []
    colors = []
    for face in faces:
        face_idx = mapper.face_index(face.topods_shape())
        if face_idx >= len(labels_per_face):
            continue
        label = labels_per_face[face_idx]
        if label < 0:
            continue
        tris = tessellate_face(face, quality)
        if tris.size == 0:
            continue
        offset = len(vertices)
        vertices.extend(tris.reshape(-1, 3))
        tri_indices.extend(
            (np.arange(len(tris) * 3).reshape(-1, 3) + offset).tolist()
        )
        c = np.array(build_color_map(np.array([label]))[int(label)]) * 255.0
        rgba = np.concatenate([c, [255.0]])
        colors.extend([rgba] * len(tris))

    if len(vertices) == 0:
        raise RuntimeError("未能生成任何三角面，可能 STEP/seg 不匹配")

    mesh = trimesh.Trimesh(
        vertices=np.asarray(vertices),
        faces=np.asarray(tri_indices),
        face_colors=np.asarray(colors, dtype=np.uint8),
        process=False,
    )
    return mesh


def build_edge_mesh(solid, edge_deflection: float, radius: float):
    top = TopologyExplorer(solid.topods_shape())
    segments = []
    for edge in top.edges():
        coords = np.asarray(discretize_edge(edge, edge_deflection))
        if coords.shape[0] < 2:
            continue
        for i in range(len(coords) - 1):
            p0, p1 = coords[i], coords[i + 1]
            if np.allclose(p0, p1):
                continue
            segments.append((p0, p1))

    if not segments:
        return None

    cylinders = []
    base_dir = np.array([0.0, 0.0, 1.0])
    for p0, p1 in segments:
        vec = p1 - p0
        length = np.linalg.norm(vec)
        if length < 1e-9:
            continue
        mid = (p0 + p1) / 2.0
        cyl = trimesh.creation.cylinder(radius=radius, height=length, sections=12)
        target_dir = vec / length
        rot = trimesh.geometry.align_vectors(base_dir, target_dir)
        cyl.apply_transform(rot)
        cyl.apply_translation(mid)
        cylinders.append(cyl)

    if not cylinders:
        return None

    edge_mesh = trimesh.util.concatenate(cylinders)
    edge_mesh.visual.face_colors = np.array([0, 0, 0, 255], dtype=np.uint8)
    return edge_mesh


def compute_camera_pose(center: np.ndarray, radius: float, elev: float, azim: float):
    elev_r = np.radians(elev)
    azim_r = np.radians(azim)
    direction = np.array(
        [
            np.cos(azim_r) * np.cos(elev_r),
            np.sin(azim_r) * np.cos(elev_r),
            np.sin(elev_r),
        ]
    )
    position = center + radius * direction
    forward = center - position
    forward /= np.linalg.norm(forward)
    up_guess = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(forward, up_guess)) > 0.99:
        up_guess = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up_guess)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    pose = np.eye(4)
    pose[:3, 0] = right
    pose[:3, 1] = up
    pose[:3, 2] = -forward
    pose[:3, 3] = position
    return pose


def render_faces_pyrender(
    solid,
    labels_per_face: np.ndarray,
    quality: float,
    out_path: Path,
    elev: float,
    azim: float,
    edge_deflection: float,
):
    if not _HAS_PYRENDER:
        raise RuntimeError("pyrender 不可用，请改用 --backend matplotlib")

    face_mesh = build_face_mesh(solid, labels_per_face, quality)
    bbox = face_mesh.bounds
    extent = bbox[1] - bbox[0]
    max_range = float(np.max(extent))
    center = face_mesh.centroid

    scene = pyrender.Scene(
        bg_color=np.array([1.0, 1.0, 1.0, 0.0]),
        ambient_light=np.array([0.2, 0.2, 0.2, 1.0]),
    )
    scene.add(pyrender.Mesh.from_trimesh(face_mesh, smooth=False))

    edge_radius = max_range * 0.003
    edge_mesh = build_edge_mesh(solid, edge_deflection, edge_radius)
    if edge_mesh:
        scene.add(pyrender.Mesh.from_trimesh(edge_mesh, smooth=False))

    camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.0)
    cam_radius = max_range * 2.0
    cam_pose = compute_camera_pose(center, cam_radius, elev, azim)
    scene.add(camera, pose=cam_pose)

    light = pyrender.DirectionalLight(color=np.ones(3), intensity=3.0)
    scene.add(light, pose=cam_pose)

    renderer = pyrender.OffscreenRenderer(viewport_width=1600, viewport_height=1200)
    color, _ = renderer.render(scene)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    import imageio

    imageio.imwrite(str(out_path), color)
    renderer.delete()
    print(f"已保存渲染结果: {out_path} (pyrender 后端)")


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
    unique_labels = np.unique(labels_per_face[labels_per_face >= 0])
    print(f"共 {len(labels_per_face)} 个面，出现 {len(unique_labels)} 种标签: {unique_labels.tolist()}")

    solids = load_step(step_path)
    assert len(solids) == 1, "只支持单 solid"
    solid = solids[0]

    backend = args.backend
    if backend == "pyrender" and not _HAS_PYRENDER:
        print("pyrender 不可用，自动回退 matplotlib")
        backend = "matplotlib"

    if backend == "pyrender":
        try:
            render_faces_pyrender(
                solid,
                labels_per_face,
                args.quality,
                args.out.expanduser().resolve(),
                args.elev,
                args.azim,
                args.edge_deflection,
            )
            return
        except Exception as e:
            print(f"pyrender 渲染失败，自动回退 matplotlib，原因: {e}")

    else:
        render_faces_matplotlib(
            solid,
            labels_per_face,
            args.quality,
            args.out.expanduser().resolve(),
            args.show_edges,
            args.elev,
            args.azim,
            args.edge_deflection,
        )
        return

    # 回退
    render_faces_matplotlib(
        solid,
        labels_per_face,
        args.quality,
        args.out.expanduser().resolve(),
        args.show_edges,
        args.elev,
        args.azim,
        args.edge_deflection,
    )


if __name__ == "__main__":
    main()
