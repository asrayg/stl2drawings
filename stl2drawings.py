"""STL -> patent-style HLR wireframe drawings, one image per view.

Renders 14 standard patent angles by default:
  - 6 orthographic: front, back, left, right, top, bottom
  - 8 octant isometrics: every front/back x left/right x top/bottom corner

Visible edges are drawn solid black; hidden edges dashed grey.

Usage:
  python stl2drawings.py model.stl -o out/model
  python stl2drawings.py model.stl -o out/model --views front top iso_FRT
  python stl2drawings.py model.stl -o out/model --samples 24 --angle 3
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.collections import LineCollection


def _iso(x: float, y: float, z: float) -> np.ndarray:
    v = np.array([x, y, z], dtype=float)
    return v / np.linalg.norm(v)


def _has_embree() -> bool:
    for modname in ("embreex", "pyembree"):
        try:
            __import__(modname)
            return True
        except ImportError:
            continue
    return False


VIEWS: dict[str, np.ndarray] = {
    # Orthographic
    "front":  np.array([0.0, -1.0,  0.0]),
    "back":   np.array([0.0,  1.0,  0.0]),
    "left":   np.array([-1.0, 0.0,  0.0]),
    "right":  np.array([1.0,  0.0,  0.0]),
    "top":    np.array([0.0,  0.0,  1.0]),
    "bottom": np.array([0.0,  0.0, -1.0]),
    # Octant isometrics. Naming = camera octant: F/B (front/back along -Y/+Y),
    # L/R (left/right along -X/+X), T/B (top/bottom along +Z/-Z).
    "iso_FRT": _iso( 1, -1,  1),
    "iso_FLT": _iso(-1, -1,  1),
    "iso_BRT": _iso( 1,  1,  1),
    "iso_BLT": _iso(-1,  1,  1),
    "iso_FRB": _iso( 1, -1, -1),
    "iso_FLB": _iso(-1, -1, -1),
    "iso_BRB": _iso( 1,  1, -1),
    "iso_BLB": _iso(-1,  1, -1),
}


def camera_basis(view_dir: np.ndarray) -> np.ndarray:
    """3x3 with rows (image_x, image_y, toward_camera) in world coords."""
    z = np.asarray(view_dir, dtype=float)
    z = z / np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def smooth_facet_ids(mesh: trimesh.Trimesh, smooth_angle_deg: float) -> np.ndarray:
    """Union-find over face adjacency: faces joined by 'smooth' edges
    (dihedral below threshold) get the same id. Curved surfaces collapse
    to one facet; sharp CAD edges remain as facet boundaries."""
    n = len(mesh.faces)
    parent = np.arange(n, dtype=np.int64)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if len(mesh.face_adjacency_angles):
        smooth = mesh.face_adjacency_angles < np.deg2rad(smooth_angle_deg)
        for a, b in mesh.face_adjacency[smooth]:
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[ra] = rb

    return np.array([find(i) for i in range(n)], dtype=np.int64)


def feature_edges(mesh: trimesh.Trimesh, smooth_angle_deg: float) -> np.ndarray:
    """Edges between distinct smooth facets + open boundaries."""
    parts = []
    if len(mesh.face_adjacency):
        fid = smooth_facet_ids(mesh, smooth_angle_deg)
        a = mesh.face_adjacency
        diff = fid[a[:, 0]] != fid[a[:, 1]]
        parts.append(mesh.face_adjacency_edges[diff])

    edges = mesh.edges_sorted
    if len(edges):
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        boundary = unique[counts == 1]
        if len(boundary):
            parts.append(boundary)

    if not parts:
        return np.zeros((0, 2), dtype=np.int64)
    return np.vstack(parts)


def silhouette_edges(mesh: trimesh.Trimesh, view_dir: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Edges where exactly one adjacent face is front-facing.

    Captures both sign flips and front-vs-perpendicular transitions
    (the latter produces fillet→sidewall outlines in cardinal views).
    """
    if not len(mesh.face_adjacency):
        return np.zeros((0, 2), dtype=np.int64)
    n = mesh.face_normals @ view_dir
    a = mesh.face_adjacency
    front1 = n[a[:, 0]] > eps
    front2 = n[a[:, 1]] > eps
    return mesh.face_adjacency_edges[front1 != front2]


def collect_edges(mesh: trimesh.Trimesh, view_dir: np.ndarray, angle_deg: float) -> np.ndarray:
    feat = feature_edges(mesh, angle_deg)
    sil = silhouette_edges(mesh, view_dir)
    if len(feat) == 0 and len(sil) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    if len(feat) and len(sil):
        all_edges = np.vstack([feat, sil])
    else:
        all_edges = feat if len(feat) else sil
    return np.unique(np.sort(all_edges, axis=1), axis=0)


def hlr_visibility(
    mesh: trimesh.Trimesh,
    edges: np.ndarray,
    view_dir: np.ndarray,
    samples: int,
    eps: float,
    batch_rays: int = 2_000,
) -> np.ndarray:
    """(E, samples) bool mask, True = hidden. Back-face culls trivially-hidden
    edges before ray casting."""
    n_edges = len(edges)
    if n_edges == 0:
        return np.zeros((0, samples), dtype=bool)

    face_view = mesh.face_normals @ view_dir
    v_facing = np.full(len(mesh.vertices), -np.inf)
    np.maximum.at(v_facing, mesh.faces.ravel(), np.repeat(face_view, 3))
    candidate = (v_facing[edges[:, 0]] > 0) | (v_facing[edges[:, 1]] > 0)

    edges_3d = mesh.vertices[edges]
    t = np.linspace(0.0, 1.0, samples)

    hidden = np.ones((n_edges, samples), dtype=bool)
    visible_idx = np.flatnonzero(candidate)
    if len(visible_idx):
        sub = edges_3d[visible_idx]
        pts = sub[:, 0:1] * (1.0 - t)[None, :, None] + sub[:, 1:2] * t[None, :, None]
        flat = pts.reshape(-1, 3)
        origins = flat + view_dir * eps
        # rtree's intersects_any allocates per-ray temporaries; on big meshes a
        # single huge call can OOM. Batch to keep peak memory bounded.
        hits = np.empty(len(flat), dtype=bool)
        for start in range(0, len(flat), batch_rays):
            stop = start + batch_rays
            chunk = origins[start:stop]
            directions = np.broadcast_to(view_dir, chunk.shape)
            hits[start:stop] = mesh.ray.intersects_any(chunk, directions)
        hidden[visible_idx] = hits.reshape(len(visible_idx), samples)

    return hidden


def render_view(
    ax,
    mesh: trimesh.Trimesh,
    view_dir: np.ndarray,
    angle_deg: float,
    samples: int,
):
    edges = collect_edges(mesh, view_dir, angle_deg)
    if len(edges) == 0:
        return
    basis = camera_basis(view_dir)
    proj = mesh.vertices @ basis.T
    hidden = hlr_visibility(mesh, edges, view_dir, samples=samples, eps=1e-4)

    t = np.linspace(0.0, 1.0, samples)
    p_a = proj[edges[:, 0], :2]
    p_b = proj[edges[:, 1], :2]
    pts2d = p_a[:, None, :] * (1 - t)[None, :, None] + p_b[:, None, :] * t[None, :, None]

    visible_segs, hidden_segs = [], []
    for ei in range(len(edges)):
        cur = bool(hidden[ei, 0])
        start = 0
        for j in range(1, samples):
            if bool(hidden[ei, j]) != cur:
                seg = pts2d[ei, start:j + 1]
                (hidden_segs if cur else visible_segs).append(seg)
                start = j
                cur = bool(hidden[ei, j])
        seg = pts2d[ei, start:]
        (hidden_segs if cur else visible_segs).append(seg)

    if visible_segs:
        ax.add_collection(LineCollection(visible_segs, colors="black", linewidths=0.7))
    if hidden_segs:
        ax.add_collection(LineCollection(
            hidden_segs, colors="0.55", linewidths=0.45,
            linestyles=[(0, (2, 2))] * len(hidden_segs),
        ))


def compute_extent(mesh: trimesh.Trimesh, view_dirs: list[np.ndarray]) -> float:
    max_ext = 0.0
    for vd in view_dirs:
        proj = mesh.vertices @ camera_basis(vd).T
        max_ext = max(
            max_ext,
            float(proj[:, 0].max() - proj[:, 0].min()),
            float(proj[:, 1].max() - proj[:, 1].min()),
        )
    return max_ext


def render_to_file(
    mesh: trimesh.Trimesh,
    view_dir: np.ndarray,
    half: float,
    out_path: Path,
    angle_deg: float,
    samples: int,
    dpi: int,
    size_in: float,
):
    fig, ax = plt.subplots(figsize=(size_in, size_in))
    render_view(ax, mesh, view_dir, angle_deg, samples)
    ax.set_aspect("equal")
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight",
                pad_inches=0.05, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stl", type=Path, help="Input STL file")
    ap.add_argument("-o", "--out-dir", type=Path, required=True,
                    help="Output directory; one image per view is written here")
    ap.add_argument("--views", nargs="+", default=list(VIEWS.keys()),
                    choices=list(VIEWS.keys()),
                    help="Subset of views to render (default: all 14)")
    ap.add_argument("--angle", type=float, default=5.0,
                    help="Smooth-merge dihedral threshold in degrees. "
                         "Default 5; lower (2-3) for more curve detail.")
    ap.add_argument("--samples", type=int, default=24,
                    help="HLR samples per edge (default: 24)")
    ap.add_argument("--max-faces", type=int, default=100_000,
                    help="Decimate the mesh to at most this many faces before "
                         "HLR. The rtree ray backend OOMs on dense meshes "
                         "(esp. iso views); install pyembree/embreex to avoid "
                         "decimation. Set to 0 to disable. Default: 100000.")
    ap.add_argument("--ext", choices=["png", "svg", "pdf"], default="png",
                    help="Output file format (default: png)")
    ap.add_argument("--size", type=float, default=4.0,
                    help="Per-figure size in inches (default: 4.0)")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    mesh = trimesh.load(args.stl, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise SystemExit(f"Could not load a triangle mesh from {args.stl}")
    mesh.apply_translation(-mesh.centroid)

    has_embree = _has_embree()
    if args.max_faces and len(mesh.faces) > args.max_faces and not has_embree:
        before = len(mesh.faces)
        try:
            mesh = mesh.simplify_quadric_decimation(args.max_faces)
        except Exception as e:
            raise SystemExit(
                f"Mesh has {before} faces (> {args.max_faces}) and "
                f"decimation failed: {e}. Install fast-simplification or "
                f"pyembree/embreex, or pass --max-faces 0 to skip."
            )
        print(f"Decimated mesh: {before} -> {len(mesh.faces)} faces")
    elif not has_embree and len(mesh.faces) > 50_000:
        print(f"Note: {len(mesh.faces)} faces with rtree ray backend may be "
              f"slow. `pip install embreex` for a much faster path.")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    view_list = [(name, VIEWS[name]) for name in args.views]
    half = compute_extent(mesh, [vd for _, vd in view_list]) / 2.0 * 1.05

    print(f"Rendering {len(view_list)} views from {args.stl.name} "
          f"({len(mesh.faces)} faces) -> {args.out_dir}/")
    for name, vd in view_list:
        out_path = args.out_dir / f"{name}.{args.ext}"
        render_to_file(mesh, vd, half, out_path,
                       angle_deg=args.angle, samples=args.samples,
                       dpi=args.dpi, size_in=args.size)
        print(f"  {name:<10} -> {out_path}")


if __name__ == "__main__":
    main()
