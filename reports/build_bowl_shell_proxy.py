"""Build an isolated bowl collision shell as convex angular and height sectors.

Each sector contains the visual inner and outer wall surfaces in a narrow
angular/height band. This preserves the open cavity that whole-object convex
decomposition may bridge. The canonical bowl asset is never modified.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from toporetarget.objects import check_sidecar
from toporetarget.solver.model import collision_surface_visual_error_p95

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/grab/assets/bowl/mesh.stl"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="sector16_slice6")
    parser.add_argument("--sectors", type=int, default=16)
    parser.add_argument("--slices", type=int, default=6)
    parser.add_argument("--samples", type=int, default=180000)
    parser.add_argument("--overlap-mm", type=float, default=0.5)
    args = parser.parse_args()
    if args.sectors < 8 or args.slices < 2 or args.samples < 10000:
        parser.error("need at least 8 sectors, 2 slices and 10000 samples")
    out = ROOT / "reports/bowl_shell_trials" / args.tag
    if out.exists():
        parser.error(f"refusing to overwrite existing trial: {out}")
    out.mkdir(parents=True)
    shutil.copy2(SOURCE, out / "mesh.stl")
    mesh = trimesh.load_mesh(SOURCE, process=False)
    samples, _ = trimesh.sample.sample_surface(mesh, args.samples, seed=0)
    angle = np.mod(np.arctan2(samples[:, 1], samples[:, 0]), 2 * np.pi)
    zlo, zhi = mesh.bounds[:, 2]
    z_edges = np.linspace(zlo, zhi, args.slices + 1)
    angle_width = 2 * np.pi / args.sectors
    overlap = args.overlap_mm / 1000.0
    angle_overlap = np.deg2rad(0.5)
    part_dir = out / "collision"
    part_dir.mkdir()
    geoms = []
    counts = []
    for height in range(args.slices):
        zmask = (samples[:, 2] >= z_edges[height] - overlap) & (samples[:, 2] <= z_edges[height + 1] + overlap)
        for sector in range(args.sectors):
            center = (sector + 0.5) * angle_width
            wrapped = (angle - center + np.pi) % (2 * np.pi) - np.pi
            selected = samples[zmask & (np.abs(wrapped) <= angle_width / 2 + angle_overlap)]
            if len(selected) < 20:
                continue
            hull = trimesh.convex.convex_hull(selected)
            if hull.volume <= 1e-10:
                continue
            name = f"part_{height:02d}_{sector:02d}.stl"
            hull.export(part_dir / name)
            geoms.append({"type": "mesh", "file": f"collision/{name}"})
            counts.append(len(selected))
    sidecar = {"geoms": geoms}
    (out / "collision.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    tree = cKDTree(mesh.vertices)
    summary = {
        "sectors": args.sectors,
        "slices": args.slices,
        "samples": args.samples,
        "overlap_mm": args.overlap_mm,
        "valid_parts": len(geoms),
        "sample_count_min": min(counts),
        "collision_visual_p95_mm": 1000 * collision_surface_visual_error_p95(out / "mesh.stl", tree),
        "compiled": check_sidecar(out, mesh),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
