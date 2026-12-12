"""Build an isolated, finer CoACD bowl proxy without touching canonical assets.

The output stays under reports/bowl_coacd_trials/<tag>/ and is not used by the solver.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import trimesh
from scipy.spatial import cKDTree

from toporetarget.objects import check_sidecar, fit_convex_sidecar, load_mesh
from toporetarget.solver.model import collision_surface_visual_error_p95

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/grab/assets/bowl/mesh.stl"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="threshold002_parts64")
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument("--max-parts", type=int, default=64)
    args = parser.parse_args()
    output = ROOT / "reports/bowl_coacd_trials" / args.tag
    if output.exists():
        parser.error(f"refusing to overwrite existing trial: {output}")
    output.mkdir(parents=True)
    shutil.copy2(SOURCE, output / "mesh.stl")
    mesh = load_mesh(output / "mesh.stl")
    sidecar = fit_convex_sidecar(mesh, output, threshold=args.threshold, max_parts=args.max_parts)
    if sidecar is None:
        raise RuntimeError("CoACD returned at most one valid part")
    (output / "collision.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    visual_tree = cKDTree(trimesh.load_mesh(output / "mesh.stl", process=False).vertices)
    fidelity_mm = 1000 * collision_surface_visual_error_p95(output / "mesh.stl", visual_tree)
    summary = {
        "threshold": args.threshold,
        "max_parts": args.max_parts,
        "valid_parts": len(sidecar["geoms"]),
        "collision_visual_p95_mm": fidelity_mm,
        "compiled": check_sidecar(output, mesh),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
