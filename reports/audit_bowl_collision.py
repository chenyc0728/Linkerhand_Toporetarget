"""Numerically audit bowl cavity, inner/outer wall fidelity and MuJoCo cost.

No rendering or input asset modification. A fixed sample seed and the same
20-frame L20 bowl trajectory are used for every candidate.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
import trimesh

from toporetarget.config import load_config
from toporetarget.solver.hand import HandSpec
from toporetarget.solver.materialize import FloatingSceneFK
from toporetarget.solver.model import add_object_collision

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "output/linkerhand_l20_poc/s10_bowl_pass_1__00_f70_90_linkerhand_l20_left_near10.npz"
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")


def visual_samples(mesh: trimesh.Trimesh):
    points, faces = trimesh.sample.sample_surface(mesh, 4000, seed=23)
    normals = mesh.face_normals[faces]
    radial = points[:, :2] / np.maximum(np.linalg.norm(points[:, :2], axis=1, keepdims=True), 1e-9)
    radial_normal = np.sum(normals[:, :2] * radial, axis=1)
    inner = (radial_normal < -0.2) & (points[:, 2] > -0.02)
    outer = (radial_normal > 0.2) & (points[:, 2] > -0.02)
    return points, inner, outer


def cavity_samples(mesh: trimesh.Trimesh) -> np.ndarray:
    surface, faces = trimesh.sample.sample_surface(mesh, 60000, seed=17)
    normals = mesh.face_normals[faces]
    radius = np.linalg.norm(surface[:, :2], axis=1)
    radial = surface[:, :2] / np.maximum(radius[:, None], 1e-9)
    inner = np.sum(normals[:, :2] * radial, axis=1) < -0.2
    probes = []
    for z in (-0.015, -0.008, -0.001, 0.006, 0.013, 0.020, 0.027, 0.034):
        near = inner & (np.abs(surface[:, 2] - z) < 0.002)
        if not np.any(near):
            raise RuntimeError(f"no inner surface samples near z={z}")
        safe_radius = float(np.percentile(radius[near], 5)) - 0.002
        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
            for angle in np.linspace(0, 2 * np.pi, 32, endpoint=False):
                probes.append([safe_radius * fraction * np.cos(angle), safe_radius * fraction * np.sin(angle), z])
    return np.asarray(probes)


def object_probe_model(mesh_path: Path):
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body()
    body.name, body.mocap = "bowl", True
    geoms = add_object_collision(spec, body, mesh_path, prefix="bowl", contype=2, conaffinity=1)
    probe = spec.worldbody.add_body()
    probe.name, probe.mocap = "probe", True
    sphere = probe.add_geom()
    sphere.name = "point_probe"
    sphere.type = mujoco.mjtGeom.mjGEOM_SPHERE
    sphere.size = [1e-6, 0, 0]
    sphere.contype = sphere.conaffinity = 0
    start = time.perf_counter()
    model = spec.compile()
    compiled_s = time.perf_counter() - start
    data = mujoco.MjData(model)
    ids = [model.geom(g.name).id for g in geoms]
    probe_id = model.geom("point_probe").id
    mocap = model.body_mocapid[model.body("probe").id]
    return model, data, ids, probe_id, mocap, compiled_s


def signed_distances(points: np.ndarray, model, data, geoms, probe_id, mocap, *, nearest_surface=False):
    distances = np.empty(len(points))
    fromto = np.zeros(6)
    start = time.perf_counter()
    for i, point in enumerate(points):
        data.mocap_pos[mocap] = point
        mujoco.mj_forward(model, data)
        values = (mujoco.mj_geomDistance(model, data, probe_id, geom, 0.15, fromto) for geom in geoms)
        distances[i] = min(values, key=abs) if nearest_surface else min(values)
    return distances, time.perf_counter() - start


def frame_cost(mesh_path: Path):
    hand = HandSpec.from_config(load_config(ROOT / "toporetarget/robots/linkerhand_l20_left.json"))
    start = time.perf_counter()
    fk = FloatingSceneFK(hand, [mesh_path], contact_margin_m=0.0)
    compile_s = time.perf_counter() - start
    model = fk.model
    distal = []
    for finger in hand.fingers:
        body = model.body(finger.links[-1]).id
        distal.extend(
            g
            for g in range(model.ngeom)
            if model.geom_bodyid[g] == body and (model.geom_contype[g] or model.geom_conaffinity[g])
        )
    with np.load(RESULT, allow_pickle=False) as result:
        qpos = result["qpos"]
    with np.load(RESULT.with_name(RESULT.stem + "_diagnostics.npz"), allow_pickle=False) as diag:
        poses = diag["object_pose_w"]
    fromto = np.zeros(6)
    times = []
    for _ in range(3):
        start = time.perf_counter()
        for q, pose in zip(qpos, poses, strict=True):
            fk.set_frame(q[:3], q[3:7], q[7:], pose)
            for geom in distal:
                for object_geom in fk.object_geom_ids:
                    mujoco.mj_geomDistance(model, fk.data, geom, object_geom, 0.15, fromto)
        times.append(time.perf_counter() - start)
    return {
        "full_scene_compile_s": compile_s,
        "full_scene_20_frame_queries_s": float(np.median(times)),
        "full_scene_20_frame_query_range_s": [float(min(times)), float(max(times))],
        "object_geoms": len(fk.object_geom_ids),
        "finger_geoms": len(distal),
        "distance_calls": len(qpos) * len(distal) * len(fk.object_geom_ids),
    }


def audit(mesh_path: Path) -> dict:
    mesh_path = mesh_path.resolve()
    visual = trimesh.load_mesh(mesh_path, process=False)
    surface, inner, outer = visual_samples(visual)
    cavity = cavity_samples(visual)
    model, data, geoms, probe_id, mocap, compile_s = object_probe_model(mesh_path)
    air_dist, air_s = signed_distances(cavity, model, data, geoms, probe_id, mocap)
    surface_dist, surface_s = signed_distances(surface, model, data, geoms, probe_id, mocap, nearest_surface=True)

    def error_summary(mask):
        values = np.abs(surface_dist[mask]) * 1000
        return {
            "n": int(mask.sum()),
            "median_mm": float(np.median(values)),
            "p95_mm": float(np.percentile(values, 95)),
            "max_mm": float(np.max(values)),
        }

    return {
        "asset": str(mesh_path.parent),
        "parts": len(geoms),
        "cavity_probes": len(cavity),
        "cavity_false_fill": int(np.sum(air_dist < -1e-5)),
        "cavity_min_clearance_mm": float(1000 * air_dist.min()),
        "inner_wall_error": error_summary(inner),
        "outer_wall_error": error_summary(outer),
        "object_only_compile_s": compile_s,
        "object_probe_query_s": air_s + surface_s,
        **frame_cost(mesh_path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meshes", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = []
    for path in args.meshes:
        row = audit(path)
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
