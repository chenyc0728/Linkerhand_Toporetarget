"""Compare per-finger MANO and L20 contact locations in the object's local frame."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from toporetarget.config import load_config
from toporetarget.datasets.import_hoi import hand_points
from toporetarget.datasets.mano_model import ManoModel
from toporetarget.datasets.readers import reader
from toporetarget.solver.hand import HandSpec
from toporetarget.solver.materialize import FloatingSceneFK

ROOT = Path(__file__).resolve().parents[1]
RAW = Path("/home/chenyc/Documents/grab")
MANO = Path("/home/chenyc/.cache/toporetarget/mano")
FINGERS = {"thumb": (13, 14, 15), "index": (1, 2, 3), "middle": (4, 5, 6), "ring": (10, 11, 12), "pinky": (7, 8, 9)}


def analyze(path: Path, *, mesh_override: Path | None = None) -> dict:
    with np.load(path, allow_pickle=False) as result:
        qpos = result["qpos"].copy()
        frame_ids = result["frame_ids"].astype(int)
        clip = Path(str(result["source_data"].item())).stem
    with np.load(path.with_name(path.stem + "_diagnostics.npz"), allow_pickle=False) as diag:
        poses = diag["object_pose_w"].copy()
        meshes = [ROOT / "data/grab" / str(item) for item in diag["object_meshes"]]
    if len(meshes) != 1:
        raise ValueError("this patch audit requires one object")
    if mesh_override is not None:
        meshes = [mesh_override]
    source = json.loads((ROOT / "data/grab/motions" / f"{clip}.meta.json").read_text())["source"]
    recording = reader("grab").load(RAW, source["unit"])
    raw_mesh = reader("grab").load_mesh(RAW, source["object_ids"][0])
    samples, sample_faces = trimesh.sample.sample_surface(raw_mesh, 50000, seed=0)
    tree = cKDTree(np.concatenate((raw_mesh.vertices, samples)))
    surface_tree = cKDTree(samples)

    def bowl_layer(point: np.ndarray) -> str:
        _, sample_index = surface_tree.query(point)
        near = samples[sample_index]
        normal = raw_mesh.face_normals[sample_faces[sample_index]]
        radial_dot = float(np.dot(normal[:2], near[:2]) / max(np.linalg.norm(near[:2]), 1e-9))
        return "inner" if radial_dot < -0.2 else "outer" if radial_dot > 0.2 else "rim_or_base"

    rows = np.rint((recording.times[source["source_frames"][0]] + frame_ids / 50.0) * source["source_fps"]).astype(int)
    _, vertices = hand_points(recording.hands["left"], "left", rows, str(MANO))
    raw_poses = recording.object_poses[source["object_ids"][0]][rows]
    assignment = np.argmax(ManoModel.load("left", MANO).weights, axis=1)
    hand = HandSpec.from_config(load_config(ROOT / "toporetarget/robots/linkerhand_l20_left.json"))
    fk = FloatingSceneFK(hand, meshes, contact_margin_m=0.0)
    model = fk.model
    output = {
        name: {
            "source_gap": [],
            "robot_gap": [],
            "patch_offset": [],
            "source_patch": [],
            "robot_patch": [],
            "source_bone": [],
            "source_layer": [],
            "robot_layer": [],
        }
        for name in FINGERS
    }
    for t, q in enumerate(qpos):
        local_mano = (vertices[t] - raw_poses[t, :3, 3]) @ raw_poses[t, :3, :3]
        fk.set_frame(q[:3], q[3:7], q[7:], poses[t])
        pose = poses[t, 0]
        inv_rotation = Rotation.from_quat(pose[3:7][[1, 2, 3, 0]]).inv()
        for finger, bones in zip(hand.fingers, FINGERS.values(), strict=True):
            name = finger.name
            vertex_ids = np.flatnonzero(np.isin(assignment, bones))
            distances, sample_ids = tree.query(local_mano[vertex_ids])
            best_vertex = int(np.argmin(distances))
            source_patch = np.asarray(tree.data[sample_ids[best_vertex]])
            source_gap = float(distances[best_vertex])
            source_bone = int(assignment[vertex_ids[best_vertex]])
            segment = bones.index(source_bone)
            body = model.body(finger.links[finger.keypoint_links[segment]]).id
            best_phi = np.inf
            best_fromto = None
            for geom in range(model.ngeom):
                if model.geom_bodyid[geom] != body or not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                    continue
                for object_geom in fk.object_geom_ids:
                    fromto = np.zeros(6)
                    phi = mujoco.mj_geomDistance(model, fk.data, geom, object_geom, 0.1, fromto)
                    if phi < best_phi:
                        best_phi, best_fromto = float(phi), fromto.copy()
            if best_fromto is None:
                raise RuntimeError(f"no collision geom for {finger.links[-1]}")
            robot_patch = inv_rotation.apply(best_fromto[3:] - pose[:3])
            row = output[name]
            row["source_gap"].append(source_gap)
            row["robot_gap"].append(best_phi)
            row["patch_offset"].append(float(np.linalg.norm(source_patch - robot_patch)))
            row["source_patch"].append(source_patch.tolist())
            row["robot_patch"].append(robot_patch.tolist())
            row["source_bone"].append(source_bone)
            if source["object_ids"][0] == "bowl":
                row["source_layer"].append(bowl_layer(source_patch))
                row["robot_layer"].append(bowl_layer(robot_patch))
    summary = {"result": path.name, "frames": len(qpos), "fingers": {}}
    for name, row in output.items():
        near = np.asarray(row["source_gap"]) <= 0.002
        summary["fingers"][name] = {
            "source_near_2mm_frames": int(near.sum()),
            "source_nearest_bones": [int(bone) for bone in sorted(set(row["source_bone"]))],
            "source_gap_median_mm": round(1000 * float(np.median(row["source_gap"])), 3),
            "robot_matched_segment_gap_median_mm": round(1000 * float(np.median(row["robot_gap"])), 3),
            "contact_patch_offset_median_mm": round(1000 * float(np.median(np.asarray(row["patch_offset"])[near])), 3)
            if near.any()
            else None,
            "source_patch_median_object_m": np.median(np.asarray(row["source_patch"])[near], axis=0).round(5).tolist()
            if near.any()
            else None,
            "robot_patch_median_object_m": np.median(np.asarray(row["robot_patch"])[near], axis=0).round(5).tolist()
            if near.any()
            else None,
        }
        if row["source_layer"]:
            summary["fingers"][name]["source_layer_counts"] = {
                layer: sum(
                    value == layer and selected for value, selected in zip(row["source_layer"], near, strict=True)
                )
                for layer in ("inner", "outer", "rim_or_base")
            }
            summary["fingers"][name]["robot_layer_counts"] = {
                layer: sum(
                    value == layer and selected for value, selected in zip(row["robot_layer"], near, strict=True)
                )
                for layer in ("inner", "outer", "rim_or_base")
            }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--mesh-override", type=Path, help="Trial object mesh with sibling collision.json")
    args = parser.parse_args()
    print(
        json.dumps(
            analyze(args.result, mesh_override=args.mesh_override),
            indent=2,
            default=lambda value: value.item() if isinstance(value, np.generic) else str(value),
        )
    )
