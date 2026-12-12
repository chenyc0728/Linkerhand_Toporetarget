"""Measure actual distal collision mesh to object gaps in saved PoC trajectories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as RotLib

from toporetarget.config import load_config
from toporetarget.solver.hand import HandSpec
from toporetarget.solver.materialize import FloatingSceneFK, add_viz_objects


ROOT = Path(__file__).resolve().parents[1]


def point_object_gaps(mesh_paths: list[Path], object_poses: np.ndarray, points_by_frame: np.ndarray) -> np.ndarray:
    """Distance from five world-frame points to the object's collision geometry."""
    spec = mujoco.MjSpec()
    add_viz_objects(spec, mesh_paths)
    for index in range(5):
        body = spec.worldbody.add_body()
        body.name = f"source_tip{index}"
        body.mocap = True
        geom = body.add_geom()
        geom.name = f"source_tip_sphere{index}"
        geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
        geom.size = [1e-6, 0, 0]
        geom.contype = geom.conaffinity = 0
    model = spec.compile()
    data = mujoco.MjData(model)
    object_geoms = [
        geom for geom in range(model.ngeom)
        if model.geom(geom).name.startswith("viz_obj") and "visual" not in model.geom(geom).name
    ]
    tip_geoms = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"source_tip_sphere{i}") for i in range(5)]
    gaps = np.full((len(points_by_frame), 5), np.inf)
    fromto = np.zeros(6)
    for t, points in enumerate(points_by_frame):
        for obj, pose in enumerate(object_poses[t]):
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"viz_object{obj}")
            mocap = model.body_mocapid[body]
            data.mocap_pos[mocap] = pose[:3]
            data.mocap_quat[mocap] = pose[3:7]
        for index, point in enumerate(points):
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"source_tip{index}")
            data.mocap_pos[model.body_mocapid[body]] = point
        mujoco.mj_forward(model, data)
        for f, tip_geom in enumerate(tip_geoms):
            for object_geom in object_geoms:
                gaps[t, f] = min(gaps[t, f], mujoco.mj_geomDistance(model, data, tip_geom, object_geom, 0.1, fromto))
    return gaps


def summarize(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as result:
        robot = str(result["robot_name"])
        scene_qpos = result["qpos"].copy()
    hand = HandSpec.from_config(load_config(ROOT / "toporetarget/robots" / f"{robot}.json"))
    with np.load(path.with_name(path.stem + "_diagnostics.npz"), allow_pickle=False) as diag:
        object_poses = diag["object_pose_w"].copy()
        mesh_paths = [ROOT / "data/grab" / str(mesh) for mesh in diag["object_meshes"]]
        landmarks = diag["mediapipe_landmarks_w"].copy()
    source_gaps = point_object_gaps(mesh_paths, object_poses, landmarks[:, [4, 8, 12, 16, 20]])
    fk = FloatingSceneFK(hand, mesh_paths, contact_margin_m=0.0)
    model = fk.model
    finger_geoms: dict[str, list[int]] = {}
    for finger in hand.fingers:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, finger.links[-1])
        finger_geoms[finger.name] = [
            geom for geom in range(model.ngeom)
            if model.geom_bodyid[geom] == body and (model.geom_contype[geom] or model.geom_conaffinity[geom])
        ]
        if not finger_geoms[finger.name]:
            raise ValueError(f"no collision geom on {finger.links[-1]}")
    gaps = np.full((len(scene_qpos), len(hand.fingers)), np.inf)
    contact_witness_local = np.full((len(scene_qpos), len(hand.fingers), 3), np.nan)
    object_witness_visual_gap = np.full((len(scene_qpos), len(hand.fingers)), np.nan)
    visual_trees = [cKDTree(np.asarray(trimesh.load_mesh(path, process=False).vertices)) for path in mesh_paths]
    robot_tip_points = np.empty((len(scene_qpos), len(hand.fingers), 3))
    tip_site_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, finger.tip_site) for finger in hand.fingers]
    fromto = np.zeros(6)
    for t, q in enumerate(scene_qpos):
        fk.set_frame(q[:3], q[3:7], q[7:], object_poses[t])
        robot_tip_points[t] = fk.data.site_xpos[tip_site_ids]
        for f, finger in enumerate(hand.fingers):
            for hand_geom in finger_geoms[finger.name]:
                for object_geom in fk.object_geom_ids:
                    distance = mujoco.mj_geomDistance(model, fk.data, hand_geom, object_geom, 0.1, fromto)
                    if distance < gaps[t, f]:
                        gaps[t, f] = distance
                        body = model.geom_bodyid[hand_geom]
                        contact_witness_local[t, f] = (
                            fk.data.xmat[body].reshape(3, 3).T @ (fromto[:3] - fk.data.xpos[body])
                        )
                        obj_index = model.body_mocapid[model.geom_bodyid[object_geom]]
                        pose = object_poses[t, obj_index]
                        local = RotLib.from_quat(pose[3:7][[1, 2, 3, 0]]).inv().apply(
                            fromto[3:] - pose[:3]
                        )
                        object_witness_visual_gap[t, f] = visual_trees[obj_index].query(local)[0]
    robot_tip_gaps = point_object_gaps(mesh_paths, object_poses, robot_tip_points)
    return {
        "file": path.name,
        "robot": robot,
        "finger_names": [finger.name for finger in hand.fingers],
        "distal_object_gap_mm": (1000 * gaps).round(5).tolist(),
        "distal_near_2mm_frames": (gaps <= 0.002).sum(axis=0).tolist(),
        "distal_near_5mm_frames": (gaps <= 0.005).sum(axis=0).tolist(),
        "any_distal_near_2mm_frames": int((gaps <= 0.002).any(axis=1).sum()),
        "all_distal_min_gap_mm": float(1000 * gaps.min()),
        "distal_contact_witness_local_mm": (1000 * contact_witness_local).round(5).tolist(),
        "object_collision_witness_visual_gap_mm": (1000 * object_witness_visual_gap).round(5).tolist(),
        "source_tip_gap_mm": (1000 * source_gaps).round(5).tolist(),
        "source_tip_near_2mm_frames": (source_gaps <= 0.002).sum(axis=0).tolist(),
        "robot_tip_site_gap_mm": (1000 * robot_tip_gaps).round(5).tolist(),
        "robot_tip_site_near_2mm_frames": (robot_tip_gaps <= 0.002).sum(axis=0).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = [summarize(path) for path in args.results]
    payload = json.dumps(rows, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(payload)
    else:
        print(payload)


if __name__ == "__main__":
    main()
