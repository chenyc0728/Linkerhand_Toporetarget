"""Headless per-finger geometry and retargeting audit of a pen-spin result."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from toporetarget.config import load_config
from toporetarget.solver.hand import HandSpec
from toporetarget.solver.materialize import FloatingSceneFK


ROOT = Path(__file__).resolve().parents[1]
FINGER_TIPS = (4, 8, 12, 16, 20)
FINGER_CHAINS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12),
                 (13, 14, 15, 16), (17, 18, 19, 20))


def analyze(result_path: Path, robot_config: Path) -> dict:
    with np.load(result_path, allow_pickle=False) as result:
        qpos = result["qpos"].copy()
    diag_path = result_path.with_name(result_path.stem + "_diagnostics.npz")
    with np.load(diag_path, allow_pickle=False) as diag:
        pose = diag["object_pose_w"].copy()
        keypoints = diag["mediapipe_landmarks_w"].copy()
        tip_error = diag["tip_error_m"].copy()
        penetration = diag["hand_object_penetration_mm"].copy()
        meshes = [result_path.parents[1] / "pen_spin_left_mirror/assets/pen250/mesh.stl"]
        if "wuji_right" in result_path.name:
            meshes = [ROOT / "data/pen_spin/assets/pen250/mesh.stl"]
        stalls = diag["metric_s2_stalls"].copy()
    hand = HandSpec.from_config(load_config(robot_config))
    fk = FloatingSceneFK(hand, meshes, contact_margin_m=0.0)
    model = fk.model
    groups = []
    for finger in hand.fingers:
        bodies = {model.body(name).id for name in finger.links}
        geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] in bodies
                 and (model.geom_contype[g] or model.geom_conaffinity[g])]
        groups.append(geoms)
    signed = np.full((len(qpos), 5), np.inf)
    for t, q in enumerate(qpos):
        fk.set_frame(q[:3], q[3:7], q[7:], pose[t])
        for f, geoms in enumerate(groups):
            for g in geoms:
                for obj in fk.object_geom_ids:
                    signed[t, f] = min(signed[t, f], mujoco.mj_geomDistance(
                        model, fk.data, g, obj, 0.05, np.zeros(6)))

    mesh = trimesh.load(meshes[0], force="mesh")
    samples, _ = trimesh.sample.sample_surface(mesh, 100000, seed=0)
    tree = cKDTree(np.concatenate((mesh.vertices, samples)))
    local = np.empty((len(qpos), 5, 3))
    for t in range(len(qpos)):
        rotation = Rotation.from_quat(pose[t, 0, [4, 5, 6, 3]])
        local[t] = rotation.inv().apply(keypoints[t, list(FINGER_TIPS)] - pose[t, 0, :3])
    source_gap = tree.query(local.reshape(-1, 3))[0].reshape(len(qpos), 5)
    source_chain_gap = np.empty((len(qpos), 5))
    for t in range(len(qpos)):
        rotation = Rotation.from_quat(pose[t, 0, [4, 5, 6, 3]])
        for f, chain in enumerate(FINGER_CHAINS):
            local_chain = rotation.inv().apply(keypoints[t, list(chain)] - pose[t, 0, :3])
            source_chain_gap[t, f] = tree.query(local_chain)[0].min()

    summary = {"result": str(result_path), "frames": len(qpos),
               "mean_tip_error_mm": round(float(1000 * tip_error.mean()), 2),
               "max_tip_error_mm": round(float(1000 * tip_error.max()), 2),
               "max_hand_object_penetration_mm": round(float(penetration.max()), 3),
               "s2_stall_frames": int(np.count_nonzero(stalls)), "fingers": {}}
    for f, finger in enumerate(hand.fingers):
        gap = signed[:, f]
        summary["fingers"][finger.name] = {
            "source_tip_near_2mm_frames": int(np.count_nonzero(source_gap[:, f] <= 0.002)),
            "source_keypoint_chain_near_5mm_frames": int(np.count_nonzero(source_chain_gap[:, f] <= 0.005)),
            "robot_any_link_near_2mm_frames": int(np.count_nonzero(gap <= 0.002)),
            "robot_any_link_near_0p5mm_frames": int(np.count_nonzero(gap <= 0.0005)),
            "robot_any_link_penetrating_frames": int(np.count_nonzero(gap < 0)),
            "robot_signed_gap_median_mm": round(float(1000 * np.median(gap)), 2),
            "tip_error_median_mm": round(float(1000 * np.median(tip_error[:, f])), 2),
        }
    for start in (0, 50, 100, 150, 200):
        end = min(start + 50, len(qpos))
        summary[f"window_{start}_{end}"] = {
            "tip_error_mean_mm": round(float(1000 * tip_error[start:end].mean()), 2),
            "max_penetration_mm": round(float(penetration[start:end].max()), 3),
            "source_keypoint_chain_near_5mm_frames": {
                finger.name: int(np.count_nonzero(source_chain_gap[start:end, f] <= 0.005))
                for f, finger in enumerate(hand.fingers)
            },
            "robot_near_2mm_frames": {
                finger.name: int(np.count_nonzero(signed[start:end, f] <= 0.002))
                for f, finger in enumerate(hand.fingers)
            },
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.result, args.config), indent=2))
