"""Summarize headless L20 pen-spin results without viewing rendered frames."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from toporetarget.config import load_config
from toporetarget.solver.coupling import JointCoupling
from toporetarget.solver.hand import HandSpec

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "output/pen_spin_groups"
CHAINS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))


def summarize(results_dir: Path = BASE / "results", data_dir: Path = BASE / "left_mirror") -> dict:
    hand = HandSpec.from_config(load_config(ROOT / "toporetarget/robots/linkerhand_l20_left.json"))
    model = mujoco.MjModel.from_xml_path(str(hand.hand_xml))
    coupling = JointCoupling.from_model(model)
    trees = {}
    clips = []
    for result in sorted(results_dir.glob("*/*_l20_left.npz")):
        group = result.parent.name
        stem = result.stem.removesuffix("_l20_left")
        clip = stem.split("_f", 1)[0]
        source = data_dir / group
        meta = json.loads((source / "motions" / f"{clip}.meta.json").read_text())
        object_name = meta["objects"][0]
        if group not in trees:
            mesh = trimesh.load(source / "assets" / object_name / "mesh.stl", force="mesh")
            sampled, _ = trimesh.sample.sample_surface(mesh, 50000, seed=0)
            trees[group] = cKDTree(np.concatenate((mesh.vertices, sampled)))
        tree = trees[group]
        with np.load(result.with_name(result.stem + "_diagnostics.npz"), allow_pickle=False) as diag:
            tip = np.asarray(diag["tip_error_m"])
            pen = np.asarray(diag["hand_object_penetration_mm"])
            q = np.asarray(diag["qpos_solver"])
            contact = np.asarray(diag["link_object_contact"])
            link_names = diag["link_names"].tolist()
            source_points = np.asarray(diag["mediapipe_landmarks_w"])
            object_pose = np.asarray(diag["object_pose_w"])[:, 0]
            stalls = int(np.count_nonzero(diag["metric_s2_stalls"]))
            selfcol_min = float(np.min(diag["selfcol_phi_after_m"])) if "selfcol_phi_after_m" in diag else None
        source_near = []
        for chain in CHAINS:
            world = source_points[:, list(chain)]
            inv_rotation = Rotation.from_quat(object_pose[:, [4, 5, 6, 3]]).inv().as_matrix()
            local = np.einsum("tij,tkj->tki", inv_rotation, world - object_pose[:, None, :3])
            gap = tree.query(local.reshape(-1, 3))[0].reshape(len(q), 4).min(axis=1)
            source_near.append(gap)
        source_near = np.stack(source_near, axis=1)
        near = np.stack(
            [
                contact[:, [i for i, name in enumerate(link_names) if name in finger.links]].any(axis=1)
                for finger in hand.fingers
            ],
            axis=1,
        )
        finger_q = q[:, 6:]
        ranges = model.jnt_range
        near_limit = (
            np.minimum(finger_q - ranges[:, 0], ranges[:, 1] - finger_q) <= 0.01 * np.diff(ranges, axis=1)[:, 0]
        )
        joint_speed = np.abs(np.diff(finger_q, axis=0)) * 50.0
        lifted = finger_q[:, coupling.independent] @ coupling.lift.T + coupling.offset
        local_axis = [1.0, 0.0, 0.0] if object_name == "pen" else [0.0, 0.0, 1.0]
        object_rotation = Rotation.from_quat(object_pose[:, [4, 5, 6, 3]])
        axis = object_rotation.apply(np.tile(local_axis, (len(q), 1)))
        angle = np.rad2deg(np.arccos(np.clip(np.sum(axis[1:] * axis[:-1], axis=1), -1, 1))).sum()
        rotation_path = np.rad2deg((object_rotation[:-1].inv() * object_rotation[1:]).magnitude()).sum()
        clips.append(
            {
                "group": group,
                "clip": clip,
                "window": stem[len(clip) :] or "full",
                "frames": len(q),
                "pen_axis_path_deg": round(float(angle), 1),
                "object_rotation_path_deg": round(float(rotation_path), 1),
                "tip_error_mean_mm": round(float(1000 * tip.mean()), 2),
                "tip_error_p95_mm": round(float(1000 * np.percentile(tip, 95)), 2),
                "tip_error_by_finger_mm": [round(float(1000 * x), 2) for x in tip.mean(axis=0)],
                "penetration_max_mm": round(float(pen.max()), 3),
                "penetration_p95_mm": round(float(np.percentile(pen, 95)), 3),
                "s2_stall_frames": stalls,
                "mimic_max_error_rad": float(np.max(np.abs(finger_q - lifted))),
                "joint_limit_violations": int(
                    np.count_nonzero((finger_q < ranges[:, 0] - 1e-8) | (finger_q > ranges[:, 1] + 1e-8))
                ),
                "joint_speed_p95_rad_s": round(float(np.percentile(joint_speed, 95)), 3),
                "joint_speed_max_rad_s": round(float(joint_speed.max()), 3),
                "steps_any_joint_over_3rad_s": int(np.count_nonzero((joint_speed > 3.0).any(axis=1))),
                "near_limit_joint_frames": {
                    name: int(count)
                    for name, count in zip(hand.joint_names, near_limit.sum(axis=0), strict=True)
                    if count
                },
                "selfcol_min_after_mm": None if selfcol_min is None else round(1000 * selfcol_min, 3),
                "near_2mm_margin_frames_by_finger": near.sum(axis=0).astype(int).tolist(),
                "multi_finger_near_frames": int(np.count_nonzero(near.sum(axis=1) >= 2)),
                "source_keypoint_near_5mm_frames_by_finger": np.count_nonzero(source_near <= 0.005, axis=0).tolist(),
                "source_near_but_robot_far_frames_by_finger": np.count_nonzero(
                    (source_near <= 0.005) & ~near, axis=0
                ).tolist(),
            }
        )
    groups = {}
    for group in sorted({row["group"] for row in clips}):
        rows = [row for row in clips if row["group"] == group]
        groups[group] = {
            "clips": len({row["clip"] for row in rows}),
            "windows": len(rows),
            "frames": sum(row["frames"] for row in rows),
            "tip_error_mean_mm_weighted": round(
                sum(row["tip_error_mean_mm"] * row["frames"] for row in rows) / sum(row["frames"] for row in rows), 2
            ),
            "tip_error_mean_mm_range": [
                min(row["tip_error_mean_mm"] for row in rows),
                max(row["tip_error_mean_mm"] for row in rows),
            ],
            "max_penetration_mm": max(row["penetration_max_mm"] for row in rows),
            "multi_finger_near_fraction_weighted": round(
                sum(row["multi_finger_near_frames"] for row in rows) / sum(row["frames"] for row in rows), 3
            ),
            "stall_frames": sum(row["s2_stall_frames"] for row in rows),
        }
    return {"groups": groups, "clips": clips}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=BASE / "results")
    parser.add_argument("--data-dir", type=Path, default=BASE / "left_mirror")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    out = args.output or args.results_dir / "summary.json"
    out.write_text(json.dumps(summarize(args.results_dir, args.data_dir), indent=2) + "\n")
    print(out)
