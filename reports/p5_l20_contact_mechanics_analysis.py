"""Summarize L20 pen-spin substep contact mechanics and reference wrench demand.

Reads the JSON produced by ``reports/p5_l20_contact_mechanics_audit.py`` and the
rebased clip target poses.  It is read-only: no simulator step, viewer, Task,
asset, or training configuration is modified.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def _quat_wxyz_to_xyzw(quat):
    return np.asarray(quat, np.float64)[..., [1, 2, 3, 0]]


def rebased_target_pose(clip_path: Path):
    """Rebuild the fixed-wrist target pose used by SingleHandTrackingCommand."""
    with np.load(clip_path, allow_pickle=False) as data:
        object_world = np.asarray(data["object_pose_w"], np.float64)
        wrist_world = np.asarray(data["wrist_pose_w"], np.float64)
    fixed_wrist = wrist_world[0]
    fixed_rot = Rotation.from_quat(_quat_wxyz_to_xyzw(fixed_wrist[3:]))
    wrist_rot = Rotation.from_quat(_quat_wxyz_to_xyzw(wrist_world[:, 3:]))
    object_rot = Rotation.from_quat(_quat_wxyz_to_xyzw(object_world[:, 3:]))
    local_pos = wrist_rot.inv().apply(object_world[:, :3] - wrist_world[:, :3])
    local_rot = wrist_rot.inv() * object_rot
    position = fixed_rot.apply(local_pos) + fixed_wrist[:3]
    quat = (fixed_rot * local_rot).as_quat()
    quat = quat[:, [3, 0, 1, 2]]
    for index in range(1, len(quat)):
        if np.dot(quat[index], quat[index - 1]) < 0:
            quat[index] *= -1.0
    return position, quat


def pose_velocities(position, quat, frame_dt):
    linear = np.zeros_like(position)
    linear[:-1] = (position[1:] - position[:-1]) / frame_dt
    linear[-1] = linear[-2]
    angular = np.zeros_like(position)
    for index in range(len(position) - 1):
        delta = (
            Rotation.from_quat(_quat_wxyz_to_xyzw(quat[index + 1]))
            * Rotation.from_quat(_quat_wxyz_to_xyzw(quat[index])).inv()
        ).as_rotvec()
        angular[index] = delta / frame_dt
    angular[-1] = angular[-2]
    return linear, angular


def segment_stats(data: dict) -> dict:
    dt = float(data["dt_s"])
    segments: dict[str, list] = {}
    for substep in data["substeps"]:
        for contact in substep["contacts"]:
            segments.setdefault(contact["segment"], []).append(
                (substep["step"], substep["substep"], contact)
            )
    result = {}
    for segment, items in sorted(segments.items()):
        valid = [
            contact
            for _, _, contact in items
            if contact["cone_utilization_l1"] is not None
            and contact["normal_force_N"] > 1e-9
        ]
        l1 = np.array([c["cone_utilization_l1"] for c in valid])
        l2 = np.array([c["cone_utilization_l2"] for c in valid])
        vt = np.array([c["relative_tangent_speed_mps"] for _, _, c in items])
        vn = np.array([c["relative_normal_speed_mps"] for _, _, c in items])
        fn = np.array([c["normal_force_N"] for _, _, c in items])
        ft = np.array([c["tangent_force_N"] for _, _, c in items])
        groups: dict[tuple[int, int], list] = {}
        for step, substep, contact in items:
            groups.setdefault((step, substep), []).append(contact)
        jumps = []
        patch_extent = []
        normal_spread = []
        previous_key = None
        previous_normal = None
        previous_point = None
        for step, substep in sorted(groups):
            group = groups[(step, substep)]
            key = step * 100 + substep
            normals = np.asarray(
                [np.asarray(c["normal_hand_to_pen_w"], np.float64) for c in group]
            )
            points = np.asarray([np.asarray(c["point_w"], np.float64) for c in group])
            normal = normals.mean(axis=0)
            normal /= max(float(np.linalg.norm(normal)), 1e-12)
            point = points.mean(axis=0)
            if len(group) > 1:
                distances = np.linalg.norm(points[:, None] - points[None], axis=-1)
                patch_extent.append(float(distances.max()))
                dots = np.clip(normals @ normals.T, -1.0, 1.0)
                normal_spread.append(float(np.degrees(np.arccos(dots.min()))))
            if previous_key is not None and key == previous_key + 1:
                angle = np.degrees(
                    np.arccos(np.clip(np.dot(previous_normal, normal), -1.0, 1.0))
                )
                move = float(np.linalg.norm(point - previous_point))
                jumps.append((angle, move))
            previous_key, previous_normal, previous_point = key, normal, point
        normal_angle = np.array([j[0] for j in jumps]) if jumps else np.zeros(1)
        point_move = np.array([j[1] for j in jumps]) if jumps else np.zeros(1)
        result[segment] = {
            "contact_records": len(items),
            "substeps": len(groups),
            "active_contacts": len(valid),
            "normal_impulse_Ns": float(fn.sum() * dt),
            "tangent_impulse_Ns": float(ft.sum() * dt),
            "impulse_ratio_tangent_over_normal": float(ft.sum() / fn.sum())
            if fn.sum() > 0
            else None,
            "normal_force_median_N": float(np.median(fn)),
            "normal_force_max_N": float(fn.max()),
            "cone_l1_median": float(np.median(l1)) if len(l1) else None,
            "cone_l1_max": float(l1.max()) if len(l1) else None,
            "cone_l1_at_solver_boundary_fraction": float(np.mean(l1 >= 0.999))
            if len(l1)
            else None,
            "cone_l2_median": float(np.median(l2)) if len(l2) else None,
            "cone_l2_max": float(l2.max()) if len(l2) else None,
            "cone_l2_at_circular_boundary_fraction": float(np.mean(l2 >= 0.999))
            if len(l2)
            else None,
            "tangent_speed_median_mps": float(np.median(vt)),
            "tangent_speed_max_mps": float(vt.max()),
            "normal_speed_abs_median_mps": float(np.median(np.abs(vn))),
            "normal_speed_abs_max_mps": float(np.abs(vn).max()),
            "normal_jump_mean_deg": float(normal_angle.mean()),
            "normal_jump_max_deg": float(normal_angle.max()),
            "point_move_mean_mm": float(point_move.mean() * 1000),
            "point_move_max_mm": float(point_move.max() * 1000),
            "patch_extent_max_mm": float(max(patch_extent, default=0.0) * 1000),
            "normal_spread_max_deg": float(max(normal_spread, default=0.0)),
        }
    return result


def per_step_stats(data: dict, segment: str, steps: int) -> list[dict]:
    dt = float(data["dt_s"])
    rows = []
    for step in range(1, steps + 1):
        items = [
            contact
            for substep in data["substeps"]
            if substep["step"] == step
            for contact in substep["contacts"]
            if contact["segment"] == segment
        ]
        valid = [
            c
            for c in items
            if c["cone_utilization_l1"] is not None and c["normal_force_N"] > 1e-9
        ]
        l1 = np.array([c["cone_utilization_l1"] for c in valid])
        l2 = np.array([c["cone_utilization_l2"] for c in valid])
        vt = np.array([c["relative_tangent_speed_mps"] for c in items])
        vn = np.array([c["relative_normal_speed_mps"] for c in items])
        fn = np.array([c["normal_force_N"] for c in items])
        ft = np.array([c["tangent_force_N"] for c in items])
        rows.append(
            {
                "step": step,
                "substeps": len(items),
                "normal_impulse_Ns": float(fn.sum() * dt),
                "tangent_impulse_Ns": float(ft.sum() * dt),
                "normal_force_mean_N": float(fn.mean()) if len(fn) else None,
                "normal_force_max_N": float(fn.max()) if len(fn) else None,
                "cone_l1_median": float(np.median(l1)) if len(l1) else None,
                "cone_l1_max": float(l1.max()) if len(l1) else None,
                "cone_l1_at_solver_boundary_fraction": float(np.mean(l1 >= 0.999))
                if len(l1)
                else None,
                "cone_l2_max": float(l2.max()) if len(l2) else None,
                "tangent_speed_mean_mps": float(vt.mean()) if len(vt) else None,
                "tangent_speed_max_mps": float(vt.max()) if len(vt) else None,
                "normal_speed_abs_max_mps": float(np.abs(vn).max()) if len(vn) else None,
            }
        )
    return rows


def wrench_table(data: dict, clip_path: Path) -> dict:
    position, quat = rebased_target_pose(clip_path)
    frame_dt = 0.02
    linear, angular = pose_velocities(position, quat, frame_dt)
    linear_accel = np.gradient(linear, frame_dt, axis=0)
    angular_accel = np.gradient(angular, frame_dt, axis=0)
    angular_smooth = angular.copy()
    angular_smooth[1:-1] = (angular[:-2] + angular[1:-1] + angular[2:]) / 3.0
    angular_accel_smooth = np.gradient(angular_smooth, frame_dt, axis=0)
    mass = float(data["pen_mass_kg"])
    inertia_body = np.asarray(data["pen_inertia_body_kgm2"], np.float64)
    gravity = np.array([0.0, 0.0, -9.81])
    rows = []
    source_lin = np.asarray(
        [row["source_linear_vel_mps"] for row in data["reference"]]
    )
    source_ang = np.asarray(
        [row["source_angular_vel_radps"] for row in data["reference"]]
    )
    velocity_error = {
        "linear_max_abs_mps": float(
            np.abs(source_lin - linear[: len(source_lin)]).max()
        ),
        "angular_max_abs_radps": float(
            np.abs(source_ang - angular[: len(source_ang)]).max()
        ),
    }
    for reference in data["reference"]:
        step = int(reference["step"])
        frame = int(reference["frame"])
        rotation = Rotation.from_quat(_quat_wxyz_to_xyzw(quat[frame])).as_matrix()
        inertia_world = rotation @ inertia_body @ rotation.T
        omega = angular[frame]
        alpha = angular_accel[frame]
        alpha_smooth = angular_accel_smooth[frame]
        force_req = mass * linear_accel[frame] - mass * gravity
        torque_req = inertia_world @ alpha + np.cross(omega, inertia_world @ omega)
        torque_req_smooth = inertia_world @ alpha_smooth + np.cross(
            omega, inertia_world @ omega
        )
        forces = []
        torques = []
        for substep in data["substeps"]:
            if substep["step"] != step:
                continue
            force = np.zeros(3)
            torque = np.zeros(3)
            for contact in substep["contacts"]:
                force += np.asarray(contact["force_on_pen_N"], np.float64)
                torque += np.asarray(contact["torque_on_pen_Nm"], np.float64)
            forces.append(force)
            torques.append(torque)
        force_contact = np.mean(forces, axis=0)
        torque_contact = np.mean(torques, axis=0)

        def cosine(a, b):
            denominator = np.linalg.norm(a) * np.linalg.norm(b)
            return float(np.dot(a, b) / denominator) if denominator > 1e-12 else None

        rows.append(
            {
                "step": step,
                "frame": frame,
                "force_required_N": force_req.tolist(),
                "torque_required_Nm": torque_req.tolist(),
                "torque_required_smoothed_Nm": torque_req_smooth.tolist(),
                "force_contact_N": force_contact.tolist(),
                "torque_contact_Nm": torque_contact.tolist(),
                "force_required_norm_N": float(np.linalg.norm(force_req)),
                "torque_required_norm_Nm": float(np.linalg.norm(torque_req)),
                "torque_required_smoothed_norm_Nm": float(
                    np.linalg.norm(torque_req_smooth)
                ),
                "force_contact_norm_N": float(np.linalg.norm(force_contact)),
                "torque_contact_norm_Nm": float(np.linalg.norm(torque_contact)),
                "force_cosine": cosine(force_req, force_contact),
                "torque_cosine": cosine(torque_req, torque_contact),
            }
        )
    return {
        "velocity_reconstruction_error": velocity_error,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", type=Path,
        default=Path("output/p5_l20_clip/contact_mech_05_001_mu1.0.json"),
    )
    parser.add_argument(
        "--comparison", type=Path,
        default=Path("output/p5_l20_clip/contact_mech_05_001_mu1.5.json"),
    )
    parser.add_argument(
        "--clip", type=Path,
        default=Path("output/p5_l20_clip/clips/05_multi_axis_two_rotations/clip_001.npz"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text())
    comparison = json.loads(args.comparison.read_text())
    result = {
        "baseline": {
            "path": str(args.baseline),
            "pen_friction_scale": baseline["pen_friction_scale"],
            "cone": baseline["cone"],
            "segments": segment_stats(baseline),
            "thumb_distal_per_step": per_step_stats(baseline, "thumb_distal", 25),
            "reference_wrench": wrench_table(baseline, args.clip),
        },
        "comparison": {
            "path": str(args.comparison),
            "pen_friction_scale": comparison["pen_friction_scale"],
            "cone": comparison["cone"],
            "segments": segment_stats(comparison),
            "thumb_distal_per_step": per_step_stats(comparison, "thumb_distal", 25),
            "reference_wrench": wrench_table(comparison, args.clip),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.output)
    print(
        "target velocity reconstruction max error:",
        result["baseline"]["reference_wrench"]["velocity_reconstruction_error"],
    )
    for label in ("baseline", "comparison"):
        print(f"\n== {label} mu={result[label]['pen_friction_scale']} cone={result[label]['cone']}")
        for name, stats in result[label]["segments"].items():
            print(
                f"{name:15s} rec={stats['contact_records']:3d} n={stats['substeps']:3d} "
                f"Jn={1000*stats['normal_impulse_Ns']:7.2f}mNs "
                f"Jt={1000*stats['tangent_impulse_Ns']:7.2f}mNs "
                f"L1sat={stats['cone_l1_at_solver_boundary_fraction']:.2f} "
                f"L2med={stats['cone_l2_median']:.2f} "
                f"L2max={stats['cone_l2_max']:.2f} "
                f"L2sat={stats['cone_l2_at_circular_boundary_fraction']:.2f} "
                f"vtmed={1000*stats['tangent_speed_median_mps']:5.1f}mm/s "
                f"normaljump={stats['normal_jump_max_deg']:.2f}deg "
                f"ptmove={stats['point_move_max_mm']:.2f}mm "
                f"patch={stats['patch_extent_max_mm']:.2f}mm "
                f"nspread={stats['normal_spread_max_deg']:.1f}deg"
            )


if __name__ == "__main__":
    main()
