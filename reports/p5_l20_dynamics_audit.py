"""Headless L20 MJLab contact, actuator, timing, and mimic audit."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import combine_frame_transforms
from scipy.spatial.transform import Rotation
from wuji_mjlab.tasks.pen_spin.config.linkerhand_l20_left.env_cfgs import (
    PASSIVE_INDICES,
    l20_pen_spin_env_cfg,
)

ROOT = Path(__file__).resolve().parents[1]
RATIOS = ((4, 3, 1.1619), (8, 7, 0.8917), (12, 11, 0.8917), (16, 15, 0.8917), (20, 19, 0.8917))


def pen_target(motion):
    wrist = motion.wrist_pose_w
    local = motion.object_pose
    pos, quat = combine_frame_transforms(wrist[:, :3], wrist[:, 3:], local[:, :3], local[:, 3:])
    return pos.clone(), quat.clone()


def hand_pen_contacts(env):
    data = env.sim.wp_data
    count = int(np.asarray(data.nacon.numpy()).ravel()[0])
    geom = np.asarray(data.contact.geom.numpy())[:count]
    distance = np.asarray(data.contact.dist.numpy())[:count]
    points = np.asarray(data.contact.pos.numpy())[:count]
    kinds = np.asarray(data.contact.type.numpy())[:count]
    addresses = np.asarray(data.contact.efc_address.numpy())[:count]
    dimensions = np.asarray(data.contact.dim.numpy())[:count]
    worldids = np.asarray(data.contact.worldid.numpy())[:count]
    constraint_forces = np.asarray(data.efc.force.numpy())
    contacts = []
    pen = env.scene["object"]
    pen_pos = pen.data.root_link_pos_w[0].detach().cpu().numpy().astype(np.float64)
    pen_quat = pen.data.root_link_quat_w[0].detach().cpu().numpy().astype(np.float64)
    pen_quat_inv = pen_quat * np.array([1.0, -1.0, -1.0, -1.0])
    for ids, gap, point, kind, addr, dim, worldid in zip(
        geom, distance, points, kinds, addresses, dimensions, worldids, strict=True
    ):
        if not (int(kind) & 1):  # ContactType.CONSTRAINT
            continue
        names = [
            mujoco.mj_id2name(env.sim.mj_model, mujoco.mjtObj.mjOBJ_GEOM, int(i)) if int(i) >= 0 else None for i in ids
        ]
        if names[0] is None or names[1] is None:
            continue
        if any(n.startswith("robot/") for n in names) and any(n.startswith("object/") for n in names):
            point_local = np.empty(3, np.float64)
            mujoco.mju_rotVecQuat(point_local, np.asarray(point, np.float64) - pen_pos, pen_quat_inv)
            normal_force = None
            if int(addr[0]) >= 0:
                nrows = (
                    2 * (int(dim) - 1) if int(env.sim.mj_model.opt.cone) == int(mujoco.mjtCone.mjCONE_PYRAMIDAL) else 1
                )
                row_ids = [int(a) for a in addr[:nrows] if int(a) >= 0]
                normal_force = float(constraint_forces[int(worldid), row_ids].sum())
            contacts.append(
                {
                    "geoms": names,
                    "gap_m": float(gap),
                    "normal_force_N": normal_force,
                    "point_w": np.asarray(point, np.float64).tolist(),
                    "pen_local_x_m": float(point_local[0]),
                    "pen_local_radial_m": float(np.linalg.norm(point_local[1:])),
                }
            )
    return contacts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--physics-dt", type=float, default=0.001)
    p.add_argument("--mimic-solref", type=float, default=0.002)
    p.add_argument("--group", default="04_stable_grasp_rotation")
    p.add_argument("--clip", default="clip_001")
    p.add_argument("--kp-scale", type=float, default=1.0)
    p.add_argument("--kv-scale", type=float, default=1.0)
    p.add_argument(
        "--thumb-kp-scale",
        type=float,
        default=1.0,
        help="Diagnostic thumb-only multiplier applied before MJLab compiles the hand",
    )
    p.add_argument("--thumb-kv-scale", type=float, default=1.0)
    p.add_argument("--pen-mass-kg", type=float, default=0.0255)
    p.add_argument("--pen-friction-scale", type=float, default=1.0)
    p.add_argument(
        "--cone",
        choices=("pyramidal", "elliptic"),
        default="pyramidal",
        help="Diagnostic solver cone override; Task default is untouched",
    )
    p.add_argument(
        "--pair-friction-scale",
        action="append",
        default=[],
        metavar="SEGMENT=SCALE",
        help="Diagnostic per-contact-pair hand-geom friction multiplier, e.g. ring_distal=1.5",
    )
    p.add_argument(
        "--pen-collision-mesh-segments",
        type=int,
        default=0,
        help="Replace the pen cylinder collision geom with an N-sided convex mesh to enable multicontact",
    )
    p.add_argument("--lead-frames", type=int, default=0)
    p.add_argument(
        "--object-feedforward",
        choices=("none", "linear", "full"),
        default="none",
        help="Diagnostic inertial wrench m*a, optionally I*alpha + omega x I*omega; no gravity cancellation",
    )
    p.add_argument("--save-trajectory", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.steps <= 150:
        raise ValueError("steps must be within a short 1..150 control-tick window")
    cfg = l20_pen_spin_env_cfg(
        group=args.group,
        clip=args.clip,
        mimic_solref_s=args.mimic_solref,
        physics_dt=args.physics_dt,
        kp_scale=args.kp_scale,
        kv_scale=args.kv_scale,
        pen_mass_kg=args.pen_mass_kg,
        pen_friction_scale=args.pen_friction_scale,
        lead_frames=args.lead_frames,
    )
    cfg.sim.mujoco.cone = args.cone
    cfg.seed = 7
    if args.thumb_kp_scale <= 0 or args.thumb_kv_scale <= 0:
        raise ValueError("Thumb PD scales must be positive")
    if args.thumb_kp_scale != 1.0 or args.thumb_kv_scale != 1.0:
        original_spec_fn = cfg.scene.entities["robot"].spec_fn

        def thumb_scaled_spec():
            spec = original_spec_fn()
            for actuator in spec.actuators:
                if actuator.name.startswith("drive_thumb_"):
                    gain = actuator.gainprm.copy()
                    bias = actuator.biasprm.copy()
                    gain[0] *= args.thumb_kp_scale
                    bias[1] *= args.thumb_kp_scale
                    bias[2] *= args.thumb_kv_scale
                    actuator.gainprm = gain
                    actuator.biasprm = bias
            return spec

        cfg.scene.entities["robot"].spec_fn = thumb_scaled_spec
    pair_friction_scales = {}
    for item in args.pair_friction_scale:
        name, separator, value = item.partition("=")
        if not separator or not name or float(value) <= 0:
            raise ValueError(f"Invalid --pair-friction-scale {item!r}; expected SEGMENT=SCALE")
        pair_friction_scales[name.removeprefix("robot/").removeprefix("col_")] = float(value)
    if pair_friction_scales:
        original_spec_fn = cfg.scene.entities["robot"].spec_fn

        def pair_friction_spec():
            spec = original_spec_fn()
            found = set()
            for geom in spec.geoms:
                key = (geom.name or "").removeprefix("robot/").removeprefix("col_")
                if key in pair_friction_scales:
                    friction = np.asarray(geom.friction, dtype=float).copy()
                    friction[0] *= pair_friction_scales[key]
                    geom.friction = friction
                    geom.priority = 1
                    found.add(key)
            missing = set(pair_friction_scales) - found
            if missing:
                raise ValueError(f"Unknown hand geom for pair friction: {sorted(missing)}")
            return spec

        cfg.scene.entities["robot"].spec_fn = pair_friction_spec
    if args.pen_collision_mesh_segments:
        if args.pen_collision_mesh_segments < 8:
            raise ValueError("--pen-collision-mesh-segments must be 0 or at least 8")
        original_object_spec_fn = cfg.scene.entities["object"].spec_fn

        def pen_collision_mesh_spec():
            spec = original_object_spec_fn()
            old = spec.geom("cube")
            radius = float(old.size[0])
            fromto = np.asarray(old.fromto, dtype=float)
            half_length = float(0.5 * np.linalg.norm(fromto[:3] - fromto[3:]))
            axis = (fromto[3:] - fromto[:3]) / (2.0 * half_length)
            # The task cylinder is +X; keep a generic orthonormal frame for safety.
            helper = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            u = np.cross(axis, helper)
            u /= np.linalg.norm(u)
            v = np.cross(axis, u)
            angles = np.linspace(0.0, 2.0 * np.pi, args.pen_collision_mesh_segments, endpoint=False)
            ring = radius * (np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v)
            verts = [center + sign * half_length * axis for sign in (-1.0, 1.0) for center in ring]
            verts.extend((-half_length * axis, half_length * axis))
            n = args.pen_collision_mesh_segments
            c0, c1 = 2 * n, 2 * n + 1
            faces = []
            for i in range(n):
                j = (i + 1) % n
                faces.extend(((i, j, n + j), (i, n + j, n + i), (c0, j, i), (c1, n + i, n + j)))
            props = dict(
                contype=old.contype,
                conaffinity=old.conaffinity,
                group=old.group,
                condim=old.condim,
                friction=np.asarray(old.friction, dtype=float).copy(),
                priority=old.priority,
                solref=np.asarray(old.solref, dtype=float).copy(),
                solimp=np.asarray(old.solimp, dtype=float).copy(),
                material=old.material,
            )
            body = old.parent
            spec.delete(old)
            spec.add_mesh(
                name="pen_cylinder_mesh",
                uservert=np.asarray(verts, dtype=float).ravel(),
                userface=np.asarray(faces, dtype=np.int32).ravel(),
            )
            body.add_geom(
                name="cube",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname="pen_cylinder_mesh",
                size=[0.0, 0.0, 0.0],
                pos=[0.0, 0.0, 0.0],
                quat=[1.0, 0.0, 0.0, 0.0],
                **props,
            )
            return spec

        cfg.scene.entities["object"].spec_fn = pen_collision_mesh_spec
    started = time.monotonic()
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu", render_mode=None)
    try:
        env.reset()
        motion = env.command_manager.get_term("motion")
        action = env.action_manager.get_term("joint_pos")
        robot, pen = env.scene["robot"], env.scene["object"]
        ids, names = robot.find_joints(motion.joint_names, preserve_order=True)
        assert tuple(names) == tuple(motion.joint_names)
        active = [i for i in range(21) if i not in PASSIVE_INDICES]
        ctrl_ids = robot.indexing.ctrl_ids.cpu().numpy()
        limits = env.sim.mj_model.actuator_forcerange[ctrl_ids]
        assert limits.shape == (16, 2)
        assert np.all(env.sim.mj_model.actuator_forcelimited[ctrl_ids])
        assert env.action_manager.total_action_dim == 16
        q0 = robot.data.joint_pos[:, ids]
        root0, _ = pen_target(motion)
        reset = {
            "joint_max_error_rad": float((q0 - motion.joint_pos).abs().max()),
            "pen_pos_error_m": float((pen.data.root_link_pos_w - root0).norm(dim=-1).max()),
            "frame": int(motion.frame_ids.item()),
        }
        assert reset["frame"] == 0 and reset["joint_max_error_rad"] < 1e-5
        assert reset["pen_pos_error_m"] < 1e-5
        dt = float(env.step_dt)
        source_linear_velocity = motion._frames["object_linvel_w"].detach().cpu().numpy()
        source_angular_velocity = motion._frames["object_angvel_w"].detach().cpu().numpy()
        source_linear_accel = np.gradient(source_linear_velocity, dt, axis=0)
        source_angular_accel = np.gradient(source_angular_velocity, dt, axis=0)
        pen_model = env.sim.mj_model.body("object/cube")
        pen_mass = float(pen_model.mass[0])
        inertial_orientation = Rotation.from_quat(np.asarray(pen_model.iquat)[[1, 2, 3, 0]]).as_matrix()
        inertia_body = inertial_orientation @ np.diag(pen_model.inertia) @ inertial_orientation.T
        frames = []
        trajectory = {
            key: []
            for key in (
                "joint_pos",
                "hand_pose_w",
                "pen_actual_pose_w",
                "pen_reference_pose_w",
                "reference_link_pos_palm",
                "frame_ids",
            )
        }

        def capture_frame():
            root = robot.data.body_link_pos_w[:, robot.find_bodies(("hand_base_link",))[0][0]][0]
            root_q = robot.data.body_link_quat_w[:, robot.find_bodies(("hand_base_link",))[0][0]][0]
            pen_ref_pos, pen_ref_quat = pen_target(motion)
            values = {
                "joint_pos": robot.data.joint_pos[:, ids][0],
                "hand_pose_w": torch.cat((root, root_q)),
                "pen_actual_pose_w": torch.cat((pen.data.root_link_pos_w[0], pen.data.root_link_quat_w[0])),
                "pen_reference_pose_w": torch.cat((pen_ref_pos[0], pen_ref_quat[0])),
                "reference_link_pos_palm": motion.link_pos[0],
                "frame_ids": motion.frame_ids[0],
            }
            for key, value in values.items():
                trajectory[key].append(value.detach().cpu().numpy().copy())

        if args.save_trajectory:
            capture_frame()
        for step in range(args.steps):
            applied_frame = int(motion.frame_ids.item())
            q_applied_ref = motion.joint_pos.clone()
            pen_applied_ref, pen_applied_quat = pen_target(motion)
            applied_force = np.zeros(3)
            applied_torque = np.zeros(3)
            if args.object_feedforward != "none":
                applied_force = pen_mass * source_linear_accel[applied_frame]
                if args.object_feedforward == "full":
                    quat = pen_applied_quat[0].detach().cpu().numpy()
                    rotation = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
                    inertia_world = rotation @ inertia_body @ rotation.T
                    omega = source_angular_velocity[applied_frame]
                    alpha = source_angular_accel[applied_frame]
                    applied_torque = inertia_world @ alpha + np.cross(omega, inertia_world @ omega)
                pen.write_external_wrench_to_sim(
                    torch.as_tensor(applied_force, device=env.device, dtype=torch.float32).reshape(1, 1, 3),
                    torch.as_tensor(applied_torque, device=env.device, dtype=torch.float32).reshape(1, 1, 3),
                )
            env.step(torch.zeros((1, 16), device=env.device))
            q = robot.data.joint_pos[:, ids]
            pen_current_ref, _ = pen_target(motion)
            forces = robot.data.actuator_force[0].detach().cpu().numpy()
            force_ratio = np.maximum(
                np.divide(forces, limits[:, 1], out=np.zeros_like(forces), where=forces >= 0),
                np.divide(forces, limits[:, 0], out=np.zeros_like(forces), where=forces < 0),
            )
            contacts = hand_pen_contacts(env)
            residuals = [float((q[:, d] - ratio * q[:, a]).abs().max()) for d, a, ratio in RATIOS]
            actual_pen = pen.data.root_link_pos_w
            record = {
                "step": step + 1,
                "applied_frame": applied_frame,
                "post_step_command_frame": int(motion.frame_ids.item()),
                "active_error_to_applied_ref_rad": float((q[:, active] - q_applied_ref[:, active]).abs().max()),
                "active_error_to_issued_target_rad": float((q[:, active] - action._targets).abs().max()),
                "all_joint_error_to_current_ref_rad": float((q - motion.joint_pos).abs().max()),
                "pen_error_to_applied_ref_m": float((actual_pen - pen_applied_ref).norm(dim=-1).max()),
                "pen_error_to_current_ref_m": float((actual_pen - pen_current_ref).norm(dim=-1).max()),
                "mimic_residual_rad": residuals,
                "max_actuator_force_ratio": float(force_ratio.max()),
                "saturated_actuators": int(np.count_nonzero(force_ratio >= 0.99)),
                "hand_pen_contacts": contacts,
                "feedforward_force_N": float(np.linalg.norm(applied_force)),
                "feedforward_torque_Nm": float(np.linalg.norm(applied_torque)),
            }
            assert np.isfinite(forces).all() and torch.isfinite(q).all()
            frames.append(record)
            if args.save_trajectory:
                capture_frame()
        summary = {
            "clip_id": f"{args.group}/{args.clip}",
            "steps": args.steps,
            "physics_dt_s": args.physics_dt,
            "control_dt_s": env.step_dt,
            "mimic_solref_s": args.mimic_solref,
            "reset": reset,
            "elapsed_s": time.monotonic() - started,
            "kp_scale": args.kp_scale,
            "kv_scale": args.kv_scale,
            "thumb_kp_scale": args.thumb_kp_scale,
            "thumb_kv_scale": args.thumb_kv_scale,
            "pen_mass_kg": args.pen_mass_kg,
            "pen_friction_scale": args.pen_friction_scale,
            "cone": args.cone,
            "pair_friction_scales": pair_friction_scales,
            "pen_collision_mesh_segments": args.pen_collision_mesh_segments,
            "lead_frames": args.lead_frames,
            "object_feedforward": args.object_feedforward,
            "max_active_error_to_applied_ref_rad": max(f["active_error_to_applied_ref_rad"] for f in frames),
            "max_active_error_to_current_ref_rad": max(f["all_joint_error_to_current_ref_rad"] for f in frames),
            "max_pen_error_to_applied_ref_m": max(f["pen_error_to_applied_ref_m"] for f in frames),
            "max_pen_error_to_current_ref_m": max(f["pen_error_to_current_ref_m"] for f in frames),
            "max_mimic_residual_rad": max(max(f["mimic_residual_rad"]) for f in frames),
            "max_actuator_force_ratio": max(f["max_actuator_force_ratio"] for f in frames),
            "frames_with_saturation": sum(f["saturated_actuators"] > 0 for f in frames),
            "frames_with_hand_pen_contact": sum(bool(f["hand_pen_contacts"]) for f in frames),
            "min_hand_pen_gap_m": min((c["gap_m"] for f in frames for c in f["hand_pen_contacts"]), default=None),
            "max_hand_pen_normal_force_N": max(
                (
                    c["normal_force_N"]
                    for f in frames
                    for c in f["hand_pen_contacts"]
                    if c["normal_force_N"] is not None
                ),
                default=None,
            ),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"summary": summary, "frames": frames}, indent=2) + "\n")
        if args.save_trajectory:
            np.savez_compressed(
                args.output.with_suffix(".npz"),
                **{key: np.stack(values) for key, values in trajectory.items()},
                clip_id=np.asarray(summary["clip_id"]),
                frame_dt=np.asarray(env.step_dt),
            )
        print(json.dumps(summary, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
