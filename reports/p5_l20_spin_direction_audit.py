"""Headless pen axial-spin and signed hand-contact torque audit for three P5 clips."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from p5_l20_dynamics_audit import pen_target
from scipy.spatial.transform import Rotation
from wuji_mjlab.tasks.pen_spin.config.linkerhand_l20_left.env_cfgs import l20_pen_spin_env_cfg

ROOT = Path(__file__).resolve().parents[1]


def axial_speed(previous, current, dt):
    q0 = Rotation.from_quat(previous[[4, 5, 6, 3]])
    q1 = Rotation.from_quat(current[[4, 5, 6, 3]])
    angular_velocity = (q1 * q0.inv()).as_rotvec() / dt
    axis = q0.apply([1.0, 0.0, 0.0])
    return float(np.dot(angular_velocity, axis)), float(np.linalg.norm(angular_velocity))


def pose(entity):
    return np.concatenate(
        (entity.data.root_link_pos_w[0].detach().cpu().numpy(), entity.data.root_link_quat_w[0].detach().cpu().numpy())
    ).astype(np.float64)


def contact_torques(env, pen_pose):
    data = env.sim.wp_data
    count = int(np.asarray(data.nacon.numpy()).ravel()[0])
    if count == 0:
        return []
    # Decode MJWarp's constraint rows on the host. Its contact_force helper
    # selects CUDA in this CPU scene and fails with illegal memory access.
    addresses = np.asarray(data.contact.efc_address.numpy())[:count]
    dimensions = np.asarray(data.contact.dim.numpy())[:count]
    friction = np.asarray(data.contact.friction.numpy())[:count]
    frames = np.asarray(data.contact.frame.numpy())[:count]
    constraint = np.asarray(data.efc.force.numpy())
    worldids = np.asarray(data.contact.worldid.numpy())[:count]
    pyramidal = int(env.sim.mj_model.opt.cone) == int(mujoco.mjtCone.mjCONE_PYRAMIDAL)
    geom_ids = np.asarray(data.contact.geom.numpy())[:count]
    points = np.asarray(data.contact.pos.numpy())[:count]
    distances = np.asarray(data.contact.dist.numpy())[:count]
    kinds = np.asarray(data.contact.type.numpy())[:count]
    pen_axis = Rotation.from_quat(pen_pose[[4, 5, 6, 3]]).apply([1.0, 0.0, 0.0])
    records = []
    for k, (pair, point, gap, kind) in enumerate(zip(geom_ids, points, distances, kinds, strict=True)):
        if not (int(kind) & 1):
            continue
        names = [mujoco.mj_id2name(env.sim.mj_model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) for g in pair]
        if not (any(n and n.startswith("robot/") for n in names) and any(n and n.startswith("object/") for n in names)):
            continue
        # The contact normal points geom[0] -> geom[1]; force is on geom[1].
        local = np.zeros(6, dtype=np.float64)
        addr, dim, wid = int(addresses[k, 0]), int(dimensions[k]), int(worldids[k])
        if addr >= 0:
            if pyramidal and dim > 1:
                for j in range(dim - 1):
                    a, b = constraint[wid, addr + 2 * j : addr + 2 * j + 2]
                    local[0] += a + b
                    local[j + 1] = (a - b) * friction[k, j]
            else:
                for j in range(dim):
                    a = int(addresses[k, j])
                    if a >= 0:
                        local[j] = constraint[wid, a]
        sign = 1.0 if names[1].startswith("object/") else -1.0
        force = sign * (local[:3] @ frames[k])
        direct_torque = sign * (local[3:6] @ frames[k])
        torque = np.cross(point - pen_pose[:3], force) + direct_torque
        records.append(
            {
                "segment": next(n.removeprefix("robot/col_") for n in names if n.startswith("robot/")),
                "pen_geom": next(n for n in names if n.startswith("object/")),
                "gap_mm": float(gap * 1000),
                "force_N": float(np.linalg.norm(force)),
                "normal_force_N": float(abs(local[0])),
                "axial_torque_Nm": float(np.dot(torque, pen_axis)),
                "transverse_torque_Nm": float(np.linalg.norm(torque - np.dot(torque, pen_axis) * pen_axis)),
                "point_w": np.asarray(point, dtype=float).tolist(),
            }
        )
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", required=True)
    p.add_argument("--clip", required=True)
    p.add_argument("--steps", type=int, default=150)
    p.add_argument(
        "--substep-torque", action="store_true", help="Accumulate contact torque over each 1 ms physics substep"
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.steps <= 150:
        raise ValueError("Only the audited 1..150 frame window is supported")
    cfg = l20_pen_spin_env_cfg(group=args.group, clip=args.clip, physics_dt=0.001, mimic_solref_s=0.002)
    cfg.seed = 7
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu", render_mode=None)
    try:
        env.reset()
        pen = env.scene["object"]
        motion = env.command_manager.get_term("motion")
        previous_actual = pose(pen)
        rp, rq = pen_target(motion)
        previous_reference = torch.cat((rp[0], rq[0])).detach().cpu().numpy().astype(np.float64)
        frames = []
        substep_contacts = []
        if args.substep_torque:
            original_sim_step = env.sim.step

            def instrumented_sim_step():
                contact_pose = pose(pen)
                original_sim_step()
                substep_contacts.append(contact_torques(env, contact_pose))

            env.sim.step = instrumented_sim_step
        for step in range(1, args.steps + 1):
            applied_frame = int(motion.frame_ids.item())
            substep_contacts.clear()
            env.step(torch.zeros((1, 16), device=env.device))
            current_actual = pose(pen)
            rp, rq = pen_target(motion)
            current_reference = torch.cat((rp[0], rq[0])).detach().cpu().numpy().astype(np.float64)
            dt = float(env.step_dt)
            actual_axial, actual_total = axial_speed(previous_actual, current_actual, dt)
            reference_axial, reference_total = axial_speed(previous_reference, current_reference, dt)
            contacts = contact_torques(env, current_actual)
            by_segment = {}
            if args.substep_torque:
                for substep in substep_contacts:
                    for c in substep:
                        by_segment[c["segment"]] = by_segment.get(c["segment"], 0.0) + c["axial_torque_Nm"]
                by_segment = {k: v / len(substep_contacts) for k, v in sorted(by_segment.items())}
            frames.append(
                {
                    "step": step,
                    "applied_frame": applied_frame,
                    "post_step_frame": int(motion.frame_ids.item()),
                    "actual_axial_radps": actual_axial,
                    "reference_axial_radps": reference_axial,
                    "actual_total_radps": actual_total,
                    "reference_total_radps": reference_total,
                    "net_hand_axial_torque_Nm": sum(c["axial_torque_Nm"] for c in contacts),
                    "substep_mean_axial_torque_by_segment_Nm": by_segment,
                    "substep_mean_net_axial_torque_Nm": sum(by_segment.values()),
                    "contacts": contacts,
                }
            )
            previous_actual, previous_reference = current_actual, current_reference
        result = {
            "clip_id": f"{args.group}/{args.clip}",
            "dt_s": float(env.step_dt),
            "force_convention": (
                "MJWarp contact_force in world frame; normal geom0->geom1; signed force on pen; "
                "torque about pen body +X axis"
            ),
            "contact_sample": "end of each 20 ms control step, not time-integrated over 20 physics substeps",
            "substep_torque_enabled": args.substep_torque,
            "frames": frames,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(args.output, len(frames), "frames")
    finally:
        env.close()


if __name__ == "__main__":
    main()
