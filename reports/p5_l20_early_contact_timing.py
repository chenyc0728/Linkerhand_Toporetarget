"""Headless 1 ms timing audit around the first palm-pen contact in 05/clip_001."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from p5_l20_dynamics_audit import pen_target
from p5_l20_spin_direction_audit import contact_torques, pose
from scipy.spatial.transform import Rotation
from wuji_mjlab.tasks.pen_spin.config.linkerhand_l20_left.env_cfgs import l20_pen_spin_env_cfg


def vector(value):
    return value.detach().cpu().numpy().astype(np.float64).reshape(-1)


def signed_axial_velocity(before, after, dt):
    q0 = Rotation.from_quat(before[[4, 5, 6, 3]])
    q1 = Rotation.from_quat(after[[4, 5, 6, 3]])
    omega = (q1 * q0.inv()).as_rotvec() / dt
    return float(np.dot(omega, q0.apply([1, 0, 0])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--initial-velocity",
        choices=("hold_zero", "source_frame0", "paired_no_hold"),
        default="hold_zero",
        help="Diagnostic reset timing/velocity variant",
    )
    parser.add_argument(
        "--detailed-from",
        type=int,
        default=17,
        help="First control step with 1 ms records; use 1 for the entire early window",
    )
    args = parser.parse_args()
    if not 1 <= args.detailed_from <= 25:
        parser.error("--detailed-from must be within 1..25")
    cfg = l20_pen_spin_env_cfg(
        group="05_multi_axis_two_rotations", clip="clip_001", physics_dt=0.001, mimic_solref_s=0.002
    )
    cfg.seed = 7
    if args.initial_velocity == "paired_no_hold":
        cfg.commands["motion"].first_frame_hold_prob = 0.0
        cfg.commands["motion"].first_frame_hold_s = (0.0, 0.0)
    event_trace = {}
    reset_event = cfg.events["reset_to_reference_state"]
    original_reset_event = reset_event.func

    def traced_reset_event(env, env_ids, **kwargs):
        original_reset_event(env, env_ids, **kwargs)
        obj = env.scene["object"]
        event_trace["qvel_after_event"] = vector(env.sim.data.qvel[0, obj.indexing.free_joint_v_adr]).tolist()
        event_trace["reference_velocity_after_event"] = np.concatenate(
            (
                vector(env.command_manager.get_term("motion").object_linvel_w),
                vector(env.command_manager.get_term("motion").object_angvel_w),
            )
        ).tolist()

    reset_event.func = traced_reset_event
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu", render_mode=None)
    try:
        if args.initial_velocity == "paired_no_hold":
            command = env.command_manager.get_term("motion")
            original_command_update = command._update_command

            def reset_latched_update(env_ids=None):
                # Keep the just-reset frame at 0 during CommandManager.compute(dt=0).
                # Normal control-tick updates still advance exactly once.
                if env_ids is None:
                    original_command_update(env_ids=None)

            command._update_command = reset_latched_update
        env.reset()
        motion = env.command_manager.get_term("motion")
        pen = env.scene["object"]
        model = env.sim.mj_model
        pen_body_id = model.body("object/cube").id
        free_joint_id = int(model.body_jntadr[pen_body_id])
        assert int(model.jnt_type[free_joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE)
        qpos_adr = int(model.jnt_qposadr[free_joint_id])
        qvel_adr = int(model.jnt_dofadr[free_joint_id])

        def raw_pen_pose():
            return np.asarray(env.sim.wp_data.qpos.numpy())[0, qpos_adr : qpos_adr + 7].astype(np.float64).copy()

        reset_pose = pose(pen)
        ref_pos, ref_quat = pen_target(motion)
        reset_ref_pose = np.concatenate((vector(ref_pos), vector(ref_quat)))
        reset_actual_vel = vector(pen.data.root_link_vel_w)
        reset_raw_qvel = np.asarray(env.sim.wp_data.qvel.numpy())[0, qvel_adr : qvel_adr + 6].astype(np.float64).copy()
        reset_rot = Rotation.from_quat(reset_pose[[4, 5, 6, 3]])
        reset_raw_vel_world = np.concatenate((reset_raw_qvel[:3], reset_rot.apply(reset_raw_qvel[3:])))
        reset_ref_vel = np.concatenate((vector(motion.object_linvel_w), vector(motion.object_angvel_w)))
        source_vel0 = np.concatenate(
            (vector(motion._frames["object_linvel_w"][0]), vector(motion._frames["object_angvel_w"][0]))
        )
        source_vel1 = np.concatenate(
            (vector(motion._frames["object_linvel_w"][1]), vector(motion._frames["object_angvel_w"][1]))
        )
        if args.initial_velocity == "source_frame0":
            pen.write_root_link_velocity_to_sim(
                torch.as_tensor(source_vel0, dtype=torch.float32, device=env.device).reshape(1, 6)
            )
            env.sim.forward()
            reset_actual_vel = vector(pen.data.root_link_vel_w)
            reset_raw_qvel = (
                np.asarray(env.sim.wp_data.qvel.numpy())[0, qvel_adr : qvel_adr + 6].astype(np.float64).copy()
            )
            reset_raw_vel_world = np.concatenate((reset_raw_qvel[:3], reset_rot.apply(reset_raw_qvel[3:])))
        source_pose0 = np.concatenate(
            (vector(motion._frames["wrist_pose_w"][0, :3]), vector(motion._frames["wrist_pose_w"][0, 3:]))
        )
        current_step = 0
        substep = 0
        detailed = []
        first_by_segment = {}
        original_step = env.sim.step

        def instrumented_step():
            nonlocal substep
            before = raw_pen_pose()
            original_step()
            substep += 1
            contacts = contact_torques(env, before)
            for contact in contacts:
                first_by_segment.setdefault(
                    contact["segment"],
                    {
                        "control_step": current_step,
                        "physics_substep": substep,
                        "time_ms": (current_step - 1) * 20 + substep,
                    },
                )
            if args.detailed_from <= current_step <= 25:
                after = raw_pen_pose()
                detailed.append(
                    {
                        "control_step": current_step,
                        "physics_substep": substep,
                        "time_ms": (current_step - 1) * 20 + substep,
                        "actual_axial_radps": signed_axial_velocity(before, after, 0.001),
                        "contacts": contacts,
                    }
                )

        env.sim.step = instrumented_step
        controls = []
        for step in range(1, 26):
            current_step = step
            substep = 0
            applied_frame = int(motion.frame_ids.item())
            before = pose(pen)
            env.step(torch.zeros((1, 16), device=env.device))
            after = pose(pen)
            rp, rq = pen_target(motion)
            current_ref_pose = np.concatenate((vector(rp), vector(rq)))
            controls.append(
                {
                    "control_step": step,
                    "applied_frame": applied_frame,
                    "post_step_frame": int(motion.frame_ids.item()),
                    "physics_substeps": substep,
                    "actual_axial_radps": signed_axial_velocity(before, after, 0.02),
                    "actual_pen_pos_w": after[:3].tolist(),
                    "reference_pen_pos_w": current_ref_pose[:3].tolist(),
                    "actual_pen_vel_w": vector(pen.data.root_link_vel_w).tolist(),
                    "reference_pen_vel_w": np.concatenate(
                        (vector(motion.object_linvel_w), vector(motion.object_angvel_w))
                    ).tolist(),
                }
            )
        result = {
            "clip_id": "05_multi_axis_two_rotations/clip_001",
            "physics_dt_s": 0.001,
            "control_dt_s": 0.02,
            "initial_velocity_mode": args.initial_velocity,
            "reset": {
                "frame": 0,
                "actual_pose_w": reset_pose.tolist(),
                "reference_pose_w": reset_ref_pose.tolist(),
                "actual_vel_w": reset_actual_vel.tolist(),
                "raw_freejoint_qvel": reset_raw_qvel.tolist(),
                "raw_freejoint_velocity_world": reset_raw_vel_world.tolist(),
                "reference_vel_w": reset_ref_vel.tolist(),
                "source_vel_frame_0_w": source_vel0.tolist(),
                "source_vel_frame_1_w": source_vel1.tolist(),
                "source_wrist_frame_0_w": source_pose0.tolist(),
            },
            "reset_event_trace": event_trace,
            "first_contact_by_segment": first_by_segment,
            "control_steps": controls,
            "detailed_from_step": args.detailed_from,
            "detailed_substeps": detailed,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(args.output, "substeps", len(detailed), "first palm", first_by_segment.get("hand_base_link"))
    finally:
        env.close()


if __name__ == "__main__":
    main()
