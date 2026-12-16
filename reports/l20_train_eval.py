"""Headless L20 play/zero-residual/ONNX-policy rollout evaluator.

Uses the Hand2-style L20 training/play environment configuration.  Records pen
tracking error, hand-pen contact continuity, passive DIP mimic residuals and
action/residual magnitudes.  Read-only with respect to the Wuji repository.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import combine_frame_transforms

from wuji_mjlab.tasks.pen_spin.config.linkerhand_l20_left.env_cfgs import (
  CLIPS_ROOT,
  l20_pen_spin_train_env_cfg,
)

MIMIC_PAIRS = (
  (4, 3, 1.1619),
  (8, 7, 0.8917),
  (12, 11, 0.8917),
  (16, 15, 0.8917),
  (20, 19, 0.8917),
)


def pen_target(motion):
    wrist = motion.wrist_pose_w
    local = motion.object_pose
    pos, quat = combine_frame_transforms(
        wrist[:, :3], wrist[:, 3:], local[:, :3], local[:, 3:]
    )
    return pos, quat


def hand_pen_contacts(env):
    data = env.sim.wp_data
    count = int(np.asarray(data.nacon.numpy()).ravel()[0])
    if count == 0:
        return []
    geom = np.asarray(data.contact.geom.numpy())[:count]
    distance = np.asarray(data.contact.dist.numpy())[:count]
    points = np.asarray(data.contact.pos.numpy())[:count]
    kinds = np.asarray(data.contact.type.numpy())[:count]
    contacts = []
    for ids, gap, point, kind in zip(geom, distance, points, kinds, strict=True):
        if not (int(kind) & 1):
            continue
        names = [
            mujoco.mj_id2name(env.sim.mj_model, mujoco.mjtObj.mjOBJ_GEOM, int(i))
            if int(i) >= 0 else None
            for i in ids
        ]
        if names[0] is None or names[1] is None:
            continue
        if any(n.startswith("robot/") for n in names) and any(
            n.startswith("object/") for n in names
        ):
            contacts.append({
                "geoms": names,
                "gap_m": float(gap),
                "point_w": np.asarray(point, np.float64).tolist(),
            })
    return contacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--clip-id", default="05_multi_axis_two_rotations/clip_001")
    parser.add_argument("--clips-root", default=str(CLIPS_ROOT / "clips"))
    parser.add_argument("--policy-onnx", type=Path, default=None)
    parser.add_argument("--hold-s", type=float, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    recipe_path = args.output.with_suffix(".recipe.json")
    recipe_path.write_text(json.dumps(
        {"schema": "wuji_pen_spin_recipe:1", "clips": [args.clip_id]}, indent=2
    ) + "\n")
    cfg = l20_pen_spin_train_env_cfg(
        play=True, recipe_path=str(recipe_path), clips_root=args.clips_root
    )
    cfg.seed = 7
    if args.hold_s is not None:
        cfg.commands["motion"].first_frame_hold_s = (args.hold_s, args.hold_s)
    session = None
    if args.policy_onnx is not None:
        import onnxruntime as ort

        session = ort.InferenceSession(str(args.policy_onnx))
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode=None)
    try:
        obs_buf, _ = env.reset()
        motion = env.command_manager.get_term("motion")
        action_term = env.action_manager.get_term("joint_pos")
        pen = env.scene["object"]
        robot = env.scene["robot"]
        model = env.sim.mj_model
        action_dim = int(env.action_manager.total_action_dim)
        reset = {
            "frame": int(motion.frame_ids.item()),
            "time_steps": int(motion.time_steps.item()),
            "holding_first_frame": bool(motion.holding_first_frame.item()),
            "pen_qvel_w": pen.data.root_link_vel_w[0].detach().cpu().numpy().tolist(),
            "source_object_linvel_w": motion.object_linvel_w[0].detach().cpu().numpy().tolist(),
            "source_object_angvel_w": motion.object_angvel_w[0].detach().cpu().numpy().tolist(),
            "joint_pos_error_max": float(
                (robot.data.joint_pos[0] - motion.joint_pos[0]).abs().max().item()
            ),
        }
        config = {
            "task": "LinkerHand_L20_PenSpin",
            "clip_id": args.clip_id,
            "mode": "policy" if args.policy_onnx else "zero_residual",
            "policy_onnx": str(args.policy_onnx) if args.policy_onnx else None,
            "action_class": type(action_term).__name__,
            "action_dim": action_dim,
            "action_scale": float(action_term._scale),
            "residual_clip": list(cfg.actions["joint_pos"].residual_clip),
            "action_alpha": float(cfg.actions["joint_pos"].alpha),
            "action_mask_prob": float(cfg.actions["joint_pos"].mask_prob),
            "physics_dt_s": float(model.opt.timestep),
            "control_dt_s": float(env.step_dt),
            "impratio": float(model.opt.impratio),
            "cone": int(model.opt.cone),
            "mimic_solref_s": float(model.eq_solref[0, 0]),
            "pen_mass_kg": float(model.body("object/cube").mass[0]),
            "pen_geom_friction": model.geom_friction[model.geom("object/cube").id].tolist(),
            "pen_geom_condim": int(model.geom_condim[model.geom("object/cube").id]),
            "hand_geom_examples": {},
        }
        for name in ("robot/col_thumb_distal", "robot/col_index_middle"):
            gid = model.geom(name).id
            config["hand_geom_examples"][name] = {
                "friction": model.geom_friction[gid].tolist(),
                "condim": int(model.geom_condim[gid]),
                "priority": int(model.geom_priority[gid]),
                "solref": model.geom_solref[gid].tolist(),
                "solimp": model.geom_solimp[gid].tolist(),
            }
        frames = []
        for step in range(1, args.steps + 1):
            ref_pos, _ = pen_target(motion)
            applied_ref_pos = ref_pos[0].detach().cpu().numpy().copy()
            applied_frame = int(motion.frame_ids.item())
            if session is None:
                raw_action = np.zeros(action_dim, dtype=np.float32)
            else:
                observation = obs_buf["policy"] if isinstance(obs_buf, dict) else obs_buf
                observation = (
                    observation.detach().cpu().numpy()
                    if hasattr(observation, "detach") else np.asarray(observation)
                )
                raw_action = session.run(
                    None, {"obs": np.asarray(observation, dtype=np.float32).reshape(1, -1)}
                )[0].reshape(-1)
            obs_buf, _, _, _, _ = env.step(
                torch.as_tensor(raw_action, device=env.device).reshape(1, -1)
            )
            current_ref_pos, _ = pen_target(motion)
            actual = pen.data.root_link_pos_w[0].detach().cpu().numpy()
            current_ref = current_ref_pos[0].detach().cpu().numpy()
            contacts = hand_pen_contacts(env)
            segments = sorted({
                (c["geoms"][0] if c["geoms"][0].startswith("robot/") else c["geoms"][1])
                .removeprefix("robot/").removeprefix("col_")
                for c in contacts
            })
            q = robot.data.joint_pos[0].detach().cpu().numpy()
            mimic = max(
                abs(float(q[d] - ratio * q[a])) for d, a, ratio in MIMIC_PAIRS
            )
            reference_active = (
                motion.joint_pos
                if action_term._reference_indices is None
                else motion.joint_pos[:, action_term._reference_indices]
            )
            frames.append({
                "step": step,
                "applied_frame": applied_frame,
                "post_frame": int(motion.frame_ids.item()),
                "time_steps": int(motion.time_steps.item()),
                "holding_first_frame": bool(motion.holding_first_frame.item()),
                "raw_action_max_abs": float(action_term._raw_actions.abs().max().item()),
                "processed_action_max_abs": float(action_term._processed_actions.abs().max().item()),
                "target_minus_ref_max": float(
                    (action_term._targets - reference_active).abs().max().item()
                ),
                "pen_error_to_applied_ref_m": float(
                    np.linalg.norm(actual - applied_ref_pos)
                ),
                "pen_error_to_current_ref_m": float(
                    np.linalg.norm(actual - current_ref)
                ),
                "joint_error_to_current_ref_max_rad": float(
                    (robot.data.joint_pos[0] - motion.joint_pos[0]).abs().max().item()
                ),
                "mimic_residual_rad": float(mimic),
                "hand_pen_contacts": contacts,
                "contact_segments": segments,
            })
        errors = np.asarray([f["pen_error_to_applied_ref_m"] for f in frames])
        gaps = [c["gap_m"] for f in frames for c in f["hand_pen_contacts"]]
        summary = {
            "config": config,
            "reset": reset,
            "steps": args.steps,
            "max_pen_error_to_applied_ref_m": float(errors.max()),
            "p95_pen_error_to_applied_ref_m": float(np.percentile(errors, 95)),
            "min_hand_pen_gap_m": float(min(gaps)) if gaps else None,
            "frames_with_hand_pen_contact": int(sum(bool(f["hand_pen_contacts"]) for f in frames)),
            "max_raw_action_abs": max(f["raw_action_max_abs"] for f in frames),
            "max_processed_action_abs": max(f["processed_action_max_abs"] for f in frames),
            "mean_processed_action_abs": float(np.mean([
                f["processed_action_max_abs"] for f in frames
            ])),
            "max_mimic_residual_rad": max(f["mimic_residual_rad"] for f in frames),
            "first_frame_contact_segments": frames[0]["contact_segments"],
        }
        args.output.write_text(
            json.dumps({"summary": summary, "frames": frames}, indent=2) + "\n"
        )
        print(json.dumps(summary, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
