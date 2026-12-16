"""Diagnostic zero-residual rollout for the repository Wuji Hand 2 PenSpin task.

Reads the released Hand 2 clip assets and runs the repository's play env with
zero raw actions.  It records the residual/action target semantics, reset/frame
timing, pen tracking error and hand-pen contact continuity.  No task, asset or
training configuration is modified.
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

from wuji_mjlab.tasks.pen_spin.config.wuji_hand2.env_cfgs import (
    wuji_hand2_pen_spin_env_cfg,
)

DEFAULT_CLIPS_ROOT = (
    "/home/chenyc/codes/wuji-mjlab/wuji-mjlab-v2026.10.22-assets/"
    "pen_spin/data/rawdata/clips"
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
    pen = env.scene["object"]
    pen_pos = pen.data.root_link_pos_w[0].detach().cpu().numpy().astype(np.float64)
    pen_quat = pen.data.root_link_quat_w[0].detach().cpu().numpy().astype(np.float64)
    pen_quat_inv = pen_quat * np.array([1.0, -1.0, -1.0, -1.0])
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
            local = np.empty(3, np.float64)
            mujoco.mju_rotVecQuat(
                local, np.asarray(point, np.float64) - pen_pos, pen_quat_inv
            )
            contacts.append(
                {
                    "geoms": names,
                    "gap_m": float(gap),
                    "point_w": np.asarray(point, np.float64).tolist(),
                    "pen_local_x_m": float(local[0]),
                    "pen_local_radial_m": float(np.linalg.norm(local[1:])),
                }
            )
    return contacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--clip-id", default="05_multi_axis_two_rotations/clip_001")
    parser.add_argument("--clips-root", default=DEFAULT_CLIPS_ROOT)
    parser.add_argument("--hold-s", type=float, default=None,
                        help="Override play first_frame_hold_s to this value (still probability 1)")
    parser.add_argument("--cone", choices=("pyramidal", "elliptic"), default=None,
                        help="Optional diagnostic solver cone override")
    parser.add_argument("--policy-onnx", type=Path, default=None,
                        help="Optional released policy ONNX; omit for zero raw actions")
    parser.add_argument("--full-clip", action="store_true",
                        help="Run to the final reference frame with auto_reset disabled")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    recipe_path = args.output.with_suffix(".recipe.json")
    recipe_path.write_text(json.dumps(
        {"schema": "wuji_pen_spin_recipe:1", "clips": [args.clip_id]}, indent=2
    ) + "\n")

    cfg = wuji_hand2_pen_spin_env_cfg(play=True)
    cfg.seed = 7
    cfg.commands["motion"].recipe_path = str(recipe_path.resolve())
    cfg.commands["motion"].clips_root = str(Path(args.clips_root).resolve())
    if args.hold_s is not None:
        cfg.commands["motion"].first_frame_hold_s = (args.hold_s, args.hold_s)
    if args.cone is not None:
        cfg.sim.mujoco.cone = args.cone
    trajectory_length = None
    if args.full_clip:
        import numpy as _np
        clip_path = Path(args.clips_root) / f"{args.clip_id}.npz"
        with _np.load(clip_path, allow_pickle=False) as _d:
            trajectory_length = int(_d["reference_qpos"].shape[0])
        hold_s = float(cfg.commands["motion"].first_frame_hold_s[0])
        hold_steps = max(1, int(round(hold_s / 0.02)))
        args.steps = hold_steps + trajectory_length - 1
        cfg.auto_reset = False
    action_dim = 20

    started_config = {
        "task": "WujiHand2_PenSpin",
        "play": True,
        "clip_id": args.clip_id,
        "hold_s": list(cfg.commands["motion"].first_frame_hold_s),
        "hold_prob": float(cfg.commands["motion"].first_frame_hold_prob),
        "physics_dt_s": float(cfg.sim.mujoco.timestep),
        "control_dt_s": float(cfg.sim.mujoco.timestep * cfg.decimation),
        "cone": cfg.sim.mujoco.cone,
        "impratio": float(cfg.sim.mujoco.impratio),
        "action_cfg": repr(cfg.actions["joint_pos"]),
        "policy_onnx": str(args.policy_onnx) if args.policy_onnx else None,
        "mode": "policy" if args.policy_onnx else "zero_residual",
    }
    session = None
    if args.policy_onnx is not None:
        import onnxruntime as ort

        session = ort.InferenceSession(str(args.policy_onnx))
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu", render_mode=None)
    try:
        obs_buf, _ = env.reset()
        motion = env.command_manager.get_term("motion")
        action_term = env.action_manager.get_term("joint_pos")
        pen = env.scene["object"]
        model = env.sim.mj_model
        action_dim = int(env.action_manager.total_action_dim)
        reset = {
            "frame": int(motion.frame_ids.item()),
            "time_steps": int(motion.time_steps.item()),
            "holding_first_frame": bool(motion.holding_first_frame.item()),
            "pen_root_linvel_w": pen.data.root_link_vel_w[0, :3].detach().cpu().numpy().tolist(),
            "pen_root_angvel_w": pen.data.root_link_vel_w[0, 3:].detach().cpu().numpy().tolist(),
            "source_object_linvel_w": motion.object_linvel_w[0].detach().cpu().numpy().tolist(),
            "source_object_angvel_w": motion.object_angvel_w[0].detach().cpu().numpy().tolist(),
            "joint_pos_error_max": float(
                (env.scene["robot"].data.joint_pos[0]
                 - motion.joint_pos[0]).abs().max().item()
            ),
        }
        config = dict(started_config)
        config.update({
            "total_action_dim": action_dim,
            "action_class": type(action_term).__name__,
            "pen_mass_kg": float(model.body("object/cube").mass[0]),
            "pen_geom_friction": model.geom_friction[model.geom("object/cube").id].tolist(),
            "pen_geom_condim": int(model.geom_condim[model.geom("object/cube").id]),
            "hand_geom_examples": {},
        })
        for name in ("robot/right_finger1_link4_col", "robot/right_finger1_tip_sensor_col",
                     "robot/right_palm_collision"):
            try:
                gid = model.geom(name).id
                config["hand_geom_examples"][name] = {
                    "friction": model.geom_friction[gid].tolist(),
                    "condim": int(model.geom_condim[gid]),
                    "priority": int(model.geom_priority[gid]),
                    "solref": model.geom_solref[gid].tolist(),
                }
            except Exception:
                pass
        def current_obs():
            return obs_buf["policy"] if isinstance(obs_buf, dict) else obs_buf

        frames = []
        for step in range(1, args.steps + 1):
            motion_ref_pos, _ = pen_target(motion)
            applied_ref_pos = motion_ref_pos[0].detach().cpu().numpy().copy()
            applied_frame = int(motion.frame_ids.item())
            if session is None:
                raw_action = np.zeros(action_dim, dtype=np.float32)
            else:
                observation = current_obs()
                observation = (
                    observation.detach().cpu().numpy()
                    if hasattr(observation, "detach") else np.asarray(observation)
                )
                raw_action = session.run(
                    None, {"obs": np.asarray(observation, dtype=np.float32).reshape(1, -1)}
                )[0].reshape(-1)
            obs_buf, _, _terminated, _truncated, _ = env.step(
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
            frames.append(
                {
                    "step": step,
                    "applied_frame": applied_frame,
                    "post_frame": int(motion.frame_ids.item()),
                    "time_steps": int(motion.time_steps.item()),
                    "holding_first_frame": bool(motion.holding_first_frame.item()),
                    "raw_action_max_abs": float(action_term._raw_actions.abs().max().item()),
                    "processed_action_max_abs": float(action_term._processed_actions.abs().max().item()),
                    "target_minus_reference_max": float(
                        (action_term._targets - motion.joint_pos).abs().max().item()
                    ),
                    "pen_error_to_applied_ref_m": float(
                        np.linalg.norm(actual - applied_ref_pos)
                    ),
                    "pen_error_to_current_ref_m": float(
                        np.linalg.norm(actual - current_ref)
                    ),
                    "joint_error_to_current_ref_max_rad": float(
                        (env.scene["robot"].data.joint_pos[0] - motion.joint_pos[0])
                        .abs().max().item()
                    ),
                    "hand_pen_contacts": contacts,
                    "contact_segments": segments,
                    "terminated": bool(bool(_terminated[0])),
                    "time_out": bool(bool(_truncated[0])),
                }
            )
            if bool(_terminated[0]) or bool(_truncated[0]):
                break
        errors = np.asarray([f["pen_error_to_applied_ref_m"] for f in frames])
        gaps = [c["gap_m"] for f in frames for c in f["hand_pen_contacts"]]
        processed = np.asarray([f["processed_action_max_abs"] for f in frames])
        segment_counts = {}
        for f in frames:
            for segment in f["contact_segments"]:
                segment_counts[segment] = segment_counts.get(segment, 0) + 1
        error_at = {}
        for wanted in (1, 13, 25, 50, 75, 100, 150):
            match = [f for f in frames if f["step"] == wanted]
            if match:
                error_at[str(wanted)] = float(match[0]["pen_error_to_applied_ref_m"]) * 1000.0
        error_at["last"] = float(errors[-1]) * 1000.0
        summary = {
            "config": config,
            "reset": reset,
            "steps": args.steps,
            "steps_run": len(frames),
            "trajectory_length": trajectory_length,
            "full_clip": bool(args.full_clip),
            "last_applied_frame": int(frames[-1]["applied_frame"]),
            "max_pen_error_to_applied_ref_m": float(errors.max()),
            "p95_pen_error_to_applied_ref_m": float(np.percentile(errors, 95)),
            "mean_pen_error_to_applied_ref_m": float(errors.mean()),
            "median_pen_error_to_applied_ref_m": float(np.median(errors)),
            "final_pen_error_to_applied_ref_m": float(errors[-1]),
            "pen_error_mm_at_step": error_at,
            "min_hand_pen_gap_m": float(min(gaps)) if gaps else None,
            "frames_with_hand_pen_contact": int(sum(bool(f["hand_pen_contacts"]) for f in frames)),
            "contact_segment_frame_counts": segment_counts,
            "max_raw_action_abs": max(f["raw_action_max_abs"] for f in frames),
            "max_processed_action_abs": max(f["processed_action_max_abs"] for f in frames),
            "mean_processed_action_abs": float(processed.mean()),
            "processed_saturation_share": float(np.mean(processed >= 0.599)),
            "processed_near_clip_share": float(np.mean(processed >= 0.552)),
            "max_target_minus_reference": max(f["target_minus_reference_max"] for f in frames),
            "first_frame_contact_segments": frames[0]["contact_segments"],
            "stop_reason": "terminated" if frames[-1].get("terminated") else ("time_out" if frames[-1].get("time_out") else None),
        }
        args.output.write_text(
            json.dumps({"summary": summary, "frames": frames}, indent=2) + "\n"
        )
        print(json.dumps(summary, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
