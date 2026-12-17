"""Roll out an L20 pen-spin policy and save a Viser-compatible replay .npz.

The replay schema matches ``reports/view_p5_l20_dynamics_viser.py``:
joint_pos, hand_pose_w, pen_actual_pose_w, pen_reference_pose_w,
reference_link_pos_palm, frame_ids, clip_id, frame_dt.  It uses the same
official-play protocol as ``reports/l20_eval_full.py`` (1 s hold, full clip,
auto_reset disabled) so the viewed rollout matches the evaluation numbers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv

sys.path.insert(0, str(Path(__file__).resolve().parent))

from l20_train_eval import hand_pen_contacts, pen_target  # noqa: E402
from l20_reset_state import apply_reset_state, load_reset_pose  # noqa: E402

from wuji_mjlab.tasks.pen_spin.config.linkerhand_l20_left.env_cfgs import (  # noqa: E402
    CLIPS_ROOT,
    l20_pen_spin_train_env_cfg,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clip-id", default="05_multi_axis_two_rotations/clip_001"
    )
    parser.add_argument("--clips-root", default=str(CLIPS_ROOT / "clips"))
    parser.add_argument("--policy-onnx", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--hold-s", type=float, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, default=None,
                        help="Reset reference/state at this clip frame instead of frame 0")
    parser.add_argument("--reset-pose", type=Path, default=None,
                        help="JSON or replay .npz snapshot overriding initial actual pose")
    parser.add_argument("--reset-pose-frame", type=int, default=0,
                        help="Frame index when --reset-pose is a replay .npz")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    recipe_path = args.output.with_suffix(".recipe.json")
    recipe_path.write_text(
        json.dumps(
            {"schema": "wuji_pen_spin_recipe:1", "clips": [args.clip_id]},
            indent=2,
        )
        + "\n"
    )
    clip_path = Path(args.clips_root) / f"{args.clip_id}.npz"
    with np.load(clip_path, allow_pickle=False) as data:
        trajectory_length = int(data["reference_qpos"].shape[0])
    if args.start_frame is not None and not 0 <= args.start_frame < trajectory_length:
        raise SystemExit(
            f"--start-frame {args.start_frame} outside 0..{trajectory_length - 1}"
        )
    reset_pose = (
        load_reset_pose(args.reset_pose, args.reset_pose_frame)
        if args.reset_pose is not None else None
    )
    cfg = l20_pen_spin_train_env_cfg(
        play=True, recipe_path=str(recipe_path), clips_root=args.clips_root
    )
    cfg.seed = 7
    cfg.auto_reset = False
    if args.hold_s is not None:
        cfg.commands["motion"].first_frame_hold_s = (args.hold_s, args.hold_s)
    hold_s = float(cfg.commands["motion"].first_frame_hold_s[0])
    hold_steps = max(1, int(round(hold_s / 0.02)))
    if args.steps is not None:
        steps = args.steps
    elif args.start_frame is not None:
        steps = hold_steps + trajectory_length - args.start_frame - 1
    else:
        steps = hold_steps + trajectory_length - 1

    session = None
    if args.policy_onnx is not None:
        import onnxruntime as ort

        session = ort.InferenceSession(str(args.policy_onnx))
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode=None)
    try:
        obs_buf, _ = env.reset()
        motion = env.command_manager.get_term("motion")
        if args.start_frame is not None or reset_pose is not None:
            obs_buf = apply_reset_state(
                env, motion, start_frame=args.start_frame, pose_override=reset_pose
            )
        robot = env.scene["robot"]
        pen = env.scene["object"]
        joint_ids, joint_names = robot.find_joints(
            motion.joint_names, preserve_order=True
        )
        if tuple(joint_names) != tuple(motion.joint_names):
            raise RuntimeError("robot joint order does not match the command contract")
        hand_body = robot.find_bodies(("hand_base_link",))[0][0]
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
            root_pos = robot.data.body_link_pos_w[0, hand_body]
            root_quat = robot.data.body_link_quat_w[0, hand_body]
            pen_pos, pen_quat = pen_target(motion)
            values = {
                "joint_pos": robot.data.joint_pos[0][joint_ids],
                "hand_pose_w": torch.cat((root_pos, root_quat)),
                "pen_actual_pose_w": torch.cat(
                    (pen.data.root_link_pos_w[0], pen.data.root_link_quat_w[0])
                ),
                "pen_reference_pose_w": torch.cat((pen_pos[0], pen_quat[0])),
                "reference_link_pos_palm": motion.link_pos[0],
                "frame_ids": motion.frame_ids[0],
            }
            for key, value in values.items():
                trajectory[key].append(value.detach().cpu().numpy().copy())

        capture_frame()
        action_dim = int(env.action_manager.total_action_dim)
        errors = []
        gaps = []
        contact_frames = 0
        stopped_after_step = None
        stop_reason = None
        manual_hold = args.start_frame is not None
        for step in range(1, steps + 1):
            before_pos, _ = pen_target(motion)
            applied_ref = before_pos[0].detach().cpu().numpy().copy()
            if session is None:
                raw_action = np.zeros(action_dim, dtype=np.float32)
            else:
                observation = (
                    obs_buf["policy"] if isinstance(obs_buf, dict) else obs_buf
                )
                observation = (
                    observation.detach().cpu().numpy()
                    if hasattr(observation, "detach")
                    else np.asarray(observation)
                )
                raw_action = session.run(
                    None,
                    {"obs": np.asarray(observation, dtype=np.float32).reshape(1, -1)},
                )[0].reshape(-1)
            obs_buf, _, terminated, truncated, _ = env.step(
                torch.as_tensor(raw_action, device=env.device).reshape(1, -1)
            )
            if manual_hold and step < hold_steps:
                motion.time_steps[:] = args.start_frame
                obs_buf = env.observation_manager.compute(update_history=True)
            actual = pen.data.root_link_pos_w[0].detach().cpu().numpy()
            errors.append(float(np.linalg.norm(actual - applied_ref)))
            contacts = hand_pen_contacts(env)
            if contacts:
                contact_frames += 1
                gaps.extend(c["gap_m"] for c in contacts)
            capture_frame()
            if bool(terminated[0]) or bool(truncated[0]):
                stopped_after_step = step
                stop_reason = "terminated" if bool(terminated[0]) else "time_out"
                break
        arrays = {k: np.stack(v).astype(np.float32) if k != "frame_ids"
                  else np.stack(v).astype(np.int64) for k, v in trajectory.items()}
        arrays["clip_id"] = np.asarray(args.clip_id)
        arrays["frame_dt"] = np.asarray(float(env.step_dt))
        np.savez_compressed(args.output, **arrays)
        errors = np.asarray(errors)
        summary = {
            "clip_id": args.clip_id,
            "policy_onnx": str(args.policy_onnx) if args.policy_onnx else None,
            "trajectory_length": trajectory_length,
            "hold_s": hold_s,
            "steps_run": len(errors),
            "frames_saved": int(len(trajectory["frame_ids"])),
            "stopped_after_step": stopped_after_step,
            "stop_reason": stop_reason,
            "max_pen_error_to_applied_ref_mm": float(errors.max() * 1000.0),
            "p95_pen_error_to_applied_ref_mm": float(np.percentile(errors, 95) * 1000.0),
            "mean_pen_error_to_applied_ref_mm": float(errors.mean() * 1000.0),
            "min_hand_pen_gap_mm": float(min(gaps) * 1000.0) if gaps else None,
            "frames_with_hand_pen_contact": contact_frames,
            "start_frame": args.start_frame,
            "reset_pose": str(args.reset_pose) if args.reset_pose is not None else None,
            "reset_pose_frame": args.reset_pose_frame,
            "replay": str(args.output),
        }
        args.output.with_suffix(".summary.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
