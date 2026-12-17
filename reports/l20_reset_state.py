"""Reset-pose overrides for L20 pen-spin evaluation/replay rollouts.

Allows starting a rollout from:
  * a chosen reference clip frame (``--start-frame K``): the command and
    simulation are reset together to reference frame K (pose and static zero
    velocities), optionally held for the configured hold time, then advancing
    from K to the clip end;
  * an arbitrary actual pose (``--reset-pose FILE``): JSON or .npz replay
    snapshot overriding the simulation hand joints / pen pose while keeping the
    command reference at the chosen start frame.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from mjlab.utils.lab_api.math import combine_frame_transforms

from wuji_mjlab.tasks.pen_spin.mdp.events import _reference_joint_ids


def _normalize_pose(payload: dict, source: str) -> dict:
    if not isinstance(payload, dict):
        raise ValueError(f"{source}: reset pose must be a JSON object or replay npz")
    aliases = {
        "pen_actual_pose_w": "pen_pose_w",
        "hand_pose_w": "wrist_pose_w",
        "pen_linvel_w": "pen_linvel_w",
        "pen_angvel_w": "pen_angvel_w",
    }
    normalized = {}
    for key, value in payload.items():
        key = aliases.get(key, key)
        if key not in {
            "joint_pos",
            "joint_vel",
            "pen_pose_w",
            "pen_linvel_w",
            "pen_angvel_w",
            "wrist_pose_w",
        }:
            raise ValueError(f"{source}: unknown reset pose key {key!r}")
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if not np.isfinite(arr).all():
            raise ValueError(f"{source}: reset pose field {key!r} is not finite")
        normalized[key] = arr.tolist()
    lengths = {
        "joint_pos": 21,
        "joint_vel": 21,
        "pen_pose_w": 7,
        "pen_linvel_w": 3,
        "pen_angvel_w": 3,
        "wrist_pose_w": 7,
    }
    for key, arr in normalized.items():
        if len(arr) != lengths[key]:
            raise ValueError(
                f"{source}: reset pose field {key!r} must have {lengths[key]} values, "
                f"got {len(arr)}"
            )
    return normalized


def load_reset_pose(path: str | Path, frame: int = 0) -> dict:
    """Load a reset pose from JSON or from a saved replay .npz at ``frame``."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"reset pose file not found: {path}")
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if "joint_pos" not in data or (
                "pen_actual_pose_w" not in data and "pen_pose_w" not in data
            ):
                raise ValueError(
                    f"{path}: replay npz must contain joint_pos and pen_actual_pose_w"
                )
            count = len(data["joint_pos"])
            if not 0 <= int(frame) < count:
                raise ValueError(
                    f"{path}: reset pose frame {frame} outside 0..{count - 1}"
                )
            payload = {
                "joint_pos": np.asarray(data["joint_pos"][frame], dtype=np.float64),
                "pen_pose_w": np.asarray(
                    data["pen_actual_pose_w" if "pen_actual_pose_w" in data else "pen_pose_w"][frame],
                    dtype=np.float64,
                ),
            }
            if "hand_pose_w" in data:
                payload["wrist_pose_w"] = np.asarray(
                    data["hand_pose_w"][frame], dtype=np.float64
                )
            for key in ("joint_vel", "pen_linvel_w", "pen_angvel_w"):
                if key in data and np.asarray(data[key]).ndim >= 1 and len(data[key]) == count:
                    payload[key] = np.asarray(data[key][frame], dtype=np.float64)
            return _normalize_pose(payload, str(path))
    payload = json.loads(path.read_text())
    return _normalize_pose(payload, str(path))


def apply_reset_state(
    env,
    motion,
    *,
    start_frame: int | None = None,
    pose_override: dict | None = None,
    device=None,
):
    """Rewrite the single-env simulation state for a chosen reference frame/pose.

    Returns the recomputed observation buffer.  When ``start_frame`` is set the
    command is also moved to that reference frame; otherwise the current
    command state (e.g. built-in first-frame hold) is preserved.
    """
    if start_frame is None and pose_override is None:
        return None
    if motion.group.num_trajectories != 1:
        raise ValueError("start-frame/reset-pose requires a single-clip recipe")
    device = env.device if device is None else device
    robot = env.scene["robot"]
    pen = env.scene["object"]
    env_ids = torch.tensor([0], dtype=torch.long, device=device)
    trajectory_length = int(motion.trajectory_lengths[0].item())
    if start_frame is not None:
        frame = int(start_frame)
        if not 0 <= frame < trajectory_length:
            raise ValueError(
                f"start_frame {frame} outside 0..{trajectory_length - 1}"
            )
        motion.trajectory_ids[0] = 0
        motion.time_steps[0] = frame
        motion._episode_start_steps[0] = frame
        motion._reset_prepared[0] = True
    else:
        frame = int(motion.frame_ids[0].item())

    ref_joint_pos = motion.joint_pos[0].detach().clone().reshape(1, -1)
    ref_wrist = motion.wrist_pose_w[0].detach().clone().reshape(1, 7)
    ref_pen_pos, ref_pen_quat = combine_frame_transforms(
        ref_wrist[:, :3],
        ref_wrist[:, 3:],
        motion.object_pose[0:1, :3],
        motion.object_pose[0:1, 3:],
    )
    dtype = ref_joint_pos.dtype

    def values(key):
        if pose_override is not None and key in pose_override:
            return torch.as_tensor(
                pose_override[key], device=device, dtype=dtype
            ).reshape(1, -1)
        return None

    joint_pos = values("joint_pos")
    if joint_pos is None:
        joint_pos = ref_joint_pos
    joint_vel = values("joint_vel")
    if joint_vel is None:
        joint_vel = torch.zeros_like(joint_pos)
    wrist_pose = values("wrist_pose_w")
    if wrist_pose is None:
        wrist_pose = ref_wrist
    pen_pose = values("pen_pose_w")
    if pen_pose is None:
        pen_pose = torch.cat((ref_pen_pos, ref_pen_quat), dim=-1)
    pen_linvel = values("pen_linvel_w")
    if pen_linvel is None:
        pen_linvel = torch.zeros((1, 3), device=device, dtype=dtype)
    pen_angvel = values("pen_angvel_w")
    if pen_angvel is None:
        pen_angvel = torch.zeros((1, 3), device=device, dtype=dtype)

    robot.write_mocap_pose_to_sim(wrist_pose, env_ids=env_ids)
    joint_ids = _reference_joint_ids(robot, motion, device=device)
    robot.write_joint_state_to_sim(
        joint_pos, joint_vel, joint_ids=joint_ids, env_ids=env_ids
    )
    pen.write_root_state_to_sim(
        torch.cat((pen_pose, pen_linvel, pen_angvel), dim=-1),
        env_ids=env_ids,
    )
    env.sim.forward()
    env.sim.sense()
    return env.observation_manager.compute(update_history=True)
