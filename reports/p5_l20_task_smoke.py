"""Headless single-environment MJLab event reset and short dynamics smoke."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import combine_frame_transforms
from wuji_mjlab.tasks.pen_spin.config.linkerhand_l20_left.env_cfgs import l20_pen_spin_env_cfg

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/p5_l20_clip/task_smoke_result.json"


def main():
    # Preserve the original P5 baseline; the task's later default is stiffer.
    cfg = l20_pen_spin_env_cfg(mimic_solref_s=None, physics_dt=0.005)
    cfg.seed = 7
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu", render_mode=None)
    try:
        env.reset()
        motion = env.command_manager.get_term("motion")
        robot, pen = env.scene["robot"], env.scene["object"]
        joint_ids, names = robot.find_joints(motion.joint_names, preserve_order=True)
        assert tuple(names) == tuple(motion.joint_names)
        q = robot.data.joint_pos[:, joint_ids]
        reset_q_error = float((q - motion.joint_pos).abs().max())
        wrist = motion.wrist_pose_w
        object_local = motion.object_pose
        obj_pos, obj_quat = combine_frame_transforms(
            wrist[:, :3], wrist[:, 3:], object_local[:, :3], object_local[:, 3:]
        )
        reset_obj_error = float((pen.data.root_link_pos_w - obj_pos).norm(dim=-1).max())
        body_ids, body_names = robot.find_bodies(motion.cfg.link_names, preserve_order=True)
        assert tuple(body_names) == tuple(motion.cfg.link_names)
        palm_error = float((robot.data.body_link_pos_w[:, body_ids[0]] - wrist[:, :3]).norm(dim=-1).max())
        assert env.action_manager.total_action_dim == 16
        assert reset_q_error < 1e-5 and reset_obj_error < 1e-5 and palm_error < 1e-5
        status = {
            "reset_joint_max_error_rad": reset_q_error,
            "reset_object_pos_error_m": reset_obj_error,
            "reset_palm_pos_error_m": palm_error,
            "action_dim": env.action_manager.total_action_dim,
            "initial_frame": int(motion.frame_ids.item()),
            "steps": [],
        }
        for step in range(5):
            env.step(torch.zeros((1, 16), device=env.device))
            q = robot.data.joint_pos[:, joint_ids]
            current_wrist = motion.wrist_pose_w
            current_local = motion.object_pose
            target_pos, _ = combine_frame_transforms(
                current_wrist[:, :3],
                current_wrist[:, 3:],
                current_local[:, :3],
                current_local[:, 3:],
            )
            ratios = ((4, 3, 1.1619), (8, 7, 0.8917), (12, 11, 0.8917), (16, 15, 0.8917), (20, 19, 0.8917))
            mimic = max(float((q[:, d] - ratio * q[:, a]).abs().max()) for d, a, ratio in ratios)
            item = {
                "step": step + 1,
                "frame": int(motion.frame_ids.item()),
                "joint_error_rad": float((q - motion.joint_pos).abs().max()),
                "object_drift_from_reset_m": float((pen.data.root_link_pos_w - obj_pos).norm(dim=-1).max()),
                "object_tracking_error_m": float((pen.data.root_link_pos_w - target_pos).norm(dim=-1).max()),
                "mimic_error_rad": mimic,
            }
            if hasattr(env.sim.data, "ncon"):
                item["total_contacts"] = int(torch.as_tensor(env.sim.data.ncon).flatten()[0])
            assert torch.isfinite(q).all() and torch.isfinite(pen.data.root_link_pos_w).all()
            status["steps"].append(item)
        OUT.write_text(json.dumps(status, indent=2) + "\n")
        print(json.dumps(status, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
