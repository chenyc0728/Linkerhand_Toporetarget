"""Headless per-actuator tracking and force audit for the first 25 P5 pen steps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from wuji_mjlab.tasks.pen_spin.config.linkerhand_l20_left.env_cfgs import (
    PASSIVE_INDICES,
    l20_pen_spin_env_cfg,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = l20_pen_spin_env_cfg(
        group="05_multi_axis_two_rotations", clip="clip_001", physics_dt=0.001, mimic_solref_s=0.002
    )
    cfg.seed = 7
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu", render_mode=None)
    try:
        env.reset()
        robot = env.scene["robot"]
        motion = env.command_manager.get_term("motion")
        joint_ids, names = robot.find_joints(motion.joint_names, preserve_order=True)
        assert tuple(names) == tuple(motion.joint_names)
        active = [i for i in range(21) if i not in PASSIVE_INDICES]
        active_names = [names[i] for i in active]
        ctrl_ids = np.asarray(robot.indexing.ctrl_ids.cpu().numpy(), dtype=int)
        ranges = np.asarray(env.sim.mj_model.actuator_forcerange[ctrl_ids], dtype=float)
        assert len(ctrl_ids) == len(active_names) == 16
        actuator_joint_names = [
            mujoco.mj_id2name(
                env.sim.mj_model,
                mujoco.mjtObj.mjOBJ_JOINT,
                int(env.sim.mj_model.actuator_trnid[actuator_id, 0]),
            ).removeprefix("robot/")
            for actuator_id in ctrl_ids
        ]
        assert set(actuator_joint_names) == set(active_names)
        records = []
        for step in range(1, 26):
            issued = motion.joint_pos[0].detach().cpu().numpy().astype(float).copy()
            applied_frame = int(motion.frame_ids.item())
            env.step(torch.zeros((1, 16), device=env.device))
            q = robot.data.joint_pos[0, joint_ids].detach().cpu().numpy().astype(float)
            current = motion.joint_pos[0].detach().cpu().numpy().astype(float)
            forces = robot.data.actuator_force[0].detach().cpu().numpy().astype(float)
            ratios = np.where(forces >= 0, forces / ranges[:, 1], forces / ranges[:, 0])
            records.append(
                {
                    "step": step,
                    "applied_frame": applied_frame,
                    "post_step_frame": int(motion.frame_ids.item()),
                    "joint_pos": q.tolist(),
                    "issued_reference": issued.tolist(),
                    "current_reference": current.tolist(),
                    "actuator_force_Nm": forces.tolist(),
                    "actuator_force_limit_ratio": ratios.tolist(),
                }
            )
        result = {
            "clip_id": "05_multi_axis_two_rotations/clip_001",
            "joint_names": list(names),
            "active_joint_names": active_names,
            "actuator_joint_names": actuator_joint_names,
            "actuator_force_ranges_Nm": ranges.tolist(),
            "frames": records,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(args.output, len(records), "steps")
    finally:
        env.close()


if __name__ == "__main__":
    main()
