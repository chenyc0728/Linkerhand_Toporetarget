"""Read-only 1 ms thumb pad to pen signed-distance audit for 05/clip_001."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from p5_l20_dynamics_audit import pen_target
from wuji_mjlab.tasks.pen_spin.config.linkerhand_l20_left.env_cfgs import l20_pen_spin_env_cfg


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
        model = env.sim.mj_model
        host = mujoco.MjData(model)
        motion = env.command_manager.get_term("motion")
        robot = env.scene["robot"]
        joint_ids, names = robot.find_joints(motion.joint_names, preserve_order=True)
        assert tuple(names) == tuple(motion.joint_names)
        joint_qadr = np.asarray([model.jnt_qposadr[model.joint(f"robot/{n}").id] for n in names])
        pen_body = model.body("object/cube").id
        pen_qadr = int(model.jnt_qposadr[model.body_jntadr[pen_body]])
        thumb = [
            i
            for i in range(model.ngeom)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("robot/col_thumb_distal")
        ]
        pen = [
            i
            for i in range(model.ngeom)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("object/")
        ]
        assert thumb and pen, (thumb, pen)

        def state_distance(qpos):
            host.qpos[:] = qpos
            mujoco.mj_forward(model, host)
            candidates = []
            for a in thumb:
                for b in pen:
                    endpoints = np.zeros(6, dtype=np.float64)
                    distance = mujoco.mj_geomDistance(model, host, a, b, 0.1, endpoints)
                    candidates.append((float(distance), a, b, endpoints.copy()))
            distance, a, b, endpoints = min(candidates, key=lambda x: x[0])
            return {
                "gap_mm": distance * 1000,
                "thumb_geom": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, a),
                "pen_geom": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, b),
                "thumb_point_w": endpoints[:3].tolist(),
                "pen_point_w": endpoints[3:].tolist(),
            }

        def actual_qpos():
            return np.asarray(env.sim.wp_data.qpos.numpy())[0].astype(np.float64).copy()

        records = []
        current_step = 0
        substep = 0
        original_step = env.sim.step
        reference_qpos = {}

        def traced_step():
            nonlocal substep
            original_step()
            substep += 1
            if 11 <= current_step <= 18:
                q = actual_qpos()
                ref = reference_qpos[current_step]
                hand_only = q.copy()
                hand_only[joint_qadr] = ref[joint_qadr]
                pen_only = q.copy()
                pen_only[pen_qadr : pen_qadr + 7] = ref[pen_qadr : pen_qadr + 7]
                records.append(
                    {
                        "step": current_step,
                        "substep": substep,
                        "actual": state_distance(q),
                        "reference_hand_actual_pen": state_distance(hand_only),
                        "actual_hand_reference_pen": state_distance(pen_only),
                    }
                )

        env.sim.step = traced_step
        references = {}
        for step in range(1, 19):
            current_step = step
            substep = 0
            if step >= 11:
                q = actual_qpos()
                q[joint_qadr] = motion.joint_pos[0].detach().cpu().numpy()
                ref_pos, ref_quat = pen_target(motion)
                q[pen_qadr : pen_qadr + 7] = np.concatenate(
                    (ref_pos[0].detach().cpu().numpy(), ref_quat[0].detach().cpu().numpy())
                )
                reference_qpos[step] = q.copy()
                references[step] = {"frame": int(motion.frame_ids.item()), **state_distance(q)}
            env.step(torch.zeros((1, 16), device=env.device))
        for row in records:
            ref = references[row["step"]]
            row["reference"] = ref
            a = np.asarray(row["actual"]["thumb_point_w"])
            b = np.asarray(row["actual"]["pen_point_w"])
            row["actual_point_distance_mm"] = float(np.linalg.norm(a - b) * 1000)
        for previous, current in zip(records, records[1:], strict=False):
            if current["step"] == previous["step"] and current["substep"] == previous["substep"] + 1:
                a0 = np.asarray(previous["actual"]["thumb_point_w"])
                a1 = np.asarray(current["actual"]["thumb_point_w"])
                b0 = np.asarray(previous["actual"]["pen_point_w"])
                b1 = np.asarray(current["actual"]["pen_point_w"])
                direction = b1 - a1
                norm = np.linalg.norm(direction)
                if norm > 1e-8:
                    current["nearest_point_normal_w"] = (direction / norm).tolist()
                    current["nearest_point_relative_normal_speed_mps"] = float(
                        np.dot((b1 - b0) - (a1 - a0), direction / norm) / 0.001
                    )
        result = {
            "clip": "05_multi_axis_two_rotations/clip_001",
            "method": (
                "MuJoCo host mj_geomDistance on MJWarp qpos, nearest thumb_distal/pen pair; "
                "reference is applied frame at each control-step start"
            ),
            "records": records,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(args.output, len(records), "substeps")
    finally:
        env.close()


if __name__ == "__main__":
    main()
