"""Audit L20 vs Wuji Hand2 action/observation and contact/solver interface.

Compiles the task-local robot/object specs only (no env, viewer, or training)
and writes an interface/contact parity JSON.  Read-only for the Wuji repo.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from wuji_mjlab.tasks.pen_spin.config.linkerhand_l20_left.env_cfgs import (
    l20_pen_spin_env_cfg,
    l20_pen_spin_train_env_cfg,
)
from wuji_mjlab.tasks.pen_spin.config.wuji_hand2.env_cfgs import (
    wuji_hand2_pen_spin_env_cfg,
)


def _geom_record(model, name):
    gid = model.geom(name).id
    return {
        "type": int(model.geom_type[gid]),
        "condim": int(model.geom_condim[gid]),
        "priority": int(model.geom_priority[gid]),
        "friction": model.geom_friction[gid].tolist(),
        "solref": model.geom_solref[gid].tolist(),
        "solimp": model.geom_solimp[gid].tolist(),
    }


def _obs_dim(cfg, action_dim, joints, links):
    motion = joints + 6 + 3 * links
    policy = motion + 2 * joints + 6 + action_dim
    critic = policy + 3 * links + joints + 3 * links
    return {
        "policy_terms": list(cfg.observations["policy"].terms),
        "critic_terms": list(cfg.observations["critic"].terms),
        "motion_command": motion,
        "policy": policy,
        "critic": critic,
    }


def _apply_geom_cfgs(spec, entity_cfg):
    for geom_cfg in getattr(entity_cfg, "geoms", ()) or ():
        patterns = geom_cfg.geom_names_expr
        if isinstance(patterns, str):
            patterns = (patterns,)
        for geom in spec.geoms:
            name = geom.name or ""
            if not any(re.match(pattern, name) for pattern in patterns):
                continue
            for field in (
                "group",
                "contype",
                "conaffinity",
                "condim",
                "priority",
                "friction",
                "solref",
                "solimp",
                "margin",
                "gap",
                "solmix",
            ):
                value = getattr(geom_cfg, field, None)
                if value is not None:
                    setattr(geom, field, value)


def _describe(name, cfg, joints, links, active_count, extra):
    robot_spec = cfg.scene.entities["robot"].spec_fn()
    _apply_geom_cfgs(robot_spec, cfg.scene.entities["robot"])
    object_spec = cfg.scene.entities["object"].spec_fn()
    _apply_geom_cfgs(object_spec, cfg.scene.entities["object"])
    robot_model = robot_spec.compile()
    object_model = object_spec.compile()
    action_cfg = cfg.actions["joint_pos"]
    policy = cfg.observations["policy"]
    robot_collision = np.flatnonzero((robot_model.geom_contype > 0) | (robot_model.geom_conaffinity > 0))
    type_counts = {}
    for gid in robot_collision:
        key = int(robot_model.geom_type[gid])
        type_counts[str(key)] = type_counts.get(str(key), 0) + 1
    condim_counts = {}
    for gid in robot_collision:
        key = str(int(robot_model.geom_condim[gid]))
        condim_counts[key] = condim_counts.get(key, 0) + 1
    hand_names = [robot_model.geom(int(i)).name for i in robot_collision]
    finger = next(
        (n for n in hand_names if n and ("thumb_distal" in n or "right_finger1_link4" in n)),
        None,
    )
    palm = next(
        (n for n in hand_names if n and ("hand_base_link" in n or "palm" in n)),
        None,
    )
    pen_body = object_model.body("cube")
    result = {
        "name": name,
        "physics_dt_s": float(cfg.sim.mujoco.timestep),
        "decimation": int(cfg.decimation),
        "control_dt_s": float(cfg.sim.mujoco.timestep * cfg.decimation),
        "impratio": float(cfg.sim.mujoco.impratio),
        "cone": cfg.sim.mujoco.cone,
        "nconmax": cfg.sim.nconmax,
        "njmax": cfg.sim.njmax,
        "action": {
            "class": type(action_cfg).__name__,
            "action_dim": active_count,
            "scale": float(action_cfg.scale),
            "residual_clip": list(action_cfg.residual_clip) if action_cfg.residual_clip is not None else None,
            "alpha": float(action_cfg.alpha),
            "mask_prob": float(action_cfg.mask_prob),
            "mask_num_dofs": int(action_cfg.mask_num_dofs),
            "mask_duration_max": int(action_cfg.mask_duration_max),
            "lead_frames": int(action_cfg.lead_frames),
        },
        "observations": _obs_dim(cfg, active_count, joints, links),
        "policy_enable_corruption": bool(policy.enable_corruption),
        "motion_keys": {
            "sampling": cfg.commands["motion"].trajectory_sampling_mode,
            "hold_prob": float(cfg.commands["motion"].first_frame_hold_prob),
            "hold_s": list(cfg.commands["motion"].first_frame_hold_s),
            "joint_names": len(cfg.commands["motion"].joint_names),
            "link_names": len(cfg.commands["motion"].link_names),
        },
        "events": list(cfg.events),
        "rewards": list(cfg.rewards),
        "metrics": list(cfg.metrics),
        "terminations": list(cfg.terminations),
        "curriculum": list(cfg.curriculum),
        "robot": {
            "joints": joints,
            "actuators": int(robot_model.nu),
            "equalities": int(robot_model.neq),
            "body_mass_total_kg": float(robot_model.body_mass.sum()),
            "collision_geom_count": int(len(robot_collision)),
            "collision_geom_types": type_counts,
            "collision_condim_counts": condim_counts,
            "finger_geom": _geom_record(robot_model, finger) if finger else None,
            "palm_geom": _geom_record(robot_model, palm) if palm else None,
        },
        "pen": {
            "body_mass_kg": float(pen_body.mass[0]),
            "cube_geom": _geom_record(object_model, "cube"),
            "A_top_geom": _geom_record(object_model, "A_top"),
        },
        "extra": extra,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/p5_l20_clip/l20_hand2_interface_contact_audit.json"),
    )
    args = parser.parse_args()
    l20_joints = 21
    l20_links = 22
    hand2_joints = 20
    hand2_links = 21
    entries = [
        _describe(
            "L20_train_aligned",
            l20_pen_spin_train_env_cfg(),
            l20_joints,
            l20_links,
            16,
            {"active_joints": 16, "passive_mimic_joints": 5, "collision_proxy": "mesh"},
        ),
        _describe(
            "L20_play_aligned",
            l20_pen_spin_train_env_cfg(play=True),
            l20_joints,
            l20_links,
            16,
            {"active_joints": 16, "passive_mimic_joints": 5, "collision_proxy": "mesh"},
        ),
        _describe(
            "L20_diagnostic_legacy",
            l20_pen_spin_env_cfg(group="05_multi_axis_two_rotations", clip="clip_001"),
            l20_joints,
            l20_links,
            16,
            {"active_joints": 16, "passive_mimic_joints": 5, "collision_proxy": "mesh"},
        ),
        _describe(
            "Hand2_train",
            wuji_hand2_pen_spin_env_cfg(),
            hand2_joints,
            hand2_links,
            20,
            {"active_joints": 20, "passive_mimic_joints": 0, "collision_proxy": "capsule_overlay"},
        ),
        _describe(
            "Hand2_play",
            wuji_hand2_pen_spin_env_cfg(play=True),
            hand2_joints,
            hand2_links,
            20,
            {"active_joints": 20, "passive_mimic_joints": 0, "collision_proxy": "capsule_overlay"},
        ),
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"entries": entries}, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
