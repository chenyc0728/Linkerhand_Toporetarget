"""Execute the L20 handoff MJLab source methods on saved L20 tensors.

This source-level comparison requires CPU torch, not the simulator or training.
The full environment golden trace is a separate check when the handoff branch
and its environment are available.
"""

import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch


def method(path, name, owner=None, globals_=None):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = (
        tree.body
        if owner is None
        else next(n.body for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner)
    )
    node = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
    node.decorator_list = []
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[]))
    namespace = dict(torch=torch, **(globals_ or {}))
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[name]


def quaternion_matrix(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape(*q.shape[:-1], 3, 3)


def quat_apply(q, v):
    return (quaternion_matrix(q) @ v.unsqueeze(-1)).squeeze(-1)


def quat_inv(q):
    return q * torch.tensor([1.0, -1.0, -1.0, -1.0])


def subtract_frame_transforms(p1, q1, p2, q2):
    inverse = quat_inv(q1)
    a, b = inverse[..., 1:], q2[..., 1:]
    quat = torch.cat(
        (
            inverse[..., :1] * q2[..., :1] - (a * b).sum(-1, keepdim=True),
            inverse[..., :1] * b + q2[..., :1] * a + torch.cross(a, b, dim=-1),
        ),
        -1,
    )
    return quat_apply(inverse, p2 - p1), quat


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mjlab", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument(
        "--dependency-observations",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "output/l20_sim2real/mjlab_dependency_observations.py",
    )
    args = ap.parse_args()
    mdp = args.mjlab / "src/wuji_mjlab/tasks/pen_spin/mdp"
    obs_file, cmd_file, act_file = (mdp / f for f in ("observations.py", "commands.py", "actions.py"))
    math_ops = {"quat_apply": quat_apply, "quat_inv": quat_inv}
    axis = method(obs_file, "make_axis_points")(0.1, dtype=torch.float32)
    unbounded = method(obs_file, "object_pose_to_points_wrist_local", globals_=math_ops)
    bounded = method(
        obs_file, "bounded_object_pose_to_points_wrist_local", globals_={"object_pose_to_points_wrist_local": unbounded}
    )
    world_to_local = method(obs_file, "world_points_to_wrist_local", globals_=math_ops)
    normalize_quat = method(cmd_file, "_quat")
    diff = method(cmd_file, "_diff")
    reader = method(
        cmd_file,
        "_read_trajectory",
        "SingleHandTrackingReader",
        globals_={
            "np": np,
            "_ARRAY_KEYS": ("reference_qpos", "wrist_pose_w", "object_pose_w", "link_pos_w"),
            "_quat": normalize_quat,
            "_diff": diff,
            "world_points_to_wrist_local": world_to_local,
            "subtract_frame_transforms": subtract_frame_transforms,
        },
    )
    command = method(cmd_file, "command", "SingleHandTrackingCommand")
    process = method(act_file, "process_actions", "SingleHandResidualEMAAction")
    asset_cfg = NS(name="robot", joint_ids=slice(None))
    deps = {"_DEFAULT_ASSET_CFG": asset_cfg}
    joint_pos_rel = method(args.dependency_observations, "joint_pos_rel", globals_=deps)
    joint_vel_rel = method(args.dependency_observations, "joint_vel_rel", globals_=deps)
    last_action = method(args.dependency_observations, "last_action")
    generated_commands = method(args.dependency_observations, "generated_commands")
    with args.log.open(encoding="utf-8") as f:
        manifest = json.loads(next(f))
        clip_path = Path(manifest["clip"])
        source_data = reader(
            NS(_joint_count=21, _link_count=22), NS(clip_id=clip_path.stem, npz_path=clip_path), manifest["dt"]
        )
        ref_q = source_data["joint_pos"]
        ref_axis_h = bounded(source_data["object_pose"], axis, position_tanh_scale_m=0.15)
        link_h = source_data["link_pos"]
        ids = [manifest["joint_names"].index(j) for j in manifest["active_joint_names"]]
        motion = NS(joint_pos=None)
        action = NS(
            _raw_actions=torch.zeros((1, 16)),
            _processed_actions=torch.zeros((1, 16)),
            _targets=torch.zeros((1, 16)),
            _targets_valid=torch.zeros(1, dtype=torch.bool),
            _scale=0.5,
            cfg=NS(residual_clip=(-0.6, 0.6), alpha=0.5, command_name="motion", lead_frames=0),
            _target_ids=ids,
            _entity=NS(data=NS(encoder_bias=torch.zeros((1, 21)))),
            _reference_indices=torch.tensor(ids, dtype=torch.long),
            _env=NS(command_manager=NS(get_term=lambda _: motion)),
            _mask_enabled=False,
            _update_action_mask=lambda: None,
        )
        default = torch.tensor(manifest["default_q"])
        robot = NS(data=NS(default_joint_pos=default[None], default_joint_vel=torch.zeros((1, 21))))
        obs_env = NS(scene={"robot": robot}, action_manager=NS(get_term=lambda _: NS(raw_action=action._raw_actions)))
        errors = {key: 0.0 for key in ("motion", "joint_pos", "joint_vel", "live_pen", "previous_raw", "ema", "target")}
        n = 0

        def compare(key, expected, recorded):
            val = np.asarray(expected).reshape(-1)
            err = float(np.max(np.abs(val - np.asarray(recorded))))
            errors[key] = max(errors[key], err)
            np.testing.assert_allclose(val, recorded, rtol=0, atol=1e-5)

        for line in f:
            row = json.loads(line)
            if row["type"] != "tick":
                continue
            k = row["frame"]
            obs = row["observation"]
            motion.joint_pos = ref_q[k : k + 1]
            motor_command = NS(
                joint_pos=ref_q[k : k + 1],
                bounded_object_axis_points=ref_axis_h[k : k + 1].flatten(1),
                link_pos=link_h[k : k + 1],
            )
            obs_env.command_manager = NS(get_command=lambda _, current=motor_command: command(current))
            robot.data.joint_pos_biased = torch.tensor([row["q"]])
            robot.data.joint_vel = torch.tensor([row["qd"]])
            compare("motion", generated_commands(obs_env, "motion"), obs[:93])
            compare("joint_pos", joint_pos_rel(obs_env, biased=True), obs[93:114])
            compare("joint_vel", 0.25 * joint_vel_rel(obs_env), obs[114:135])
            compare("live_pen", bounded(torch.tensor([row["pen"]]), axis, position_tanh_scale_m=0.15), obs[135:141])
            compare("previous_raw", last_action(obs_env, "joint_pos"), obs[141:157])
            process(action, torch.tensor([row["raw"]]))
            compare("ema", action._processed_actions, row["ema"])
            compare("target", action._targets, row["target"])
            n += 1
    print(json.dumps(dict(compared_ticks=n, max_abs_error=errors, source=str(mdp)), indent=2))


if __name__ == "__main__":
    main()
