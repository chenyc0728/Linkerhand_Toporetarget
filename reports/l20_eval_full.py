"""Full-clip / ablation headless evaluator for the L20 residual pen-spin task.

Extends ``l20_train_eval.py`` with:
  * full clip-length rollout (auto_reset=False so the terminal reference_end
    step returns the true last-frame state instead of a reset state),
  * config-level ablation overrides (residual clip/scale/alpha, mimic stiffness,
    physics dt, cone, pen mass, hand mass, PD gain scales),
  * summary-only output for large parameter sweeps.

Read-only with respect to the Wuji repository; writes one JSON + recipe sidecar.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv

sys.path.insert(0, str(Path(__file__).resolve().parent))

from l20_train_eval import MIMIC_PAIRS, hand_pen_contacts, pen_target  # noqa: E402
from l20_reset_state import apply_reset_state, load_reset_pose  # noqa: E402

from wuji_mjlab.tasks.pen_spin.config.linkerhand_l20_left.env_cfgs import (  # noqa: E402
    CLIPS_ROOT,
    TOPO_ROOT,
    l20_pen_spin_train_env_cfg,
)

CAPSULE_MESH_DIR = TOPO_ROOT / "linkerhand_l20/left/meshes/collisions"


def _stl_vertices(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if len(data) >= 84:
        count = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * count == len(data):
            arr = np.frombuffer(
                data[84:],
                dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                count=count,
            )
            return arr["v"].reshape(-1, 3).astype(np.float64)
    verts = []
    for line in path.read_text(errors="ignore").splitlines():
        if line.strip().startswith("vertex"):
            verts.append([float(x) for x in line.split()[1:4]])
    if not verts:
        raise ValueError(f"cannot parse STL vertices: {path}")
    return np.asarray(verts, dtype=np.float64)


def _quat_z_to_axis(axis: np.ndarray) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    z = np.array([0.0, 0.0, 1.0])
    dot = float(np.dot(z, axis))
    if dot > 1.0 - 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    if dot < -1.0 + 1e-9:
        return np.array([0.0, 1.0, 0.0, 0.0])
    q = np.array([1.0 + dot, *np.cross(z, axis)])
    return q / np.linalg.norm(q)


def _fit_capsule(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    centroid = vertices.mean(axis=0)
    _, eigvecs = np.linalg.eigh(np.cov((vertices - centroid).T))
    axis = eigvecs[:, -1] / np.linalg.norm(eigvecs[:, -1])
    proj = (vertices - centroid) @ axis
    lo, hi = float(proj.min()), float(proj.max())
    length = hi - lo
    width1 = float(np.ptp((vertices - centroid) @ eigvecs[:, 1]))
    width2 = float(np.ptp((vertices - centroid) @ eigvecs[:, 0]))
    radius = 0.25 * (width1 + width2)
    half = max(0.5 * length - radius, 1e-4)
    pos = centroid + 0.5 * (lo + hi) * axis
    return pos, _quat_z_to_axis(axis), radius, half, length


def wrap_capsule_proxy(cfg, mesh_dir: Path | None = None, skip_prefixes: tuple[str, ...] = (), skip_metacarpals: bool = False) -> dict:
    """Replace finger-link mesh colliders with fitted capsule colliders.

    Mirrors the Hand2 capsule overlay idea as a diagnostic ablation; the palm
    mesh (``col_hand_base_link``) stays a mesh.  Contact material properties
    (condim/priority/friction/solref/solimp) are copied from the original geom.
    """
    directory = CAPSULE_MESH_DIR if mesh_dir is None else Path(mesh_dir)
    entity = cfg.scene.entities["robot"]
    original = entity.spec_fn
    fitted: list[dict] = []

    def capsule_spec():
        spec = original()
        fitted.clear()
        for body in spec.bodies:
            for geom in list(body.geoms):
                name = geom.name or ""
                if not name.startswith("col_") or name == "col_hand_base_link":
                    continue
                mesh_name = geom.meshname
                if skip_metacarpals and "metacarpals" in mesh_name:
                    continue
                if mesh_name in skip_prefixes or any(mesh_name.startswith(p) for p in skip_prefixes):
                    continue
                vertices = _stl_vertices(directory / f"{mesh_name}.STL")
                pos, quat, radius, half, length = _fit_capsule(vertices)
                props = {
                    "contype": int(geom.contype),
                    "conaffinity": int(geom.conaffinity),
                    "condim": int(geom.condim),
                    "priority": int(geom.priority),
                    "friction": np.asarray(geom.friction, dtype=float).copy(),
                    "solref": np.asarray(geom.solref, dtype=float).copy(),
                    "solimp": np.asarray(geom.solimp, dtype=float).copy(),
                    "rgba": np.asarray(geom.rgba, dtype=float).copy(),
                    "group": int(geom.group),
                    "margin": float(geom.margin),
                    "gap": float(geom.gap),
                }
                spec.delete(geom)
                new_geom = body.add_geom()
                new_geom.name = name
                new_geom.type = mujoco.mjtGeom.mjGEOM_CAPSULE
                new_geom.size = np.array([radius, half, 0.0])
                new_geom.pos = pos
                new_geom.quat = quat
                for key, value in props.items():
                    setattr(new_geom, key, value)
                fitted.append({
                    "name": name,
                    "mesh": mesh_name,
                    "radius_m": float(radius),
                    "half_length_m": float(half),
                    "length_m": float(length),
                })
        return spec

    entity.spec_fn = capsule_spec
    return {"enabled": True, "mesh_dir": str(directory), "geoms": fitted}


def clip_frame_count(clips_root: str, clip_id: str) -> int:
    path = Path(clips_root) / f"{clip_id}.npz"
    with np.load(path, allow_pickle=False) as data:
        return int(data["reference_qpos"].shape[0])


def wrap_hand_mass_scale(cfg, scale: float) -> None:
    if scale <= 0:
        raise ValueError("hand mass scale must be positive")
    entity = cfg.scene.entities["robot"]
    original = entity.spec_fn

    def scaled_spec():
        spec = original()
        for body in spec.bodies:
            if body.name == "world":
                continue
            body.mass = float(body.mass) * scale
            body.inertia = np.asarray(body.inertia, dtype=float) * scale
        return spec

    entity.spec_fn = scaled_spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip-id", default="05_multi_axis_two_rotations/clip_001")
    parser.add_argument("--clips-root", default=str(CLIPS_ROOT / "clips"))
    parser.add_argument("--policy-onnx", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--hold-s", type=float, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--label", default=None)
    # Ablation overrides (all default to the current task configuration).
    parser.add_argument("--residual-clip", nargs=2, type=float, default=None)
    parser.add_argument("--no-residual-clip", action="store_true")
    parser.add_argument("--action-scale", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--mimic-solref", type=float, default=None)
    parser.add_argument("--physics-dt", type=float, default=None)
    parser.add_argument("--pen-mass", type=float, default=None)
    parser.add_argument("--kp-scale", type=float, default=None)
    parser.add_argument("--kv-scale", type=float, default=None)
    parser.add_argument("--impratio", type=float, default=None)
    parser.add_argument("--cone", choices=("pyramidal", "elliptic"), default=None)
    parser.add_argument("--hand-mass-scale", type=float, default=None)
    parser.add_argument("--capsule-proxy", action="store_true")
    parser.add_argument("--capsule-skip-metacarpals", action="store_true")
    parser.add_argument("--disable-refsafe", action="store_true")
    parser.add_argument("--zero-gravity", action="store_true")
    parser.add_argument("--training-obs", action="store_true")
    parser.add_argument("--action-mask-prob", type=float, default=0.0)
    parser.add_argument("--start-frame", type=int, default=None,
                        help="Reset reference/state at this clip frame instead of frame 0")
    parser.add_argument("--reset-pose", type=Path, default=None,
                        help="JSON or replay .npz snapshot overriding initial actual pose")
    parser.add_argument("--reset-pose-frame", type=int, default=0,
                        help="Frame index when --reset-pose is a replay .npz")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    recipe_path = args.output.with_suffix(".recipe.json")
    recipe_path.write_text(json.dumps(
        {"schema": "wuji_pen_spin_recipe:1", "clips": [args.clip_id]}, indent=2
    ) + "\n")
    trajectory_length = clip_frame_count(args.clips_root, args.clip_id)
    if args.start_frame is not None and not 0 <= args.start_frame < trajectory_length:
        raise SystemExit(
            f"--start-frame {args.start_frame} outside 0..{trajectory_length - 1}"
        )
    reset_pose = (
        load_reset_pose(args.reset_pose, args.reset_pose_frame)
        if args.reset_pose is not None else None
    )

    kwargs = dict(
        play=not args.training_obs,
        recipe_path=str(recipe_path),
        clips_root=args.clips_root,
    )
    if args.mimic_solref is not None:
        kwargs["mimic_solref_s"] = args.mimic_solref
    if args.physics_dt is not None:
        kwargs["physics_dt"] = args.physics_dt
    if args.pen_mass is not None:
        kwargs["pen_mass_kg"] = args.pen_mass
    if args.kp_scale is not None:
        kwargs["kp_scale"] = args.kp_scale
    if args.kv_scale is not None:
        kwargs["kv_scale"] = args.kv_scale
    if args.impratio is not None:
        kwargs["impratio"] = args.impratio
    cfg = l20_pen_spin_train_env_cfg(**kwargs)
    cfg.seed = 7
    cfg.auto_reset = False
    if args.training_obs:
        # Isolate observation corruption / joint noise / action mask from the
        # training configuration while keeping the play rollout protocol
        # (single env, uniform single clip, fixed 1 s hold, no position/orientation
        # termination, no startup DR events).
        cfg.scene.num_envs = 1
        motion_cfg = cfg.commands["motion"]
        motion_cfg.trajectory_sampling_mode = "uniform"
        motion_cfg.first_frame_hold_prob = 1.0
        hold_default = args.hold_s if args.hold_s is not None else 1.0
        motion_cfg.first_frame_hold_s = (hold_default, hold_default)
        cfg.events = {"reset_to_reference_state": cfg.events["reset_to_reference_state"]}
        cfg.terminations.pop("object_position_error", None)
        cfg.terminations.pop("object_orientation_error", None)
        act = cfg.actions["joint_pos"]
        act.mask_prob = float(args.action_mask_prob)
        act.mask_curriculum_term = None
        act.mask_duration_max = 5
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

    action_cfg = cfg.actions["joint_pos"]
    if args.residual_clip is not None:
        action_cfg.residual_clip = (float(args.residual_clip[0]), float(args.residual_clip[1]))
    if args.no_residual_clip:
        action_cfg.residual_clip = None
    if args.action_scale is not None:
        action_cfg.scale = float(args.action_scale)
    if args.alpha is not None:
        action_cfg.alpha = float(args.alpha)
    if args.cone is not None:
        cfg.sim.mujoco.cone = "elliptic" if args.cone == "elliptic" else "pyramidal"
    if args.disable_refsafe:
        cfg.sim.mujoco.disableflags = tuple(cfg.sim.mujoco.disableflags) + ("refsafe",)
    if args.zero_gravity:
        cfg.sim.mujoco.gravity = (0.0, 0.0, 0.0)
    capsule_info = {"enabled": False}
    if args.hand_mass_scale is not None:
        wrap_hand_mass_scale(cfg, float(args.hand_mass_scale))
    if args.capsule_proxy:
        capsule_info = wrap_capsule_proxy(
            cfg, skip_metacarpals=args.capsule_skip_metacarpals
        )
    clip_hi = (
        None
        if action_cfg.residual_clip is None
        else float(max(abs(action_cfg.residual_clip[0]), abs(action_cfg.residual_clip[1])))
    )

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
            "label": args.label,
            "clip_id": args.clip_id,
            "mode": "policy" if args.policy_onnx else "zero_residual",
            "policy_onnx": str(args.policy_onnx) if args.policy_onnx else None,
            "trajectory_length": trajectory_length,
            "hold_s": hold_s,
            "hold_steps": hold_steps,
            "action_class": type(action_term).__name__,
            "action_dim": action_dim,
            "action_scale": float(action_term._scale),
            "residual_clip": list(action_cfg.residual_clip) if action_cfg.residual_clip is not None else None,
            "action_alpha": float(action_cfg.alpha),
            "action_mask_prob": float(action_cfg.mask_prob),
            "physics_dt_s": float(model.opt.timestep),
            "control_dt_s": float(env.step_dt),
            "impratio": float(model.opt.impratio),
            "cone": int(model.opt.cone),
            "mimic_solref_s": float(model.eq_solref[0, 0]),
            "pen_mass_kg": float(model.body("object/cube").mass[0]),
            "hand_mass_kg_total": float(np.asarray(model.body_mass).sum()),
            "hand_mass_scale": args.hand_mass_scale,
            "capsule_proxy": capsule_info,
            "training_obs": bool(args.training_obs),
            "action_mask_prob_requested": (
                float(args.action_mask_prob) if args.training_obs else 0.0
            ),
            "start_frame": args.start_frame,
            "reset_pose": str(args.reset_pose) if args.reset_pose is not None else None,
            "reset_pose_frame": args.reset_pose_frame,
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
        stopped_after_step = None
        stop_reason = None
        manual_hold = args.start_frame is not None
        for step in range(1, steps + 1):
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
            obs_buf, _, terminated, truncated, _ = env.step(
                torch.as_tensor(raw_action, device=env.device).reshape(1, -1)
            )
            if manual_hold and step < hold_steps:
                motion.time_steps[:] = args.start_frame
                obs_buf = env.observation_manager.compute(update_history=True)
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
                "terminated": bool(bool(terminated[0])),
                "time_out": bool(bool(truncated[0])),
            })
            if bool(terminated[0]) or bool(truncated[0]):
                stopped_after_step = step
                stop_reason = "terminated" if bool(terminated[0]) else "time_out"
                break
        errors = np.asarray([f["pen_error_to_applied_ref_m"] for f in frames])
        processed = np.asarray([f["processed_action_max_abs"] for f in frames])
        raw = np.asarray([f["raw_action_max_abs"] for f in frames])
        gaps = [c["gap_m"] for f in frames for c in f["hand_pen_contacts"]]
        deepest = None
        for f in frames:
            for c in f["hand_pen_contacts"]:
                if deepest is None or c["gap_m"] < deepest["gap_m"]:
                    deepest = {
                        "step": f["step"],
                        "applied_frame": f["applied_frame"],
                        "gap_m": c["gap_m"],
                        "geoms": c["geoms"],
                    }
        segment_counts: dict[str, int] = {}
        for f in frames:
            for segment in f["contact_segments"]:
                segment_counts[segment] = segment_counts.get(segment, 0) + 1
        error_at = {}
        for wanted in (1, 13, 25, 50, 75, 100, 150):
            match = [f for f in frames if f["step"] == wanted]
            if match:
                error_at[str(wanted)] = float(match[0]["pen_error_to_applied_ref_m"])
        if frames:
            error_at["last"] = float(errors[-1])
        first150 = errors[:150]
        hold_errors = errors[:49] if len(errors) >= 49 else errors
        over50 = errors > 0.05
        max_err_frame = frames[int(np.argmax(errors))]["applied_frame"]
        first_over50_frame = (
            int(frames[int(np.argmax(over50))]["applied_frame"]) if over50.any() else None
        )
        window_defs = {
            "frames_0_100": (0, 100),
            "frames_101_250": (101, 250),
            "frames_251_500": (251, 500),
            "frames_501_plus": (501, 10**9),
        }
        error_windows = {}
        for name, (lo, hi) in window_defs.items():
            sel = [
                f["pen_error_to_applied_ref_m"]
                for f in frames
                if lo <= f["applied_frame"] <= hi
            ]
            if sel:
                sel_arr = np.asarray(sel)
                error_windows[name] = {
                    "mean_mm": float(sel_arr.mean() * 1000.0),
                    "max_mm": float(sel_arr.max() * 1000.0),
                    "p95_mm": float(np.percentile(sel_arr, 95) * 1000.0),
                }
        summary = {
            "config": config,
            "reset": reset,
            "requested_steps": steps,
            "steps_run": len(frames),
            "stopped_after_step": stopped_after_step,
            "stop_reason": stop_reason,
            "first_applied_frame": int(frames[0]["applied_frame"]) if frames else None,
            "last_applied_frame": int(frames[-1]["applied_frame"]) if frames else None,
            "distinct_applied_frames": len({f["applied_frame"] for f in frames}),
            "max_pen_error_to_applied_ref_m": float(errors.max()),
            "p95_pen_error_to_applied_ref_m": float(np.percentile(errors, 95)),
            "mean_pen_error_to_applied_ref_m": float(errors.mean()),
            "median_pen_error_to_applied_ref_m": float(np.median(errors)),
            "final_pen_error_to_applied_ref_m": float(errors[-1]),
            "pen_error_mm_at_step": {k: v * 1000.0 for k, v in error_at.items()},
            "first_150_max_mm": float(first150.max() * 1000.0),
            "first_150_p95_mm": float(np.percentile(first150, 95) * 1000.0),
            "first_150_mean_mm": float(first150.mean() * 1000.0),
            "hold_mean_mm": float(hold_errors.mean() * 1000.0),
            "hold_max_mm": float(hold_errors.max() * 1000.0),
            "max_error_applied_frame": int(max_err_frame),
            "first_applied_frame_over_50mm": first_over50_frame,
            "frames_over_50mm_count": int(over50.sum()),
            "no_contact_steps": int(sum(1 for f in frames if not f["hand_pen_contacts"])),
            "error_windows": error_windows,
            "min_hand_pen_gap_m": float(min(gaps)) if gaps else None,
            "deepest_gap": min(gaps) if gaps else None,
            "deepest_gap_frame": deepest,
            "frames_with_hand_pen_contact": int(sum(bool(f["hand_pen_contacts"]) for f in frames)),
            "contact_segment_frame_counts": segment_counts,
            "max_raw_action_abs": float(raw.max()),
            "max_processed_action_abs": float(processed.max()),
            "mean_processed_action_abs": float(processed.mean()),
            "processed_saturation_share": (
                float(np.mean(processed >= clip_hi - 1e-3)) if clip_hi is not None else None
            ),
            "processed_near_clip_share": (
                float(np.mean(processed >= 0.92 * clip_hi)) if clip_hi is not None else None
            ),
            "max_mimic_residual_rad": max(f["mimic_residual_rad"] for f in frames),
            "mean_mimic_residual_rad": float(np.mean([f["mimic_residual_rad"] for f in frames])),
            "first_frame_contact_segments": frames[0]["contact_segments"] if frames else [],
        }
        payload = {"summary": summary}
        if not args.summary_only:
            payload["frames"] = frames
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
        print(json.dumps({
            "clip_id": args.clip_id,
            "label": args.label,
            "max_mm": summary["max_pen_error_to_applied_ref_m"] * 1000,
            "p95_mm": summary["p95_pen_error_to_applied_ref_m"] * 1000,
            "mean_mm": summary["mean_pen_error_to_applied_ref_m"] * 1000,
            "min_gap_mm": None if summary["min_hand_pen_gap_m"] is None else summary["min_hand_pen_gap_m"] * 1000,
            "contact_frames": summary["frames_with_hand_pen_contact"],
            "steps_run": summary["steps_run"],
            "stop": summary["stop_reason"],
            "sat_share": summary["processed_saturation_share"],
            "mimic_max": summary["max_mimic_residual_rad"],
        }, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
