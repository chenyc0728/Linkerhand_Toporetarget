"""MuJoCo playback of saved P5 L20 dynamics, reference pen and source points.

The --dry-run option only compiles and checks frames; it never opens a window.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAND_XML = ROOT / "linkerhand_l20/left/linkerhand_l20_left_solver_hand.xml"
DIAG_ROOT = ROOT / "output/pen_spin_groups/full_results"


def add_pen(spec, name: str, *, mocap: bool, color: tuple[float, ...]):
    body = spec.worldbody.add_body(name=name)
    if mocap:
        body.mocap = True
    else:
        body.add_freejoint(name=f"{name}_free")
    for label, kind, pos, size in (
        ("shaft", mujoco.mjtGeom.mjGEOM_CYLINDER, (0, 0, 0), (0.00745, 0.089, 0)),
        ("bottom", mujoco.mjtGeom.mjGEOM_BOX, (-0.107, 0, 0), (0.009, 0.009, 0.018)),
        ("top", mujoco.mjtGeom.mjGEOM_BOX, (0.107, 0, 0), (0.009, 0.009, 0.018)),
    ):
        geom = body.add_geom(name=f"{name}_{label}")
        geom.type = kind
        geom.pos = pos
        geom.size = size
        geom.quat = (0.7071067811865476, 0, 0.7071067811865476, 0)
        geom.rgba = color
        geom.contype = geom.conaffinity = 0


def add_points(spec, prefix, count, color):
    for i in range(count):
        body = spec.worldbody.add_body(name=f"{prefix}_{i:02d}")
        body.mocap = True
        geom = body.add_geom(name=f"{prefix}_geom_{i:02d}")
        geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
        geom.size = (0.003, 0, 0)
        geom.rgba = color
        geom.contype = geom.conaffinity = 0


def load_source_points(group: str, clip: str, frame_ids: np.ndarray, fixed_pose: np.ndarray):
    path = DIAG_ROOT / group / f"{clip}_l20_left_diagnostics.npz"
    with np.load(path, allow_pickle=False) as d:
        landmarks = np.asarray(d["mediapipe_landmarks_w"], np.float64)[frame_ids]
        solved_palm = np.asarray(d["wrist_pose_w"], np.float64)[frame_ids]
    out = np.empty_like(landmarks)
    for t, (src, old_pose, new_pose) in enumerate(zip(landmarks, solved_palm, fixed_pose, strict=True)):
        old_inv = old_pose[3:] * [1, -1, -1, -1]
        for i, p in enumerate(src):
            local = np.empty(3)
            mujoco.mju_rotVecQuat(local, p - old_pose[:3], old_inv)
            mujoco.mju_rotVecQuat(out[t, i], local, new_pose[3:])
            out[t, i] += new_pose[:3]
    return out


def build_model():
    spec = mujoco.MjSpec.from_file(str(HAND_XML))
    hand = spec.worldbody.bodies[0]
    hand.pos = np.zeros(3)
    hand.add_freejoint(name="hand_root_free")
    add_pen(spec, "pen_actual", mocap=False, color=(0.88, 0.66, 0.27, 1))
    add_pen(spec, "pen_reference", mocap=True, color=(0.25, 0.9, 0.95, 0.28))
    add_points(spec, "reference_link", 22, (0.96, 0.72, 0.1, 0.75))
    add_points(spec, "source_mano", 21, (0.2, 0.4, 1, 0.9))
    model = spec.compile()
    model.vis.headlight.ambient[:] = (1, 1, 1)
    return model, mujoco.MjData(model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trajectory", type=Path, required=True, help="Saved .npz from p5_l20_dynamics_audit --save-trajectory"
    )
    parser.add_argument("--start", type=int, default=0, help="First saved frame; 0 is post-reset")
    parser.add_argument("--end", type=int, help="Last saved frame inclusive; default: start (freeze)")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--loop", action="store_true", help="Repeat selected range; otherwise hold its last frame")
    parser.add_argument("--hide-source", action="store_true")
    parser.add_argument("--hide-reference-links", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.speed <= 0:
        parser.error("--speed must be positive")
    with np.load(args.trajectory, allow_pickle=False) as d:
        arrays = {key: np.asarray(d[key]) for key in d.files if key != "clip_id"}
        group, clip = str(d["clip_id"].item()).split("/")
    n = len(arrays["joint_pos"])
    end = args.start if args.end is None else args.end
    if not 0 <= args.start <= end < n:
        parser.error(f"frame interval must lie within 0..{n - 1}")
    if arrays["joint_pos"].shape != (n, 21) or arrays["reference_link_pos_palm"].shape != (n, 22, 3):
        raise ValueError("saved trajectory shape does not match the L20 contract")
    model, data = build_model()
    source = load_source_points(group, clip, arrays["frame_ids"].astype(int), arrays["hand_pose_w"])
    hand_free = model.joint("hand_root_free").qposadr[0]
    pen_free = model.joint("pen_actual_free").qposadr[0]
    hand_joints = [
        model.joint(name).qposadr[0]
        for name in (
            "thumb_cmc_yaw",
            "thumb_cmc_roll",
            "thumb_cmc_pitch",
            "thumb_mcp",
            "thumb_dip",
            "index_mcp_roll",
            "index_mcp_pitch",
            "index_pip",
            "index_dip",
            "middle_mcp_roll",
            "middle_mcp_pitch",
            "middle_pip",
            "middle_dip",
            "ring_mcp_roll",
            "ring_mcp_pitch",
            "ring_pip",
            "ring_dip",
            "pinky_mcp_roll",
            "pinky_mcp_pitch",
            "pinky_pip",
            "pinky_dip",
        )
    ]
    ghost_id = model.body("pen_reference").mocapid[0]
    link_ids = [model.body(f"reference_link_{i:02d}").mocapid[0] for i in range(22)]
    source_ids = [model.body(f"source_mano_{i:02d}").mocapid[0] for i in range(21)]

    def set_frame(frame):
        hand_pose = arrays["hand_pose_w"][frame].astype(np.float64)
        data.qpos[hand_free : hand_free + 7] = hand_pose
        data.qpos[hand_joints] = arrays["joint_pos"][frame]
        data.qpos[pen_free : pen_free + 7] = arrays["pen_actual_pose_w"][frame]
        data.mocap_pos[ghost_id] = arrays["pen_reference_pose_w"][frame, :3]
        data.mocap_quat[ghost_id] = arrays["pen_reference_pose_w"][frame, 3:]
        for i, local in enumerate(arrays["reference_link_pos_palm"][frame]):
            rotated = np.empty(3)
            mujoco.mju_rotVecQuat(rotated, local.astype(np.float64), hand_pose[3:])
            data.mocap_pos[link_ids[i]] = hand_pose[:3] + rotated
        for i, point in enumerate(source[frame]):
            data.mocap_pos[source_ids[i]] = point
        mujoco.mj_forward(model, data)

    set_frame(args.start)
    if args.hide_source:
        for i in range(21):
            model.geom_rgba[model.geom(f"source_mano_geom_{i:02d}").id, 3] = 0
    if args.hide_reference_links:
        for i in range(22):
            model.geom_rgba[model.geom(f"reference_link_geom_{i:02d}").id, 3] = 0
    clip_path = ROOT / "output/p5_l20_clip/clips" / group / f"{clip}.npz"
    with np.load(clip_path, allow_pickle=False) as clip_data:
        source_frames = len(clip_data["object_pose_w"])
    print(
        f"[loaded] {group}/{clip} saved_frames={n} source_frames={source_frames} "
        f"range={args.start}..{end} nq={model.nq} nmocap={model.nmocap}"
    )
    if n < source_frames:
        print(
            f"[coverage] Dynamics replay contains only source frames 0..{n - 1}; "
            f"the remaining {source_frames - n} source frames have no simulated pen trajectory here."
        )
    print(
        "Actual pen: orange; reference pen: translucent cyan; reference L20 link centers: yellow; "
        "rebased source MANO keypoints: blue."
    )
    if args.dry_run:
        print("[dry-run] frame FK and geometry compilation passed; no viewer opened")
        return
    from mujoco import viewer as mjviewer

    dt = float(arrays["frame_dt"].item()) / args.speed
    with mjviewer.launch_passive(model, data) as viewer:
        frame = args.start
        while viewer.is_running():
            set_frame(frame)
            viewer.sync()
            if frame < end:
                frame += 1
            elif args.loop and args.start != end:
                frame = args.start
            time.sleep(dt)


if __name__ == "__main__":
    main()
