"""Compute pen-center orbital rates around L20 palm/fingertips and labeled pen-end directions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
HAND_XML = ROOT / "linkerhand_l20/left/linkerhand_l20_left_solver_hand.xml"
OUT = ROOT / "output/p5_l20_clip"
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
PALM_LINKS = ("index_metacarpals", "middle_metacarpals", "ring_metacarpals", "pinky_metacarpals")
MIN_RADIUS_M = 0.010


def fk_setup(joint_names):
    spec = mujoco.MjSpec.from_file(str(HAND_XML))
    hand = spec.worldbody.bodies[0]
    hand.pos = np.zeros(3)
    hand.add_freejoint(name="hand_root_free")
    model = spec.compile()
    data = mujoco.MjData(model)
    free_adr = int(model.joint("hand_root_free").qposadr[0])
    joint_adrs = [int(model.joint(name).qposadr[0]) for name in joint_names]
    palm_ids = [int(model.body(name).id) for name in PALM_LINKS]
    tip_ids = [int(model.site(name + "_tip").id) for name in FINGERS]
    return model, data, free_adr, joint_adrs, palm_ids, tip_ids


def anchors(model, data, free_adr, joint_adrs, palm_ids, tip_ids, hand_pose, q):
    data.qpos[free_adr:free_adr + 7] = hand_pose
    data.qpos[joint_adrs] = q
    mujoco.mj_forward(model, data)
    values = {"palm": data.xpos[palm_ids].mean(axis=0).copy()}
    values.update({name: data.site_xpos[id_].copy() for name, id_ in zip(FINGERS, tip_ids, strict=True)})
    return values


def orbit_rate(pen_pose, hand_pose, anchor, dt):
    """Signed rate around hand-root +X, in hand-root coordinates; + is right-hand rule."""
    root_rotation = Rotation.from_quat(hand_pose[:, [4, 5, 6, 3]])
    local = root_rotation.inv().apply(pen_pose[:, :3] - anchor)
    planar = local[:, 1:3]  # root +Y,+Z plane; normal is root +X
    radius = np.linalg.norm(planar, axis=1)
    cross = planar[:-1, 0] * planar[1:, 1] - planar[:-1, 1] * planar[1:, 0]
    dot = np.einsum("ij,ij->i", planar[:-1], planar[1:])
    rate = np.arctan2(cross, dot) / dt
    valid = (radius[:-1] >= MIN_RADIUS_M) & (radius[1:] >= MIN_RADIUS_M)
    return np.where(valid, rate, np.nan), radius


def end_markers(pen_pose, hand_pose):
    pen_rot = Rotation.from_quat(pen_pose[:, [4, 5, 6, 3]])
    hand_rot = Rotation.from_quat(hand_pose[:, [4, 5, 6, 3]])
    axis_world = pen_rot.apply([1.0, 0.0, 0.0])
    radial_world = pen_rot.apply([0.0, 1.0, 0.0])
    axis_palm = hand_rot.inv().apply(axis_world)
    radial_palm = hand_rot.inv().apply(radial_world)
    top = pen_pose[:, :3] + 0.107 * axis_world
    bottom = pen_pose[:, :3] - 0.107 * axis_world
    top_outer = pen_pose[:, :3] + 0.125 * axis_world
    bottom_outer = pen_pose[:, :3] - 0.125 * axis_world
    heading = np.arctan2(axis_palm[:, 1], axis_palm[:, 2])
    heading[np.linalg.norm(axis_palm[:, 1:3], axis=1) < 0.05] = np.nan
    return {"axis_world": axis_world, "axis_palm": axis_palm,
            "radial_y_palm": radial_palm, "A_top_w": top, "A_bottom_w": bottom,
            "A_top_outer_w": top_outer, "A_bottom_outer_w": bottom_outer,
            "top_heading_rad": heading,
            "top_elevation_rad": np.arctan2(axis_palm[:, 0], np.linalg.norm(axis_palm[:, 1:3], axis=1))}


def first_runs(mask, minimum=5):
    runs = []
    start = None
    for step, active in enumerate(mask, 1):
        if active and start is None:
            start = step
        if not active and start is not None:
            if step - start >= minimum:
                runs.append([start, step - 1])
            start = None
    if start is not None and len(mask) + 1 - start >= minimum:
        runs.append([start, len(mask)])
    return runs


def finite_list(values):
    array = np.asarray(values)
    return [None if not np.isfinite(x) else float(x) for x in array]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.trajectory, allow_pickle=False) as trajectory:
        clip_id = str(trajectory["clip_id"].item())
        frame_ids = np.asarray(trajectory["frame_ids"], dtype=int)
        q_actual = np.asarray(trajectory["joint_pos"], dtype=float)
        hand_pose = np.asarray(trajectory["hand_pose_w"], dtype=float)
        actual = np.asarray(trajectory["pen_actual_pose_w"], dtype=float)
        reference = np.asarray(trajectory["pen_reference_pose_w"], dtype=float)
        dt = float(trajectory["frame_dt"].item())
    with np.load(OUT / "clips" / (clip_id + ".npz"), allow_pickle=False) as clip:
        q_reference = np.asarray(clip["reference_qpos"], dtype=float)[frame_ids]
    joint_names = json.loads((OUT / "contract.json").read_text())["joint_names"]
    if q_actual.shape != q_reference.shape or q_actual.shape[1] != len(joint_names):
        raise ValueError("Saved and reference joint contracts differ")
    model, data, free_adr, joint_adrs, palm_ids, tip_ids = fk_setup(joint_names)
    anchors_actual = {name: [] for name in ("palm", *FINGERS)}
    anchors_reference = {name: [] for name in ("palm", *FINGERS)}
    for pose, qa, qr in zip(hand_pose, q_actual, q_reference, strict=True):
        for target, q in ((anchors_actual, qa), (anchors_reference, qr)):
            points = anchors(model, data, free_adr, joint_adrs, palm_ids, tip_ids, pose, q)
            for name, value in points.items():
                target[name].append(value)
    marker_actual = end_markers(actual, hand_pose)
    marker_reference = end_markers(reference, hand_pose)
    axis_dot = np.einsum("ij,ij->i", marker_actual["axis_world"], marker_reference["axis_world"])
    orbit = {}
    summary = {}
    for name in ("palm", *FINGERS):
        aa = np.stack(anchors_actual[name])
        ar = np.stack(anchors_reference[name])
        wa, ra = orbit_rate(actual, hand_pose, aa, dt)
        wr, rr = orbit_rate(reference, hand_pose, ar, dt)
        common = np.isfinite(wa) & np.isfinite(wr)
        opposite = common & (wa * wr < 0) & (np.abs(wa) > 0.2) & (np.abs(wr) > 0.2)
        orbit[name] = {"actual_radps": finite_list(wa), "reference_radps": finite_list(wr),
                       "actual_radius_m": ra.tolist(), "reference_radius_m": rr.tolist(),
                       "actual_anchor_w": aa.tolist(), "reference_anchor_w": ar.tolist()}
        summary[name] = {"valid_steps": int(np.count_nonzero(common)),
                         "opposite_steps": int(np.count_nonzero(opposite)),
                         "first_opposite_step": int(np.flatnonzero(opposite)[0] + 1) if opposite.any() else None,
                         "opposite_runs_5plus": first_runs(opposite),
                         "actual_net_orbit_deg": float(np.sum(wa[common]) * dt * 180 / np.pi),
                         "reference_net_orbit_deg": float(np.sum(wr[common]) * dt * 180 / np.pi)}
    result = {"clip_id": clip_id, "dt_s": dt, "frames": len(frame_ids),
              "definition": {"anchor_palm": "mean FK centers of index/middle/ring/pinky metacarpals",
                             "finger_anchors": "actual/reference FK *_tip sites from actual/reference 21-joint states",
                             "orbital_axis": "hand_base_link local +X; signed orbit in its YZ plane",
                             "minimum_projected_radius_m": MIN_RADIUS_M,
                             "A_top_local_x_m": 0.107, "A_bottom_local_x_m": -0.107,
                             "outer_cap_face_local_x_m": [0.125, -0.125],
                             "radial_y": "virtual pen local +Y orientation; physical cap artwork registration unverified"},
              "summary": summary, "axis_dot_actual_reference": axis_dot.tolist(),
              "first_opposite_end_axis_frame": int(np.flatnonzero(axis_dot < 0)[0]) if np.any(axis_dot < 0) else None,
              "markers": {state: {k: finite_list(v) if v.ndim == 1 else v.tolist() for k, v in values.items()}
                          for state, values in (("actual", marker_actual), ("reference", marker_reference))},
              "orbit": orbit}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(clip_id, json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
