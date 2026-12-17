"""Read three P5 windows; audit peak contacts, source acceleration and pen geometry."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/p5_l20_clip"
MJLAB_PEN_XML = ROOT.parent / "wuji-mjlab/src/wuji_mjlab/assets/objects/aruco_pen250/xmls/pen_tracking.xml"
CASES = (
    ("04_stable_grasp_rotation", "clip_001", "replay_04_001.json"),
    ("04_stable_grasp_rotation", "clip_002", "replay_04_002.json"),
    ("05_multi_axis_two_rotations", "clip_001", "replay_05_001.json"),
)


def hand_segment(contact):
    return next(n.removeprefix("robot/col_") for n in contact["geoms"] if n.startswith("robot/"))


def geom_check(group):
    source = json.loads(
        (ROOT / "data/toporetarget-assets/pen_spin/rawdata" / group / "assets/pen250/collision.json").read_text()
    )
    geoms = source["geoms"]
    xml = ET.parse(MJLAB_PEN_XML).getroot()
    body = xml.find("worldbody/body")
    mujoco_geoms = {g.attrib["name"]: g.attrib for g in body.findall("geom")}
    radius, half, _ = geoms[0]["size"]
    shaft = mujoco_geoms["cube"]
    fromto = np.fromstring(shaft["fromto"], sep=" ").reshape(2, 3)
    r = Rotation.from_quat(
        np.asarray(json.loads((OUT / "contract.json").read_text())["source_to_mjlab_quat_wxyz"])[[1, 2, 3, 0]]
    ).as_matrix()
    axis = (fromto[1] - fromto[0]) / np.linalg.norm(fromto[1] - fromto[0])
    boxes = []
    for side, name in ((-1, "A_bottom"), (1, "A_top")):
        src = geoms[1 if side < 0 else 2]
        mj = mujoco_geoms[name]
        center = r @ np.fromstring(mj["pos"], sep=" ")
        mj_box_quat = np.fromstring(mj["quat"], sep=" ")
        long_axis = r @ Rotation.from_quat(mj_box_quat[[1, 2, 3, 0]]).apply([0, 0, 1])
        boxes.append(
            {
                "name": name,
                "center_error_m": float(np.linalg.norm(center - np.asarray(src["pos"]))),
                "size_error_m": float(np.max(np.abs(np.fromstring(mj["size"], sep=" ") - np.asarray(src["size"])))),
                "long_axis_alignment": float(abs(np.dot(long_axis, [0, 0, 1]))),
            }
        )
    return {
        "shaft_radius_error_m": abs(float(shaft["size"]) - radius),
        "shaft_half_length_error_m": abs(np.linalg.norm(fromto[1] - fromto[0]) / 2 - half),
        "shaft_axis_alignment": float(abs(np.dot(r @ axis, np.array([0, 0, 1])))),
        "box_checks": boxes,
    }


def analyze_case(group, clip, filename):
    frames = json.loads((OUT / filename).read_text())["frames"]
    with np.load(OUT / "clips" / group / f"{clip}.npz", allow_pickle=False) as d:
        pose = np.asarray(d["object_pose_w"][: len(frames) + 1], np.float64)
        joints = np.asarray(d["reference_qpos"][: len(frames) + 1], np.float64)
    dt = 0.02
    velocity = np.gradient(pose[:, :3], dt, axis=0)
    acceleration = np.gradient(velocity, dt, axis=0)
    rotations = Rotation.from_quat(pose[:, [4, 5, 6, 3]])
    increments = (rotations[1:] * rotations[:-1].inv()).as_rotvec() / dt
    angular_vel = np.vstack((increments, increments[-1]))
    angular_acc = np.gradient(angular_vel, dt, axis=0)
    joint_speed = np.gradient(joints, dt, axis=0)
    error = max(frames, key=lambda f: f["pen_error_to_applied_ref_m"])
    penetration = min(frames, key=lambda f: min((c["gap_m"] for c in f["hand_pen_contacts"]), default=1))
    force = max(frames, key=lambda f: max((c["normal_force_N"] or 0 for c in f["hand_pen_contacts"]), default=0))
    counts = Counter(hand_segment(c) for frame in frames for c in frame["hand_pen_contacts"])
    first = {
        segment: next(f["step"] for f in frames if any(hand_segment(c) == segment for c in f["hand_pen_contacts"]))
        for segment in counts
    }

    def peak(frame):
        i = frame["step"] - 1
        nearby = {}
        for j in range(max(0, i - 3), min(len(frames), i + 4)):
            nearby[str(j + 1)] = sorted({hand_segment(c) for c in frames[j]["hand_pen_contacts"]})
        return {
            "step": frame["step"],
            "pen_error_mm": frame["pen_error_to_applied_ref_m"] * 1000,
            "source_linear_speed_mps": float(np.linalg.norm(velocity[i])),
            "source_linear_accel_mps2": float(np.linalg.norm(acceleration[i])),
            "source_angular_speed_radps": float(np.linalg.norm(angular_vel[i])),
            "source_angular_accel_radps2": float(np.linalg.norm(angular_acc[i])),
            "source_max_joint_speed_radps": float(np.abs(joint_speed[i]).max()),
            "contacts": frame["hand_pen_contacts"],
            "nearby_segments": nearby,
        }

    return {
        "clip_id": f"{group}/{clip}",
        "pen_geometry": geom_check(group),
        "source_max_linear_accel_mps2": float(np.linalg.norm(acceleration, axis=1).max()),
        "source_max_angular_accel_radps2": float(np.linalg.norm(angular_acc, axis=1).max()),
        "source_max_joint_speed_radps": float(np.abs(joint_speed).max()),
        "contact_segment_counts": counts,
        "first_contact_step": first,
        "peak_pen_error": peak(error),
        "peak_penetration": peak(penetration),
        "peak_contact_force": peak(force),
    }


if __name__ == "__main__":
    result = {"cases": [analyze_case(*case) for case in CASES]}
    path = OUT / "peak_analysis.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    for case in result["cases"]:
        print(
            case["clip_id"],
            "error",
            case["peak_pen_error"]["step"],
            "penetration",
            case["peak_penetration"]["step"],
            "force",
            case["peak_contact_force"]["step"],
        )
