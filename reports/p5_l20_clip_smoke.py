"""Build one L20 pen-spin clip and check a headless MJLab Scene reset.

Run with wuji-mjlab's pixi Python; no viewer, rollout, or training is started.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from mjlab.entity import EntityCfg
from mjlab.scene import Scene, SceneCfg
from wuji_mjlab.assets.objects.aruco_pen250 import get_pen_cfg
from wuji_mjlab.tasks.pen_spin.mdp.commands import SingleHandTrackingReader
from wuji_mjlab.tasks.pen_spin.tooling.recipe import resolve_recipe

ROOT = Path(__file__).resolve().parents[1]
GROUP = "04_stable_grasp_rotation"
CLIP = "clip_001"
HAND_XML = ROOT / "linkerhand_l20/left/linkerhand_l20_left_solver_hand.xml"
OUT = ROOT / "output/p5_l20_clip"
CATALOG = OUT / "clips"


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def build_clip(group: str = GROUP, clip: str = CLIP) -> tuple[Path, tuple[str, ...], tuple[str, ...], np.ndarray]:
    result = ROOT / "output/pen_spin_groups/full_results" / group / f"{clip}_l20_left_diagnostics.npz"
    with np.load(result, allow_pickle=False) as d:
        object_names = d["object_names"].tolist()
        assert str(d["hand_side"]) == "left" and len(object_names) == 1
        object_name = object_names[0]
        assert float(d["source_fps"][0]) == 50.0
        joints = tuple(d["joint_names"].tolist())
        links = tuple(d["link_names"].tolist())
        q = np.asarray(d["reference_qpos"], np.float64)
        wrist = np.asarray(d["wrist_pose_w"], np.float64)
        obj = np.asarray(d["object_pose_w"][:, 0], np.float64)
        pos = np.asarray(d["link_pos_w"], np.float64)
    assert q.ndim == 2 and q.shape[1] == 21 and len(q) >= 2
    assert pos.shape == (len(q), 22, 3)
    assert links[0] == "hand_base_link" and np.isfinite(q).all()
    for distal, driver, ratio in ((4, 3, 1.1619), (8, 7, 0.8917), (12, 11, 0.8917), (16, 15, 0.8917), (20, 19, 0.8917)):
        assert np.max(np.abs(q[:, distal] - ratio * q[:, driver])) < 1e-5
    assert np.max(np.abs(pos[:, 0] - wrist[:, :3])) < 1e-6
    source = ROOT / "data/toporetarget-assets/pen_spin/rawdata" / group / "assets" / object_name / "asset.json"
    metadata = json.loads(source.read_text())
    if "source_to_capture_rotation" in metadata:
        rotation = np.asarray(metadata["source_to_capture_rotation"], np.float64)
    else:
        # Legacy `pen` capture asset (groups 01-03) is stored directly in the
        # wuji-mjlab +X pen tracking frame (shaft along +X, origin at centre),
        # so its asset.json has no frame rotation. Keep identity explicitly.
        assert object_name == "pen", f"missing source_to_capture_rotation for {object_name}"
        rotation = np.eye(3)
    assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-9)
    assert np.isclose(np.linalg.det(rotation), 1.0)
    q_source_to_mjlab = np.zeros(4)
    mujoco.mju_mat2Quat(q_source_to_mjlab, rotation.ravel())
    obj[:, 3:] = quat_mul(obj[:, 3:], q_source_to_mjlab)
    arrays = {
        "reference_qpos": q.astype(np.float32),
        "wrist_pose_w": wrist.astype(np.float32),
        "object_pose_w": obj.astype(np.float32),
        "link_pos_w": pos.astype(np.float32),
    }
    group_dir = CATALOG / group
    group_dir.mkdir(parents=True, exist_ok=True)
    path = group_dir / f"{clip}.npz"
    np.savez(path, **arrays)
    index_path = group_dir / "index.json"
    entries = json.loads(index_path.read_text())["clips"] if index_path.exists() else []
    entries = [entry for entry in entries if entry["clip_id"] != clip]
    entries.append({"clip_id": clip, "file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    entries.sort(key=lambda entry: entry["clip_id"])
    index = {
        "schema": "wuji_pen_spin_clips:1",
        "group_id": group,
        "group_name": "L20 left P5 smoke",
        "frame_dt": 0.02,
        "clip_count": len(entries),
        "clips": entries,
    }
    index_path.write_text(json.dumps(index, indent=2) + "\n")
    recipe = {"schema": "wuji_pen_spin_recipe:1", "clips": [f"{group}/{clip}"]}
    recipe_name = "recipe.json" if (group, clip) == (GROUP, CLIP) else f"recipe_{group}_{clip}.json"
    (OUT / recipe_name).write_text(json.dumps(recipe, indent=2) + "\n")
    contract = {
        "joint_names": joints,
        "link_names": links,
        "active_joint_names": [joints[i] for i in range(21) if i not in (4, 8, 12, 16, 20)],
    }
    contract_path = OUT / "contract.json"
    if contract_path.exists():
        existing = json.loads(contract_path.read_text())
        for key, value in contract.items():
            if existing.get(key) != json.loads(json.dumps(value)):
                raise ValueError("Clip joint/link/frame contract differs from the existing L20 catalog")
    else:
        contract_path.write_text(
            json.dumps(
                {
                    **contract,
                    "source_to_mjlab_quat_wxyz": q_source_to_mjlab.tolist(),
                },
                indent=2,
            )
            + "\n"
        )
    print(
        f"[convert] {group}/{clip}: object={object_name} frames={len(q)} "
        f"source_to_mjlab_quat_wxyz={q_source_to_mjlab.round(8).tolist()}",
        flush=True,
    )
    return path, joints, links, q_source_to_mjlab


def smoke(joints: tuple[str, ...], links: tuple[str, ...]) -> dict:
    resolved = resolve_recipe(OUT / "recipe.json", clips_root=CATALOG, verify_clip_hashes=True)
    (clip_set,) = resolved.clip_sets
    data = SingleHandTrackingReader(clip_set, device="cpu", joint_count=21, link_count=22).read()
    assert data["trajectory_lengths"].tolist() == [493]

    def hand_spec():
        spec = mujoco.MjSpec.from_file(str(HAND_XML))
        spec.worldbody.bodies[0].add_freejoint()
        return spec

    scene = Scene(
        SceneCfg(num_envs=1, entities={"robot": EntityCfg(spec_fn=hand_spec), "object": get_pen_cfg(0.0255)}),
        device="cpu",
    )
    model = scene.compile()
    sim = mujoco.MjData(model)
    # The root free joint is the palm itself; use the reader's world pose directly.
    wrist = data["wrist_pose_w"][0].numpy().astype(np.float64)
    obj_local = data["object_pose"][0].numpy().astype(np.float64)
    obj_world = np.empty(7)
    mujoco.mju_mulPose(obj_world[:3], obj_world[3:], wrist[:3], wrist[3:], obj_local[:3], obj_local[3:])
    free_roots = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    assert len(free_roots) == 2 and model.nu == 16
    for j, pose in zip(free_roots, (wrist, obj_world), strict=True):
        adr = model.jnt_qposadr[j]
        sim.qpos[adr : adr + 7] = pose
    for idx, name in enumerate(joints):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "robot/" + name)
        assert jid >= 0
        sim.qpos[model.jnt_qposadr[jid]] = float(data["joint_pos"][0, idx])
    mujoco.mj_forward(model, sim)
    actual = np.stack([sim.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot/" + name)] for name in links])
    expected = data["link_pos"][0].numpy().astype(np.float64)
    # Reader link positions are palm-local; reconstruct world positions.
    world_expected = np.empty_like(expected)
    for i, p in enumerate(expected):
        mujoco.mju_rotVecQuat(world_expected[i], p, wrist[3:])
    world_expected += wrist[:3]
    link_error = np.linalg.norm(actual - world_expected, axis=1)
    obj_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object/cube")
    obj_error = float(np.linalg.norm(sim.xpos[obj_id] - obj_world[:3]))
    obj_quat_error = float(
        min(np.linalg.norm(sim.xquat[obj_id] - obj_world[3:]), np.linalg.norm(sim.xquat[obj_id] + obj_world[3:]))
    )
    assert np.isfinite(sim.qpos).all() and link_error.max() < 2e-5 and obj_error < 1e-6
    assert obj_quat_error < 1e-6
    return {
        "frames": 493,
        "scene_envs": 1,
        "model_nq": model.nq,
        "actuators": model.nu,
        "joint_count": len(joints),
        "link_count": len(links),
        "reset_link_max_error_m": float(link_error.max()),
        "reset_object_pos_error_m": obj_error,
        "reset_object_quat_error": obj_quat_error,
        "reset_object_pose_w": obj_world.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", default=GROUP)
    parser.add_argument("--clip", default=CLIP)
    parser.add_argument("--convert-only", action="store_true")
    args = parser.parse_args()
    _, joints, links, _ = build_clip(args.group, args.clip)
    if not args.convert_only:
        if (args.group, args.clip) != (GROUP, CLIP):
            raise ValueError("scene smoke is defined for the original clip; use --convert-only for extra clips")
        result = smoke(joints, links)
        (OUT / "smoke_result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
