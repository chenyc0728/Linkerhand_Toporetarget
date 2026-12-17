"""Headless substep contact velocity, force-cone, impulse and normal audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from scipy.spatial.transform import Rotation
from wuji_mjlab.tasks.pen_spin.config.linkerhand_l20_left.env_cfgs import l20_pen_spin_env_cfg


def array(value):
    return np.asarray(value).astype(np.float64).copy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--pen-friction-scale", type=float, default=1.0)
    p.add_argument(
        "--cone",
        choices=("pyramidal", "elliptic"),
        default="pyramidal",
        help="Diagnostic solver cone override; Task default is untouched",
    )
    p.add_argument(
        "--pair-friction-scale",
        action="append",
        default=[],
        metavar="SEGMENT=SCALE",
        help="Diagnostic per-contact-pair hand-geom friction multiplier, e.g. ring_distal=1.5",
    )
    p.add_argument(
        "--pen-collision-mesh-segments",
        type=int,
        default=0,
        help="Replace the pen cylinder collision geom with an N-sided convex mesh to enable multicontact",
    )
    args = p.parse_args()
    if not 1 <= args.steps <= 150:
        p.error("--steps must be in 1..150")
    cfg = l20_pen_spin_env_cfg(
        group="05_multi_axis_two_rotations",
        clip="clip_001",
        physics_dt=0.001,
        mimic_solref_s=0.002,
        pen_friction_scale=args.pen_friction_scale,
    )
    cfg.sim.mujoco.cone = args.cone
    pair_friction_scales = {}
    for item in args.pair_friction_scale:
        name, separator, value = item.partition("=")
        if not separator or not name or float(value) <= 0:
            p.error(f"invalid --pair-friction-scale {item!r}; expected SEGMENT=SCALE")
        pair_friction_scales[name.removeprefix("robot/").removeprefix("col_")] = float(value)
    if pair_friction_scales:
        original_spec_fn = cfg.scene.entities["robot"].spec_fn

        def pair_friction_spec():
            spec = original_spec_fn()
            found = set()
            for geom in spec.geoms:
                key = (geom.name or "").removeprefix("robot/").removeprefix("col_")
                if key in pair_friction_scales:
                    friction = np.asarray(geom.friction, dtype=float).copy()
                    friction[0] *= pair_friction_scales[key]
                    geom.friction = friction
                    geom.priority = 1
                    found.add(key)
            missing = set(pair_friction_scales) - found
            if missing:
                raise ValueError(f"Unknown hand geom for pair friction: {sorted(missing)}")
            return spec

        cfg.scene.entities["robot"].spec_fn = pair_friction_spec
    if args.pen_collision_mesh_segments:
        if args.pen_collision_mesh_segments < 8:
            p.error("--pen-collision-mesh-segments must be 0 or at least 8")
        original_object_spec_fn = cfg.scene.entities["object"].spec_fn

        def pen_collision_mesh_spec():
            spec = original_object_spec_fn()
            old = spec.geom("cube")
            radius = float(old.size[0])
            fromto = np.asarray(old.fromto, dtype=float)
            half_length = float(0.5 * np.linalg.norm(fromto[:3] - fromto[3:]))
            axis = (fromto[3:] - fromto[:3]) / (2.0 * half_length)
            helper = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            u = np.cross(axis, helper)
            u /= np.linalg.norm(u)
            v = np.cross(axis, u)
            angles = np.linspace(0.0, 2.0 * np.pi, args.pen_collision_mesh_segments, endpoint=False)
            ring = radius * (np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v)
            verts = [center + sign * half_length * axis for sign in (-1.0, 1.0) for center in ring]
            verts.extend((-half_length * axis, half_length * axis))
            n = args.pen_collision_mesh_segments
            c0, c1 = 2 * n, 2 * n + 1
            faces = []
            for i in range(n):
                j = (i + 1) % n
                faces.extend(((i, j, n + j), (i, n + j, n + i), (c0, j, i), (c1, n + i, n + j)))
            props = dict(
                contype=old.contype,
                conaffinity=old.conaffinity,
                group=old.group,
                condim=old.condim,
                friction=np.asarray(old.friction, dtype=float).copy(),
                priority=old.priority,
                solref=np.asarray(old.solref, dtype=float).copy(),
                solimp=np.asarray(old.solimp, dtype=float).copy(),
                material=old.material,
            )
            body = old.parent
            spec.delete(old)
            spec.add_mesh(
                name="pen_cylinder_mesh",
                uservert=np.asarray(verts, dtype=float).ravel(),
                userface=np.asarray(faces, dtype=np.int32).ravel(),
            )
            body.add_geom(
                name="cube",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname="pen_cylinder_mesh",
                size=[0.0, 0.0, 0.0],
                pos=[0.0, 0.0, 0.0],
                quat=[1.0, 0.0, 0.0, 0.0],
                **props,
            )
            return spec

        cfg.scene.entities["object"].spec_fn = pen_collision_mesh_spec
    cfg.seed = 7
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu", render_mode=None)
    try:
        env.reset()
        model = env.sim.mj_model
        host = mujoco.MjData(model)
        motion = env.command_manager.get_term("motion")
        dt = float(model.opt.timestep)
        cone_is_pyramid = int(model.opt.cone) == int(mujoco.mjtCone.mjCONE_PYRAMIDAL)
        qvel = env.sim.wp_data.qvel
        pen_body = model.body("object/cube")
        pen_mass = float(pen_body.mass[0])
        inertia_local = (
            Rotation.from_quat(array(pen_body.iquat)[[1, 2, 3, 0]]).as_matrix()
            @ np.diag(array(pen_body.inertia))
            @ Rotation.from_quat(array(pen_body.iquat)[[1, 2, 3, 0]]).as_matrix().T
        )
        pen_qadr = int(model.jnt_qposadr[model.body_jntadr[pen_body.id]])
        source_lin = array(motion._frames["object_linvel_w"])
        source_ang = array(motion._frames["object_angvel_w"])
        source_linacc = np.gradient(source_lin, float(env.step_dt), axis=0)
        source_angacc = np.gradient(source_ang, float(env.step_dt), axis=0)
        current_step = 0
        substep = 0
        detailed = []
        original_step = env.sim.step

        def contact_records():
            wp = env.sim.wp_data
            count = int(np.asarray(wp.nacon.numpy()).ravel()[0])
            if count == 0:
                return []
            host.qpos[:] = array(wp.qpos.numpy())[0]
            host.qvel[:] = array(qvel.numpy())[0]
            mujoco.mj_forward(model, host)
            geom_ids = np.asarray(wp.contact.geom.numpy())[:count]
            kinds = np.asarray(wp.contact.type.numpy())[:count]
            points = array(wp.contact.pos.numpy())[:count]
            frames = array(wp.contact.frame.numpy())[:count]
            gaps = array(wp.contact.dist.numpy())[:count]
            dimensions = np.asarray(wp.contact.dim.numpy())[:count]
            frictions = array(wp.contact.friction.numpy())[:count]
            addresses = np.asarray(wp.contact.efc_address.numpy())[:count]
            worldids = np.asarray(wp.contact.worldid.numpy())[:count]
            constraint = array(wp.efc.force.numpy())
            pen_pose = host.qpos[pen_qadr : pen_qadr + 7]
            pen_rotation = Rotation.from_quat(pen_pose[[4, 5, 6, 3]])
            result = []
            for k in range(count):
                if not (int(kinds[k]) & 1):
                    continue
                pair = [int(g) for g in geom_ids[k]]
                names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in pair]
                if not (
                    any(n and n.startswith("robot/") for n in names)
                    and any(n and n.startswith("object/") for n in names)
                ):
                    continue
                dim = int(dimensions[k])
                addr = int(addresses[k, 0])
                wid = int(worldids[k])
                local = np.zeros(6, dtype=np.float64)
                if addr >= 0:
                    if cone_is_pyramid and dim > 1:
                        for j in range(dim - 1):
                            a, b = constraint[wid, addr + 2 * j : addr + 2 * j + 2]
                            local[0] += a + b
                            local[j + 1] = (a - b) * frictions[k, j]
                    else:
                        for j in range(dim):
                            row = int(addresses[k, j])
                            if row >= 0:
                                local[j] = constraint[wid, row]
                sign = 1.0 if names[1].startswith("object/") else -1.0
                normal = sign * frames[k, 0]
                hand_index = 0 if names[0].startswith("robot/") else 1
                pen_index = 1 - hand_index

                def point_velocity(geom_index, pair=pair, k=k):
                    body_id = int(model.geom_bodyid[pair[geom_index]])
                    jacp = np.zeros((3, model.nv), dtype=np.float64)
                    jacr = np.zeros((3, model.nv), dtype=np.float64)
                    mujoco.mj_jac(model, host, jacp, jacr, points[k], body_id)
                    return jacp @ host.qvel

                rel = point_velocity(pen_index) - point_velocity(hand_index)
                vn = float(np.dot(rel, normal))
                tangent = rel - vn * normal
                force = sign * (local[:3] @ frames[k])
                torque = np.cross(points[k] - pen_pose[:3], force) + sign * (local[3:6] @ frames[k])
                fn = max(float(local[0]), 0.0)
                tangential_force = float(np.linalg.norm(local[1:3]))
                mu = frictions[k, :2]
                cone_l1 = float(np.sum(np.abs(local[1:3]) / mu)) / fn if fn > 1e-9 and np.all(mu > 0) else None
                cone_l2 = float(np.linalg.norm(local[1:3] / mu)) / fn if fn > 1e-9 and np.all(mu > 0) else None
                point_local = pen_rotation.inv().apply(points[k] - pen_pose[:3])
                result.append(
                    {
                        "segment": names[hand_index].removeprefix("robot/col_"),
                        "hand_geom": names[hand_index],
                        "pen_geom": names[pen_index],
                        "gap_mm": float(gaps[k] * 1000),
                        "point_w": points[k].tolist(),
                        "pen_local_point_m": point_local.tolist(),
                        "normal_hand_to_pen_w": normal.tolist(),
                        "relative_normal_speed_mps": vn,
                        "relative_tangent_speed_mps": float(np.linalg.norm(tangent)),
                        "relative_tangent_vector_w": tangent.tolist(),
                        "normal_force_N": fn,
                        "tangent_force_N": tangential_force,
                        "friction_mu": mu.tolist(),
                        "cone_utilization_l1": cone_l1,
                        "cone_utilization_l2": cone_l2,
                        "force_on_pen_N": force.tolist(),
                        "torque_on_pen_Nm": torque.tolist(),
                        "normal_impulse_Ns": fn * dt,
                        "tangent_impulse_Ns": tangential_force * dt,
                    }
                )
            return result

        def traced_step():
            nonlocal substep
            original_step()
            substep += 1
            detailed.append({"step": current_step, "substep": substep, "contacts": contact_records()})

        env.sim.step = traced_step
        references = []
        for step in range(1, args.steps + 1):
            current_step = step
            substep = 0
            frame = int(motion.frame_ids.item())
            references.append(
                {
                    "step": step,
                    "frame": frame,
                    "source_linear_accel_mps2": source_linacc[frame].tolist(),
                    "source_angular_accel_radps2": source_angacc[frame].tolist(),
                    "source_linear_vel_mps": source_lin[frame].tolist(),
                    "source_angular_vel_radps": source_ang[frame].tolist(),
                }
            )
            env.step(torch.zeros((1, 16), device=env.device))
        result = {
            "clip": "05_multi_axis_two_rotations/clip_001",
            "dt_s": dt,
            "pen_friction_scale": args.pen_friction_scale,
            "pair_friction_scales": pair_friction_scales,
            "pen_collision_mesh_segments": args.pen_collision_mesh_segments,
            "pen_mass_kg": pen_mass,
            "pen_inertia_body_kgm2": inertia_local.tolist(),
            "cone": "pyramidal" if cone_is_pyramid else "elliptic",
            "force_decoder": "MJWarp efc.force contact rows decoded in contact frame; force and torque are on pen",
            "reference": references,
            "substeps": detailed,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(args.output, len(detailed), "substeps")
    finally:
        env.close()


if __name__ == "__main__":
    main()
