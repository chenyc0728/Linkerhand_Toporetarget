"""Serve a P5 L20 dynamics replay with actual/reference hands and pens in Viser.

Both hands use the same left L20 solver MJCF collision proxy. The reference hand
uses the clip's 21 joint states; the actual hand uses saved simulated states.
No simulation or training runs in this viewer.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
from view_p5_l20_dynamics import add_pen, load_source_points

from toporetarget.viewer import _geom_surface, _rgb255, mediapipe_chain_edges

ROOT = Path(__file__).resolve().parents[1]
HAND_XML = ROOT / "linkerhand_l20/left/linkerhand_l20_left_solver_hand.xml"
CATALOG = ROOT / "output/p5_l20_clip"
TIPS = ("thumb", "index", "middle", "ring", "pinky")


def pen_markers(pose):
    """A_top/A_bottom centers plus an off-axis marker that reveals shaft roll."""
    axis = np.empty(3, dtype=np.float64)
    radial = np.empty(3, dtype=np.float64)
    mujoco.mju_rotVecQuat(axis, np.array([1.0, 0.0, 0.0]), pose[3:])
    mujoco.mju_rotVecQuat(radial, np.array([0.0, 1.0, 0.0]), pose[3:])
    top = pose[:3] + 0.107 * axis
    bottom = pose[:3] - 0.107 * axis
    return np.stack((top, bottom, top + 0.012 * radial)).astype(np.float32)


def load_trajectory(path: Path):
    with np.load(path, allow_pickle=False) as saved:
        clip_id = str(saved["clip_id"].item())
        actual_q = np.asarray(saved["joint_pos"], dtype=np.float64)
        hand_pose = np.asarray(saved["hand_pose_w"], dtype=np.float64)
        actual_pen = np.asarray(saved["pen_actual_pose_w"], dtype=np.float64)
        reference_pen = np.asarray(saved["pen_reference_pose_w"], dtype=np.float64)
        frame_ids = np.asarray(saved["frame_ids"], dtype=np.int64)
        frame_dt = float(saved["frame_dt"].item())
    if "/" not in clip_id:
        raise ValueError("clip_id must contain group/clip")
    group, clip = clip_id.split("/", 1)
    contract = json.loads((CATALOG / "contract.json").read_text())
    with np.load(CATALOG / "clips" / group / f"{clip}.npz", allow_pickle=False) as source:
        source_count = len(source["reference_qpos"])
        if np.any(frame_ids < 0) or np.any(frame_ids >= source_count):
            raise ValueError("saved frame_ids exceed the source clip")
        reference_q = np.asarray(source["reference_qpos"], dtype=np.float64)[frame_ids]
    n = len(actual_q)
    if actual_q.shape != (n, 21) or reference_q.shape != (n, 21):
        raise ValueError("actual/reference L20 joint states must both have 21 columns")
    if any(x.shape != (n, 7) for x in (hand_pose, actual_pen, reference_pen)):
        raise ValueError("hand and pen poses must have shape (frames, 7)")
    if len(frame_ids) != n or frame_dt <= 0:
        raise ValueError("frame_ids or frame_dt violates the saved trajectory contract")
    if not all(np.isfinite(x).all() for x in (actual_q, reference_q, hand_pose, actual_pen, reference_pen)):
        raise ValueError("saved trajectory contains nonfinite states")
    points = load_source_points(group, clip, frame_ids, hand_pose)
    if points.shape != (n, 21, 3):
        raise ValueError("source MANO point contract must be (frames, 21, 3)")
    return {
        "clip_id": clip_id,
        "group": group,
        "clip": clip,
        "source_count": source_count,
        "joint_names": tuple(contract["joint_names"]),
        "actual_q": actual_q,
        "reference_q": reference_q,
        "hand_pose": hand_pose,
        "actual_pen": actual_pen,
        "reference_pen": reference_pen,
        "source_points": points,
        "frame_ids": frame_ids,
        "frame_dt": frame_dt,
    }


def build_model(joint_names):
    spec = mujoco.MjSpec.from_file(str(HAND_XML))
    actual_root = spec.worldbody.bodies[0]
    actual_root.pos = np.zeros(3)
    actual_root.add_freejoint(name="actual_hand_free")
    reference_spec = mujoco.MjSpec.from_file(str(HAND_XML))
    reference_root = reference_spec.worldbody.bodies[0]
    reference_root.pos = np.zeros(3)
    reference_root.add_freejoint(name="reference_hand_free")
    spec.worldbody.add_frame().attach_body(reference_root, "reference_", "")
    add_pen(spec, "actual_pen", mocap=True, color=(0.95, 0.61, 0.18, 1.0))
    add_pen(spec, "reference_pen", mocap=True, color=(0.18, 0.86, 0.94, 0.34))
    model = spec.compile()
    data = mujoco.MjData(model)
    actual_free = int(model.joint("actual_hand_free").qposadr[0])
    reference_free = int(model.joint("reference_reference_hand_free").qposadr[0])
    actual_joint = [int(model.joint(name).qposadr[0]) for name in joint_names]
    reference_joint = [int(model.joint("reference_" + name).qposadr[0]) for name in joint_names]
    actual_pen_mocap = int(model.body("actual_pen").mocapid[0])
    reference_pen_mocap = int(model.body("reference_pen").mocapid[0])
    actual_tips = [int(model.site(name + "_tip").id) for name in TIPS]
    reference_tips = [int(model.site("reference_" + name + "_tip").id) for name in TIPS]
    return (
        model,
        data,
        (
            actual_free,
            reference_free,
            actual_joint,
            reference_joint,
            actual_pen_mocap,
            reference_pen_mocap,
            actual_tips,
            reference_tips,
        ),
    )


def set_frame(model, data, addresses, trajectory, frame):
    af, rf, aj, rj, ap, rp, actual_tips, reference_tips = addresses
    hand = trajectory["hand_pose"][frame]
    data.qpos[af : af + 7] = hand
    data.qpos[rf : rf + 7] = hand
    data.qpos[aj] = trajectory["actual_q"][frame]
    data.qpos[rj] = trajectory["reference_q"][frame]
    for mocap, key in ((ap, "actual_pen"), (rp, "reference_pen")):
        pen = trajectory[key][frame]
        data.mocap_pos[mocap] = pen[:3]
        data.mocap_quat[mocap] = pen[3:]
    mujoco.mj_forward(model, data)
    return data.site_xpos[actual_tips].copy(), data.site_xpos[reference_tips].copy()


class ViserP5Viewer:
    def __init__(self, trajectory, model, data, addresses, *, host, port, start, end):
        import viser

        self.trajectory = trajectory
        self.model = model
        self.data = data
        self.addresses = addresses
        self.start = start
        self.end = end
        self.server = viser.ViserServer(host=host, port=port)
        self.server.scene.set_up_direction("+z")
        self.frames = {"actual_hand": [], "reference_hand": [], "actual_pen": [], "reference_pen": []}
        self._build_scene()
        self._build_gui()
        self.last_frame = -1
        self.update(start)

    def _build_scene(self):
        scene = self.server.scene
        focus = self.trajectory["hand_pose"][0, :3]
        self.world = scene.add_frame("/world", show_axes=False, position=-focus)
        scene.add_grid(
            "/world/grid",
            cell_size=0.05,
            section_size=0.25,
            position=(float(focus[0]), float(focus[1]), float(focus[2] - 0.15)),
        )
        self.server.initial_camera.position = (0.42, -0.42, 0.29)
        self.server.initial_camera.look_at = (0.0, 0.0, 0.0)
        for body in range(1, self.model.nbody):
            body_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body)
            if body_name == "actual_pen":
                kind = "actual_pen"
            elif body_name == "reference_pen":
                kind = "reference_pen"
            elif body_name.startswith("reference_"):
                kind = "reference_hand"
            else:
                kind = "actual_hand"
            geoms = [g for g in range(self.model.ngeom) if int(self.model.geom_bodyid[g]) == body]
            if not geoms:
                continue
            handle = scene.add_frame(
                f"/world/{kind}/body_{body}",
                show_axes=False,
                position=self.data.xpos[body].copy(),
                wxyz=self.data.xquat[body].copy(),
            )
            for g in geoms:
                surface = _geom_surface(self.model, g)
                if surface is None:
                    continue
                if kind == "reference_hand":
                    color, opacity = (65, 210, 130), 0.32
                else:
                    color = _rgb255(self.model.geom_rgba[g])
                    opacity = 0.34 if kind == "reference_pen" else None
                scene.add_mesh_simple(
                    f"/world/{kind}/body_{body}/geom_{g}",
                    vertices=np.asarray(surface.vertices, dtype=np.float32),
                    faces=np.asarray(surface.faces, dtype=np.uint32),
                    color=color,
                    opacity=opacity,
                    position=self.model.geom_pos[g].copy(),
                    wxyz=self.model.geom_quat[g].copy(),
                    side="double",
                )
            self.frames[kind].append((body, handle))
        points = self.trajectory["source_points"][self.start].astype(np.float32)
        self.source_cloud = scene.add_point_cloud(
            "/world/source_mano/keypoints",
            points=points,
            colors=(60, 120, 255),
            point_size=0.008,
            point_shape="circle",
            precision="float32",
        )
        self.source_bones = scene.add_line_segments(
            "/world/source_mano/bones", points=points[mediapipe_chain_edges()], colors=(60, 120, 255), thickness=0.0015
        )
        self.actual_tips = scene.add_point_cloud(
            "/world/actual_hand/tips",
            points=np.zeros((5, 3), np.float32),
            colors=(255, 65, 160),
            point_size=0.010,
            point_shape="circle",
            precision="float32",
        )
        self.reference_tips = scene.add_point_cloud(
            "/world/reference_hand/tips",
            points=np.zeros((5, 3), np.float32),
            colors=(45, 225, 110),
            point_size=0.010,
            point_shape="circle",
            precision="float32",
        )
        marker_colors = np.array(((255, 40, 90), (75, 80, 255), (250, 250, 250)), dtype=np.uint8)
        self.actual_pen_markers = scene.add_point_cloud(
            "/world/actual_pen/markers",
            points=pen_markers(self.trajectory["actual_pen"][self.start]),
            colors=marker_colors,
            point_size=0.014,
            point_shape="circle",
            precision="float32",
        )
        self.reference_pen_markers = scene.add_point_cloud(
            "/world/reference_pen/markers",
            points=pen_markers(self.trajectory["reference_pen"][self.start]),
            colors=marker_colors,
            point_size=0.011,
            point_shape="circle",
            precision="float32",
        )

    def _build_gui(self):
        gui = self.server.gui
        with gui.add_folder("Playback"):
            self.frame = gui.add_slider("Frame", min=self.start, max=self.end, step=1, initial_value=self.start)
            self.playing = gui.add_checkbox("Playing", initial_value=False)
            self.speed = gui.add_slider("Speed", min=0.1, max=2.0, step=0.1, initial_value=1.0)
            self.loop = gui.add_checkbox("Loop", initial_value=False)
            self.status = gui.add_markdown("")
        with gui.add_folder("Show"):
            self.show_actual_hand = gui.add_checkbox("Actual L20 (gray)", initial_value=True)
            self.show_reference_hand = gui.add_checkbox("Reference L20 (green translucent)", initial_value=True)
            self.show_actual_pen = gui.add_checkbox("Actual pen (orange)", initial_value=True)
            self.show_reference_pen = gui.add_checkbox("Reference pen (cyan translucent)", initial_value=True)
            self.show_source = gui.add_checkbox("Source MANO keypoints (blue)", initial_value=True)
            self.show_tips = gui.add_checkbox("Actual/reference fingertip sites", initial_value=True)
            gui.add_markdown(
                "Both L20 hand surfaces are solver collision meshes. The green hand uses the clip's "
                "reference 21-joint state; the gray hand uses simulated joint states. Pen markers: "
                "red=A_top, blue=A_bottom, white=virtual off-axis +Y dot, which reveals shaft roll. "
                "The pen is free only in the recorded dynamics run."
            )
        for toggle in (
            self.show_actual_hand,
            self.show_reference_hand,
            self.show_actual_pen,
            self.show_reference_pen,
            self.show_source,
            self.show_tips,
        ):
            toggle.on_update(lambda _: self._apply_visibility())
        self._apply_visibility()

    def _apply_visibility(self):
        for name, toggle in (
            ("actual_hand", self.show_actual_hand),
            ("reference_hand", self.show_reference_hand),
            ("actual_pen", self.show_actual_pen),
            ("reference_pen", self.show_reference_pen),
        ):
            for _, handle in self.frames[name]:
                handle.visible = bool(toggle.value)
        self.source_cloud.visible = self.source_bones.visible = bool(self.show_source.value)
        self.actual_tips.visible = bool(self.show_tips.value and self.show_actual_hand.value)
        self.reference_tips.visible = bool(self.show_tips.value and self.show_reference_hand.value)
        self.actual_pen_markers.visible = bool(self.show_actual_pen.value)
        self.reference_pen_markers.visible = bool(self.show_reference_pen.value)

    def update(self, frame):
        actual_tips, reference_tips = set_frame(self.model, self.data, self.addresses, self.trajectory, frame)
        source = self.trajectory["source_points"][frame].astype(np.float32)
        with self.server.atomic():
            for handles in self.frames.values():
                for body, handle in handles:
                    handle.position = self.data.xpos[body].copy()
                    handle.wxyz = self.data.xquat[body].copy()
            self.source_cloud.points = source
            self.source_bones.points = source[mediapipe_chain_edges()]
            self.actual_tips.points = actual_tips.astype(np.float32)
            self.reference_tips.points = reference_tips.astype(np.float32)
            self.actual_pen_markers.points = pen_markers(self.trajectory["actual_pen"][frame])
            self.reference_pen_markers.points = pen_markers(self.trajectory["reference_pen"][frame])
        delta_mm = (
            np.linalg.norm(self.trajectory["actual_pen"][frame, :3] - self.trajectory["reference_pen"][frame, :3])
            * 1000
        )
        self.status.content = (
            f"Frame {frame}/{len(self.trajectory['actual_q']) - 1}, "
            f"t={frame * self.trajectory['frame_dt']:.2f} s; "
            f"pen center separation {delta_mm:.1f} mm"
        )
        self.last_frame = frame

    def run(self, *, smoke_server=False):
        print(
            f"[viser] http://localhost:{self.server.get_port()} ; clip={self.trajectory['clip_id']} "
            f"saved={len(self.trajectory['actual_q'])} source={self.trajectory['source_count']} frames"
        )
        if smoke_server:
            self.update(self.end)
            self.server.stop()
            print("[smoke-server] scene and final frame updated; server stopped")
            return
        clock = time.perf_counter()
        carry = 0.0
        try:
            while True:
                now = time.perf_counter()
                elapsed, clock = now - clock, now
                if self.playing.value:
                    carry += elapsed / self.trajectory["frame_dt"] * float(self.speed.value)
                    count, carry = int(carry), carry - int(carry)
                    if count:
                        next_frame = int(self.frame.value) + count
                        if next_frame > self.end:
                            if self.loop.value:
                                next_frame = self.start + (next_frame - self.start) % (self.end - self.start + 1)
                            else:
                                next_frame = self.end
                                self.playing.value = False
                        self.frame.value = next_frame
                else:
                    carry = 0.0
                frame = int(self.frame.value)
                if frame != self.last_frame:
                    self.update(frame)
                time.sleep(0.01)
        except KeyboardInterrupt:
            pass
        finally:
            self.server.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    parser.add_argument("--dry-run", action="store_true", help="Compile and check FK without starting Viser")
    parser.add_argument("--smoke-server", action="store_true", help="Start Viser, update two frames, then stop")
    args = parser.parse_args()
    trajectory = load_trajectory(args.trajectory)
    end = len(trajectory["actual_q"]) - 1 if args.end is None else args.end
    if not 0 <= args.start <= end < len(trajectory["actual_q"]):
        parser.error(f"frame interval must lie within 0..{len(trajectory['actual_q']) - 1}")
    model, data, addresses = build_model(trajectory["joint_names"])
    if args.dry_run:
        for frame in sorted({args.start, (args.start + end) // 2, end}):
            actual_tips, reference_tips = set_frame(model, data, addresses, trajectory, frame)
            assert np.isfinite(data.xpos).all() and np.isfinite(actual_tips).all()
            assert np.isfinite(reference_tips).all()
            actual_pen = data.xpos[model.body("actual_pen").id]
            reference_pen = data.xpos[model.body("reference_pen").id]
            assert np.allclose(actual_pen, trajectory["actual_pen"][frame, :3], atol=1e-7)
            assert np.allclose(reference_pen, trajectory["reference_pen"][frame, :3], atol=1e-7)
            for kind in ("actual_pen", "reference_pen"):
                marker = pen_markers(trajectory[kind][frame])
                assert np.isclose(np.linalg.norm(marker[0] - marker[1]), 0.214, atol=1e-6)
                assert np.isclose(np.linalg.norm(marker[2] - marker[0]), 0.012, atol=1e-6)
            print(
                f"[dry-run] frame={frame} actual/reference pen center mm="
                f"{np.linalg.norm(actual_pen - reference_pen) * 1000:.3f}"
            )
        print(
            f"[dry-run] {trajectory['clip_id']} nq={model.nq} nbody={model.nbody} "
            f"saved={len(trajectory['actual_q'])} source={trajectory['source_count']} ; no server opened"
        )
        return
    ViserP5Viewer(trajectory, model, data, addresses, host=args.host, port=args.port, start=args.start, end=end).run(
        smoke_server=args.smoke_server
    )


if __name__ == "__main__":
    main()
